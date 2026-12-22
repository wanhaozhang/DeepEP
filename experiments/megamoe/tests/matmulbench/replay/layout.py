"""Generate arena metadata and C++ offsets together, outside the source tree."""

import json


def forward(root, plan):
    m, h, f, e, t = plan.tokens, plan.hidden, plan.ffn, plan.experts, plan.total
    buf = {}
    offset = 0

    def add(name, size, role="input", init="zero", **opts):
        nonlocal offset
        side = "shared" if name.startswith("sh_") else "routed"
        buf[name] = dict(offset=offset, size=size, roles=[side, role], init=init, **opts)
        offset = (offset + size + 511) // 512 * 512

    def q(name, size, act=False):
        add(name, size, "act" if act else "input", "zero" if act else "fp8")
        add(name + "_scale", size // 32, "act" if act else "input", "zero" if act else "scale")

    q("sh_x", m * h)
    q("sh_w1", h * 2 * f)
    q("sh_w2", h * f)
    add("sh_gate_up", m * f * 4, "output", dtype="bf16")
    q("sh_act", m * f, True)
    add("sh_down", m * h * 2, "output", dtype="bf16")
    add("rx", t * plan.x_pitch, init="packed", pitch=plan.x_pitch, rows=t, k=h)
    q("rw1", e * h * 2 * f)
    q("rw2", e * h * f)
    add("routes", t * 32, init="routes")
    add("rgate_up", t * f * 4, "output", dtype="bf16")
    add("rsaved", t * f * 4, "act", dtype="bf16")
    q("ract", t * f, True)
    add("rdown", t * h * 2, "output", dtype="bf16")
    add("dispatch", t // 256 * 64, "input", 256)
    add("act_prefilled", t // 256 * 64, "input", 2 * (f // 256))
    add("sh_gate_done", 32 * 64, "scratch", "reset")
    add("sh_act_done", 32 * 64, "scratch", "reset")
    add("sh_down_done", (m // 256) * 64, "scratch", "reset")
    add("tile_status", t // 256 * (f // 256) * 64, "scratch", "reset")
    add("act_ready", t // 256 * 64, "scratch", "reset")
    add("combine_ready", (t // 256 + e) * 64, "scratch", "reset")
    (root / "fwd.json").write_text(json.dumps(dict(bytes=offset, buffers=buf), indent=2) + "\n")
    (root / "fwd_layout.hpp").write_bytes(
        (
            "namespace FwdArena {\n"
            + "".join("constexpr uint64_t %s = %dULL;\n" % (k, b["offset"]) for k, b in buf.items())
            + "}\n"
        ).encode()
    )


def backward(root, plan):
    M, H, F, E, T = plan.rows, plan.hidden, plan.ffn, plan.experts, plan.total
    ptr = 0
    buffers = {}
    mapping = []

    def alloc(name, size, init="zero", role="scratch", group="routed", field=None, **kw):
        nonlocal ptr
        off = ptr
        assert name not in buffers
        buffers[name] = dict(offset=off, size=size, init=init, roles=[group, role], **kw)
        ptr += (size + 511) // 512 * 512
        if field:
            mapping.append(f"    {field} = base + {off}ULL;\n")
        return off

    alloc(
        "bwd_flags",
        max(1024 * 1024, (E * (T // 256 + 11 * 64 + F // 256) + 3 * 32) * 64),
        "reset",
        "scratch",
        "common",
        "a.pipeline",
    )
    alloc(
        "shared_flags", max(65536, 2 * (plan.tokens // 256) * 64), "reset", "scratch", "common", "s.waveFlags"
    )
    for i in range(E):
        old = ptr
        alloc(
            "dy" + str(i),
            plan.dy_pitch * M,
            "packed",
            "input",
            "routed",
            "a.packedY" if i == 0 else None,
            rows=M,
            pitch=plan.dy_pitch,
            k=H,
        )
        ptr = old + 2 * M * H

    def mx(label, n, field, scale=None, group="routed", active=False):
        for suffix, amt, addr, dtype in [
            ("", n, field if scale else field + ".data", "fp8"),
            ("_s", n // 32, scale or field + ".scale", "scale"),
        ]:
            alloc(label + suffix, amt, "zero" if active else dtype, "act" if active else "input", group, addr)

    mx("W2T", E * F * H, "a.w2b", "a.s2b")
    mx("W1T", E * F * H * 2, "a.w1b", "a.s1b")
    mx("X_token", T * H, "a.xt", "a.sxt")
    mx("dY_token", T * H, "a.dt", "a.sdt")
    alloc("gate", T * F * 2, "bf16", "input", field="a.gate")
    alloc("up", T * F * 2, "bf16", "input", field="a.up")
    alloc("prob", T * 2, "prob_bf16", "input", field="a.packedP")
    alloc("dhp_dp_lo", T * F * 2, field="a.db")
    alloc("dp_hi", T * F * 2, "zero", "act", field="a.hp")
    alloc("dz", T * F * 4, field="a.dz")
    mx("dZ", T * F * 2, "a.dzq", "a.sz", active=True)
    mx("dZ_token", T * F * 2, "a.zt", "a.szt", active=True)
    mx("Hp_token", T * F, "a.bt", "a.sbt", active=True)
    alloc("dx", T * H * 2, "zero", "output", field="a.output")
    alloc("dw1", E * F * H * 8, "zero", "output", field="a.dw1")
    alloc("dw2", E * F * H * 4, "zero", "output", field="a.dw2")
    M = plan.tokens
    for field, n in [
        ("mxW2T", F * H),
        ("mxW1T", 2 * F * H),
        ("mxDy", M * H),
        ("mxDyToken", M * H),
        ("mxXToken", M * H),
        ("mxDz", M * F * 2),
        ("mxDzToken", M * F * 2),
        ("mxActivationToken", M * F),
    ]:
        mx(
            "shared_" + field,
            n,
            "s." + field,
            group="shared",
            active=field in ("mxDz", "mxDzToken", "mxActivationToken"),
        )
    alloc("shared_gateUp", M * F * 4, "bf16", "input", "shared", "s.gateUp")
    alloc("shared_dhp", M * F * 2, "zero", "output", "shared", "s.dh")
    alloc("shared_dz", M * F * 4, "zero", "act", "shared", "s.dz")
    alloc("shared_act", M * F * 2, "zero", "act", "shared", "s.activation")
    alloc("shared_dx", M * H * 2, "zero", "output", "shared", "s.dxGate")
    alloc("shared_dw1", F * H * 8, "zero", "output", "shared", "s.dw1")
    alloc("shared_dw2", F * H * 4, "zero", "output", "shared", "s.dw2")
    (root / "bwd.json").write_text(json.dumps(dict(bytes=ptr, buffers=buffers), indent=2) + "\n")
    (root / "bwd_layout.hpp").write_bytes("".join(mapping).encode())
