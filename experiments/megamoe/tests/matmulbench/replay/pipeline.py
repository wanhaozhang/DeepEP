"""Independent balanced math replay with local producer-consumer dependencies."""

import ctypes as C
import hashlib
import json
import os
import statistics as st
import time
import traceback
from pathlib import Path

from . import accuracy


def digest(x):
    return hashlib.sha256(x).hexdigest()


def sha(f):
    return digest(Path(f).read_bytes())


def worker(args, rank):
    plan = args.plan
    M, H, F, E = plan.tokens, plan.hidden, plan.ffn, plan.experts
    total = plan.total
    groups, cols = plan.rows // 256, F // 256
    peers = plan.rows // plan.ep
    pivots = plan.pivots
    os.environ["TASK_QUEUE_ENABLE"] = "0"

    report = dict(
        rank=rank,
        devices=args.devices,
        plan=plan.describe(),
        seed=args.seed,
        loops=args.loops,
        warmup=args.warmup,
        reverse=args.reverse,
        lib={op: sha(args.build / f"{op}.so") for op in ("fwd", "bwd")},
        ready={},
        references={},
        checks=[],
        timings={},
        complete=False,
    )
    file = args.output / f"rank_{rank}.json"

    def state(x):
        report["phase"] = x
        tmp = file.with_suffix(".part")
        tmp.write_text(json.dumps(report, allow_nan=False))
        tmp.replace(file)
        if rank == 0:
            print(time.strftime("%T"), x, flush=True)

    try:
        state("initializing")
        import numpy as np
        import torch
        import torch_npu

        torch.set_num_threads(1)
        torch.npu.set_device(rank)
        stream = torch.npu.current_stream()
        torch.npu.manual_seed(report["seed"])
        # 950DT uses hardware cross-core events. SHMEM util_set_ffts_config is a no-op on DAV C310.
        ffts = 1
        report["ffts_available"] = False
        roles = {}
        arenas = {}
        views = {}
        so = {}
        fn = {}
        reset = {}
        for op in ("fwd", "bwd"):
            cfg = json.loads((args.build / (op + ".json")).read_bytes())
            roles[op] = cfg["buffers"]
            arenas[op] = torch.zeros(cfg["bytes"], dtype=torch.uint8, device="npu")
            b = views[op] = {}
            reset[op] = []
            for name, v in roles[op].items():
                i = v["offset"]
                j = i + v["size"]
                assert i % 32 == 0 and 0 <= i < j <= cfg["bytes"]
                t = b[name] = arenas[op][i:j]
                init = v["init"]
                if init == "reset":
                    reset[op].append(t)
                elif isinstance(init, int):
                    t.view(torch.int32).fill_(init)
                elif init == "routes":
                    md = np.zeros((total, 8), dtype=np.int32)
                    # Match the BF16 router probability consumed in backward, including TopK6.
                    probability = torch.tensor(1.0 / plan.topk, dtype=torch.bfloat16, device="cpu").item()
                    md.view("float32")[:, 3] = probability
                    md[:, 4] = np.arange(total)
                    md[:, 5] = peers - md[:, 4] % peers
                    t.view(torch.int32).copy_(torch.from_numpy(md.ravel()))
                elif init == "prob_bf16":
                    t.view(torch.bfloat16).fill_((1.0 / plan.topk))
                else:
                    assert init in ("zero", "bf16", "packed", "scale", "fp8"), (op, name, init)
            so[op] = C.CDLL(str((args.build / (op + ".so")).resolve()))
            fn[op] = getattr(so[op], "launch_" + op)
            fn[op].argtypes = [C.c_void_p, C.c_void_p, C.c_uint64, C.c_uint32, C.c_uint32]
            fn[op].restype = C.c_int
        fw, bw = views["fwd"], views["bwd"]

        def gen(m, n):
            return torch.randn((m, n), device="npu", dtype=torch.bfloat16) * 0.25

        def mx(t, wt=False):
            opts = dict(round_mode="rint", dst_type=torch.float8_e4m3fn)
            if wt:
                q, s, _ = torch_npu.npu_dynamic_block_mx_quant(t, **opts)
            else:
                q, s = torch_npu.npu_dynamic_mx_quant(t, axis=-1, scale_alg=1, **opts)
            assert q.is_contiguous() and s.is_contiguous()
            return q.view(torch.uint8).flatten(), s.view(torch.uint8).flatten()

        def put(b, name, payload, i=0):
            data, scale = payload
            suffix = "_scale" if b is fw else "_s"
            for n, x in [(name, data), (name + suffix, scale)]:
                k = x.numel()
                b[n][i * k : (i + 1) * k].copy_(x)

        def packed(dest, x):
            q, s = mx(x)
            v = dest.view(plan.rows, -1)
            v[:, :H].copy_(q.view(plan.rows, H))
            v[:, H : H + H // 32].copy_(s.view(plan.rows, H // 32))

        state("generating MXFP8 data and transposed operands")
        for e in range(E + 1):
            sh = e == E
            rows = M if sh else plan.rows
            x = gen(rows, H)
            dy = gen(rows, H)
            w1 = gen(2 * F, H)
            w2 = gen(H, F)
            if sh:
                put(fw, "sh_x", mx(x))
                put(fw, "sh_w1", mx(w1, True))
                put(fw, "sh_w2", mx(w2, True))
                put(bw, "shared_mxW2T", mx(w2.T.contiguous(), True))
                for i in range(2):
                    put(bw, "shared_mxW1T", mx(w1[F * i : F * (i + 1)].T.contiguous(), True), i)
                put(bw, "shared_mxDy", mx(dy))
                put(bw, "shared_mxDyToken", mx(dy.T.contiguous()))
                put(bw, "shared_mxXToken", mx(x.T.contiguous()))
            else:
                packed(fw["rx"].view(E, -1)[e], x)
                packed(bw["dy" + str(e)], dy)
                put(fw, "rw1", mx(w1, True), e)
                put(fw, "rw2", mx(w2, True), e)
                put(bw, "W2T", mx(w2.T.contiguous(), True), e)
                put(bw, "W1T", mx(w1.T.contiguous(), True), e)
                put(bw, "X_token", mx(x.T.contiguous()), e)
                put(bw, "dY_token", mx(dy.T.contiguous()), e)
        stream.synchronize()

        def clear(op):
            for buf in reset[op]:
                buf.zero_()

        def launch(op, mode, p=0):
            source = (p * 256 + peers - 1) // peers
            code = mode + (source << 8) if op == "bwd" and mode in (1, 2) else mode
            ret = fn[op](stream.npu_stream, arenas[op].data_ptr(), ffts, code, 1)
            if ret:
                raise RuntimeError(("launch", op, code, ret))

        def flags(op, mode):
            def vec(name):
                return views[op][name].view(torch.int32).cpu().numpy()[::16]

            stats = {}

            def expect(name, x, target):
                stats[name] = (int(x.size), int(x.min()), int(x.max()), int((x != target).sum()))

            if op == "fwd":
                expect("sh_gate", vec("sh_gate_done"), 1)
                done = vec("sh_act_done")
                expect("sh_act", done[:1], 32)
                expect("sh_act_unused", done[1:], 0)
                expect("sh_down", vec("sh_down_done"), H // 256)
                if mode == 2:
                    expect("tile", vec("tile_status"), np.arange(1, E + 1).repeat(groups * cols))
                    expect("act", vec("act_ready"), 2 * cols)
                    expect("down", vec("combine_ready").reshape(E, groups + 1)[:, :groups], H // 256)
            else:
                x = vec("shared_flags")
                y = vec("bwd_flags")
                # Mirror FlagAddress, DzStripeReady and RowFlagCount in FusedTrain.
                count = M // 256
                dz = E * (total // 256) + 4 * E * 64
                stripes = E * (total // 256) + 11 * E * 64
                shared = stripes + E * cols + 32
                expect("sh_dhp", x[:count], cols)
                expect("sh_dz", x[count : 2 * count], 32)
                expect("sh_vec", y[shared : shared + 2], 32)
                expect("sh_vec_unused", y[shared + 2 : shared + 32], 0)
                if mode == 2:
                    expect("dz", y[dz : dz + E * 64 : 64], 64)
                    expect("stripes", y[stripes : stripes + E * cols], plan.rows)
            if any(v[-1] for v in stats.values()):
                raise ValueError((op, mode, "unexpected ready counters", stats))
            report["ready"][op + str(mode)] = stats
            if rank == 0:
                print(op, mode, stats, flush=True)

        def keys(op, mode):
            if mode >= 4:
                return [
                    ("sh_gate_up", "sh_down")[mode - 4]
                    if op == "fwd"
                    else ("shared_dhp", "shared_dx", "shared_dw1", "shared_dw2")[mode - 4]
                ]
            return [
                n
                for n, v in roles[op].items()
                if v["roles"][1] == "output" and (mode in (1, 2) or v["roles"][0] == "shared")
            ]

        baseline = {}

        def same(a, b):
            return torch.equal(a.view(torch.int32), b.view(torch.int32))

        def check(op, mode, pivot=0, first=False):
            b = views[op]
            targets = keys(op, mode)
            for n in targets:
                b[n].fill_(255)
            if mode in (2, 3):
                for n, v in roles[op].items():
                    if v["roles"][1] == "act" and (mode == 2 or v["roles"][0] == "shared"):
                        b[n].fill_(255)
            clear(op)
            stream.synchronize()
            launch(op, mode, pivot)
            stream.synchronize()
            if mode in (2, 3):
                flags(op, mode)
            if op == "fwd" and mode == 2:
                plane = b["rgate_up"].view(total, 2, F * 2).transpose(0, 1).contiguous().flatten()
                assert same(plane, b["rsaved"]), "BF16 saved Gate/Up"
                a = b["rsaved"].view(2, -1)
                bw["gate"].copy_(a[0])
                bw["up"].copy_(a[1])
                bw["shared_gateUp"].copy_(b["sh_gate_up"])
            if first:
                for n in keys(op, mode):
                    t = b[n]
                    dtyp = torch.float32 if "dw" in n else torch.bfloat16
                    raw = t.cpu().numpy()
                    mask = 0x7F800000 if dtyp == torch.float32 else 0x7F80
                    arr = raw.view(np.uint32 if dtyp == torch.float32 else np.uint16)
                    for i in range(0, len(arr), 1 << 22):
                        frag = arr[i : i + (1 << 22)]
                        assert not np.any((frag & mask) == mask), (n, "NaN/Inf or missing writes", i)
                    assert arr.any(), (n, "all zero")
                    report["references"][op + "." + n] = digest(raw)
                    baseline[op, n] = t.clone()
                if rank == 0:
                    diff = accuracy.validate(op, b, plan)
                    if any(diff.values()):
                        raise ValueError(("shared GMM reference", diff))
                    report.setdefault("independent", {})[op] = diff
            else:
                for n in targets:
                    if not same(baseline[op, n], b[n]):
                        raise ValueError(("bitwise", op, mode, n, pivot))
            report["checks"].append([op, mode, pivot, len(targets)])

        for op in ("fwd", "bwd"):
            state(op + " shared-only with activation")
            clear(op)
            stream.synchronize()
            launch(op, 3)
            stream.synchronize()
            flags(op, 3)
            state(op + " combined with activation")
            check(op, 2, 0, True)
            state(op + " comparing pure GEMM and shared modes")
            for mode in (1, 3, 0, *range(4, 6 if op == "fwd" else 8)):
                check(op, mode)
        state("validation complete")
        if args.loops:
            begin, end = (torch.npu.Event(enable_timing=True) for _ in range(2))

            def timing(op, mode, pivot):
                clear(op)
                begin.record(stream)
                launch(op, mode, pivot)
                end.record(stream)
                end.synchronize()
                us = begin.elapsed_time(end) * 1000.0
                assert 0 < us < 1e6
                return us

            phases = ["full", "shared", "individual"]
            if args.reverse:
                phases.reverse()
            for ph in phases:
                state("timing " + ph)
                obs = report["timings"][ph] = []
                for i in range(-args.warmup, args.loops):
                    p = pivots[(i + rank * 4) % len(pivots)]
                    pairs = {"full": [1, 2], "shared": [0, 3], "individual": [4, 5, 6, 7]}[ph][:]
                    if bool(i % 2) ^ bool(rank % 2) ^ args.reverse:
                        pairs.reverse()
                    row = {"pivot": p, "sample": i}
                    for mode in pairs:
                        for op in ("fwd", "bwd"):
                            if op == "fwd" and mode > 5:
                                continue
                            row[op + str(mode)] = timing(op, mode, p)
                    if i >= 0:
                        obs.append(row)
                if rank == 0:
                    print(
                        ph,
                        {
                            k: round(st.median(x[k] for x in obs), 2)
                            for k in obs[0]
                            if k not in ("sample", "pivot")
                        },
                        flush=True,
                    )
            for op in ("fwd", "bwd"):
                state(op + " verifying after timing")
                for mode in (2, 1, 3, 0, *range(4, 6 if op == "fwd" else 8)):
                    check(op, mode, pivots[-1 - rank % len(pivots)])
        report["complete"] = True
        state("done")
    except BaseException:
        report["error"] = traceback.format_exc()
        state("failure")
        raise
