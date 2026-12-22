"""CPU-only coverage of the Python planner, device slice math and training headers."""

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
try:
    from replay import cli, isolate, report
    from replay.plan import PRESETS, Plan
finally:
    sys.path.pop(0)


def make(preset, ep):
    return Plan(*PRESETS[preset][:-1], ep)


CASES = [
    ("p2small", 32, 8, 4096, 4),
    ("p2small", 16, 16, 2048, 1),
    ("p2small", 8, 32, 1024, 1),
    ("p1", 32, 12, 2048, 1),
    ("p1", 64, 6, 4096, 2),
    ("p1", 128, 3, 8192, 2),
]


@pytest.mark.parametrize("preset,ep,e,rows,chunk", CASES)
def test_balanced_arenas(tmp_path, preset, ep, e, rows, chunk):
    plan = make(preset, ep)
    assert (plan.experts, plan.rows, plan.chunk) == (e, rows, chunk)
    assert plan.total == e * rows and sum(plan.waves) * 256 == plan.total
    assert plan.pivots == list(range(rows // 256))
    root = tmp_path / "generated"
    cli.generate(root, plan, "all")
    f, b = [json.loads((root / (op + ".json")).read_bytes()) for op in ("fwd", "bwd")]
    for arena in (f, b):
        stop = 0
        for buf in arena["buffers"].values():
            assert stop <= buf["offset"] and buf["offset"] % 512 == 0 and buf["size"] > 0
            stop = buf["offset"] + buf["size"]
        assert stop <= arena["bytes"]
    assert f["buffers"]["rsaved"]["size"] == 4 * plan.total * plan.ffn
    assert f["buffers"]["sh_gate_up"]["size"] == 4 * plan.tokens * plan.ffn
    assert b["buffers"]["shared_dx"]["size"] == 2 * plan.tokens * plan.hidden
    assert b["buffers"]["dw1"]["size"] == 8 * e * plan.hidden * plan.ffn
    assert b["buffers"]["dy1"]["offset"] - b["buffers"]["dy0"]["offset"] == 2 * rows * plan.hidden
    assert b["buffers"]["bwd_flags"]["size"] >= 64 * (e * (plan.total // 256 + 11 * 64 + plan.ffn // 256) + 96)
    assert "RunGmm2Generic" in (root / "fwd_down.hpp").read_text(encoding="utf8")
    body = (root / "bwd_train.hpp").read_text(encoding="utf8")
    assert "ComputeDBTiles();" in body and "ComputeEarlyDw2();" in body and "ComputeWgrad();" in body
    assert "FusedTrain::DispatchDy(" not in body and "FusedTrain::SendNextDxRowGroup(" not in body
    if (preset, ep) == ("p2small", 32):
        assert plan.waves == [8, 8] + [16] * 6 + [8, 8]
        assert (plan.x_pitch, plan.dy_pitch, plan.dhp_groups) == (3840, 3712, 10)
    if preset == "p1" and ep >= 64:
        assert plan.widths == (4, 8) and plan.dhp_groups == 8


def test_bad_config():
    for name, value in [("ep", 3), ("tokens", 4097), ("clamp", float("nan")), ("topk", 0), ("ffn", 1793)]:
        args = make("p2small", 32).describe()["shape"]
        args[name] = value
        with pytest.raises(ValueError):
            Plan(**args)


def test_host_schedule(tmp_path):
    """Compile the same Wave functions used by training, with no CANN or torch dependency."""
    cxx = os.getenv("CXX") or shutil.which("c++") or shutil.which("clang++")
    if not cxx:
        pytest.skip("requires a C++17 host compiler")
    policy = (isolate.KERNEL.parents[1] / "w8a8_udma_policy.hpp").read_text(encoding="utf8")
    # Exclude the c10 environment parser and FlexBal transport state.
    dispatch = isolate.segment(
        policy, "template <class T>\ninline void ConfigureW8A8Dispatch", "// Set on a real launch."
    )
    (tmp_path / "dispatch.hpp").write_text(
        '#include "common/mega_moe_forward_transport.hpp"\n' + dispatch, encoding="utf8"
    )
    for preset, ep, *_ in CASES:
        plan = make(preset, ep)
        (tmp_path / "shape.hpp").write_text(plan.header(), encoding="utf8")
        exe = tmp_path / ("check.exe" if os.name == "nt" else "check")
        subprocess.run(
            [
                cxx,
                "-std=c++17",
                "-I",
                str(tmp_path),
                "-I",
                str(isolate.KERNEL),
                "-I",
                str(HERE.parents[3]),
                str(HERE / "replay/check_plan.cpp"),
                "-o",
                str(exe),
            ],
            check=True,
            cwd=tmp_path,
        )
        fields = subprocess.check_output([str(exe)], text=True).split()
        assert list(map(int, fields)) == [plan.dhp_groups, plan.chunk, *plan.waves]


def test_report_pairing_and_rejection(tmp_path):
    source = tmp_path / "rank_0.json"
    plan = make("p2small", 32)
    samples = [
        dict(sample=i, pivot=i, fwd1=f, bwd1=b, fwd2=f + 2, bwd2=b + 3)
        for i, (f, b) in enumerate([(1, 9), (3, 1), (8, 3)])
    ]
    checks = [
        (op, i, 0, n)
        for op, counts in [("fwd", [4, 4, 2, 2, 1, 1]), ("bwd", [7, 7, 4, 4, 1, 1, 1, 1])]
        for i, n in zip([2, 1, 3, 0, 4, 5, 6, 7], counts)
    ]
    data = dict(
        plan=plan.describe(),
        rank=0,
        devices=1,
        complete=True,
        loops=3,
        warmup=0,
        reverse=False,
        seed=0,
        lib={"fwd": "a", "bwd": "b"},
        references={str(i): "digest" for i in range(11)},
        checks=2 * checks,
        ready={s: dict(check=[1, 1, 1, 0]) for s in ("fwd2", "fwd3", "bwd2", "bwd3")},
        independent=dict(
            fwd=dict(sh_gate_up=0, sh_down=0), bwd=dict(shared_dhp=0, shared_dx=0, shared_dw1=0, shared_dw2=0)
        ),
        timings=dict(
            full=samples,
            shared=[dict(x, fwd0=2, bwd0=2, fwd3=3, bwd3=3) for x in samples],
            individual=[dict(x, fwd4=4, fwd5=5, bwd4=4, bwd5=5, bwd6=6, bwd7=7) for x in samples],
        ),
    )

    def load():
        source.write_text(json.dumps(data))
        return report.summarize("pipeline", [tmp_path])["results"]

    results = load()
    assert results[2]["p50_us"] == 15 and results[2]["paired_delta_us"] == 5
    assert results[2]["p50_us"] != results[0]["p50_us"] + results[1]["p50_us"]
    assert results[2]["ideal_us"] == pytest.approx(4932.501504)
    assert results[5]["ideal_us"] == pytest.approx(results[2]["ideal_us"] / 9)
    data["ready"]["fwd2"]["check"][-1] = 1
    with pytest.raises(ValueError, match="ready"):
        load()
    data["complete"] = False
    with pytest.raises(ValueError, match="incomplete"):
        load()


def test_build_reuse(tmp_path):
    plan = make("p2small", 32)
    root = tmp_path / "build"
    cli.generate(root, plan, "gemm")
    binary = root / "matrix.so"
    binary.write_bytes(b"test fixture only")
    metadata = dict(
        sources=cli.build_inputs(),
        plan=plan.describe(),
        mode="gemm",
        artifacts={"matrix.so": cli.digest(binary)},
    )
    (root / "manifest.json").write_text(json.dumps(metadata))
    cli.build(root, plan, "gemm")
    with pytest.raises(ValueError, match="stale"):
        cli.build(root, make("p1", 64), "gemm")
    binary.write_bytes(b"changed")
    with pytest.raises(ValueError, match="stale"):
        cli.build(root, plan, "gemm")


@pytest.mark.parametrize("layer", ["gemm", "wave"])
def test_matrix_launch_contract(tmp_path, monkeypatch, layer):
    # No torch installation. Verify the ctypes ABI, tile sweep, timer and
    # rank-report reader together, without dispatching a device kernel.
    from types import SimpleNamespace

    plan = make("p1", 128)
    launches = []

    def six(*values):
        assert len(values) == 15 and values[10] == 3
        launches.append(("gemm", values[-1]))
        return 0

    def wave(*values):
        assert len(values) == 15
        launches.append(("wave", values[-4]))
        return 0

    class Event:
        def __init__(self, **kwargs):
            pass

        def record(self, stream):
            pass

        def synchronize(self):
            pass

        def elapsed_time(self, other):
            return 4.0

    class Operand:
        def __init__(self, stage, args):
            self.stage = stage
            self.m, self.n, self.k, self.pitch = plan.matrices()[stage]
            self.ptr = self.pair_ptr = (1,) * 5
            self.hash = stage
            self.out = SimpleNamespace(fill_=lambda value: None)

        def check(self, tag):
            pass

    stream = SimpleNamespace(npu_stream=1, synchronize=lambda: None)
    npu = SimpleNamespace(current_stream=lambda: stream, Event=Event, set_device=lambda rank: None)
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(npu=npu, set_num_threads=lambda n: None))
    monkeypatch.setitem(sys.modules, "torch_npu", SimpleNamespace())
    monkeypatch.setattr(cli.matrix, "Gemm", Operand)
    monkeypatch.setattr(cli.matrix.ct, "CDLL", lambda p: SimpleNamespace(launch_wave=wave, launch_six=six))
    monkeypatch.setenv("TASK_QUEUE_ENABLE", "0")
    (tmp_path / "matrix.so").write_bytes(b"fixture")
    job = SimpleNamespace(
        plan=plan,
        layer=layer,
        devices=1,
        build=tmp_path,
        output=tmp_path / layer,
        batch=4,
        seed=1,
        warmup=1,
        loops=2,
        reverse=False,
        peak=864,
    )
    result = cli.launch(job, layer)
    assert result["sum_of_isolated_p50"]["us"] == 6000
    assert ("gemm", 4) in launches
    if layer == "wave":
        assert ("wave", 3) in launches and ("wave", 4) in launches
