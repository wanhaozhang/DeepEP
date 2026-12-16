"""CPU-only checks for the sweep plan and the timing/accuracy contract."""

import importlib.util
from pathlib import Path
import sys

import pytest


def load_module(name):
    spec = importlib.util.spec_from_file_location(name, Path(__file__).with_name(name + ".py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


runner = load_module("run")
summarize = load_module("summarize").summarize


def test_packed_pitch():
    # 3584 E4M3 bytes, 112 scales rounded up to 128, 32 bytes for weights.
    # The receiver aligns the 3744-byte wire packet to 128 bytes.
    assert runner.packed_pitch(3584) == 3840
    assert runner.packed_pitch(3072) == 3200
    assert runner.packed_pitch(1920) == 2176


@pytest.mark.parametrize("extra", [
    ["--rows", "0"], ["--experts", "1", "--split-edges"],
    ["--experts", "2", "--rows", "768", "--split-edges"],
    ["--wave-rows", "768"], ["--wave-rows", "128"], ["--split-edges", "--wave-rows", "1024"],
    ["--shape", "3584x1856"], ["--tiles", "128x128", "128x128"],
    ["--experts", "1024", "--rows", "4096"], ["--packed-x", "--shape", "65536x1792"],
])
def test_invalid_plan(monkeypatch, extra):
    monkeypatch.setattr(sys, "argv", ["run", "--lib", "probe", "--output", "out", "--shape", "3584x1792", *extra])
    with pytest.raises(SystemExit):
        runner.parse_args()


def sample(rank):
    tiles = ["256x256", "128x128"]
    rows = []
    for stage in ("gmm1", "gmm2"):
        for tile in tiles:
            ms = (1 + rank) * (1 if tile == tiles[0] else 0.75)
            rows.append(dict(shape="3584x1792", m=4096, stage=stage, pitch=3840 if stage == "gmm1" else 0,
                             tile=tile, reference_sha256=stage, samples_ms=[ms, ms, 99.0], bitwise=True))
    return dict(rank=rank, device=rank, lib_sha256="binary", abi=3, seed=1, warmup=2, loops=3, batch=4,
                wave_rows=0, reset_cursor=False,
                experts=8, split_edges=True, packed_x=True, tiles=tiles, reverse=False, shapes=["3584x1792"],
                rows=[4096], results=rows)


def test_independent_device_medians_and_paired_flops():
    gate, smaller, down, _ = summarize([sample(0), sample(1)], 2)
    assert gate["us"] == 1500 and gate["slowest_card_us"] == 2000
    assert gate["mfu_pct"] == pytest.approx(4 * 4096 * 8 * 3584 * 1792 / (1.5e7 * 864), abs=0.001)
    assert gate["mfu_pct"] == pytest.approx(2 * down["mfu_pct"], abs=0.002)
    assert smaller["reduction_pct"] == 25 and smaller["faster_cards"] == 2


@pytest.mark.parametrize("key,value", [
    ("reference_sha256", "other"), ("bitwise", False), ("samples_ms", []),
    ("samples_ms", [1, float("nan"), 1]), ("tile", "128x128"),
])
def test_reject_invalid_sample(key, value):
    second = sample(1)
    second["results"][0][key] = value
    with pytest.raises(ValueError):
        list(summarize([sample(0), second], 2))


def test_reject_missing_or_mixed_runs():
    with pytest.raises(ValueError):
        list(summarize([sample(0)], 2))
    with pytest.raises(ValueError):
        list(summarize([sample(0), dict(sample(1), lib_sha256="other")], 2))
    partial = sample(0)
    partial["results"] = partial["results"][:2]
    with pytest.raises(ValueError):
        list(summarize([partial], 1))
