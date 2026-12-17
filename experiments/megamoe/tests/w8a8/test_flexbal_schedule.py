"""Host-only coverage tests. FLEXBAL_TEST_META adds actual frozen placement matrices."""
import importlib.util
import os
from pathlib import Path
import random
import shutil
import subprocess

import numpy as np
import pytest


HERE = Path(__file__).resolve().parent


def helpers(file):
    spec = importlib.util.spec_from_file_location(file, HERE / (file + ".py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("fixture", [
    "flex_backward_pipeline", "early_guest_dx", "cube_schedule", "dz_done_readiness", "vector_pipeline",
    "dx_teams", "owner_sum", "dy_pipe", "hp_pipe",
])
def test_backward_device_cursors(tmp_path, fixture):
    _run_device_fixture(tmp_path, fixture)


@pytest.mark.parametrize("detail", [False, True])
@pytest.mark.parametrize("train_only", [False, True])
def test_backward_dp_overlap(tmp_path, detail, train_only):
    """Execute the actual page, donation, dX poll and scatter loops on the host."""
    stage = HERE.parents[1] / "csrc/kernels/mega_moe/stage"
    vector = (stage / "mega_moe_w8a8_vector_backward.hpp").read_text(encoding="utf-8")
    send = (stage / "mega_moe_w8a8_send_backward.hpp").read_text(encoding="utf-8")
    # Include the production dP cache and storage selection before the loops.
    first = vector.index("__aicore__ inline bool CacheDpProducts(")
    end = vector.index("\n}", vector.index("__aicore__ inline uint64_t DpHighPlane(")) + 2
    definitions = ["#define DEEPEP_MEGAMOE_TRAIN_ONLY 1"] if train_only else []
    definitions.append(vector[first:end])
    for source, name in ((send, "LoadFlexDpMaps"), (send, "SendFlexDpRows"), (vector, "ComputeFlexDp")):
        start = source.index(f"__aicore__ inline void FusedTrain::{name}(")
        definitions.append(source[start:source.index("\n}", start) + 2])
    (tmp_path / "dp_overlap_device.hpp").write_text("\n".join(definitions), encoding="utf-8")
    _run_device_fixture(tmp_path, "dp_overlap", detail)


@pytest.mark.parametrize("detail", [False, True])
def test_forward_fix_carry(tmp_path, detail):
    _run_device_fixture(tmp_path, "fix_carry", detail)


@pytest.mark.parametrize("ub", [196608, 253952])
def test_forward_shared_early(tmp_path, ub):
    # Execute the real reduction, waits, UB offsets and suffix on host mocks.
    stage = HERE.parents[1] / "csrc/kernels/mega_moe/stage/mega_moe_w8a8_unpermute_forward.hpp"
    source = stage.read_text(encoding="utf-8").split("// BF16 -> FP32 conversion", 1)[0]
    (tmp_path / "shared_early_device.hpp").write_text(source + "}\n", encoding="utf-8")
    (tmp_path / "shared_early_ub.hpp").write_text(f"#define TEST_UB_SIZE {ub}U\n", encoding="utf-8")
    _run_device_fixture(tmp_path, "shared_early")


def test_forward_burst8(tmp_path):
    # Compile the real first-tile probes and the real same-peer put loop.
    stages = HERE.parents[1] / "csrc/kernels/mega_moe/stage"
    for n, name in enumerate(("gmm1_activation", "gmm2_combine"), 1):
        source = (stages / f"mega_moe_{name}.hpp").read_text(encoding="utf-8")
        end = source.index("if (ready) blockMmad.PrefetchTile")
        start = source.rindex("bool ready = false;", 0, end)
        (tmp_path / f"probe{n}.inc").write_text(source[start:end], encoding="utf-8")
    _run_device_fixture(tmp_path, "burst8")


def test_forward_route_split(tmp_path):
    _run_device_fixture(tmp_path, "route_split")


def test_forward_gmm2_lag(tmp_path):
    _run_device_fixture(tmp_path, "gmm2_lag")


def test_forward_peer_cut(tmp_path):
    _run_device_fixture(tmp_path, "peer_cut")


def test_forward_replica_window(tmp_path):
    _run_device_fixture(tmp_path, "replica_window")


def test_forward_save_batch(tmp_path):
    # Compile the real save path including the legacy fallback. Stub only
    # the hardware vector ops and AscendC DMA/event primitives on the host.
    device = HERE.parents[1] / "csrc/kernels/mega_moe"
    encoder = (device / "epilogue/block_saved_gate_up_mxfp8.hpp").read_text(encoding="utf-8")
    stage = (device / "stage/mega_moe_gmm1_activation.hpp").read_text(encoding="utf-8")
    head = encoder[encoder.index("namespace MegaMoeBF16Impl"):encoder.index("    __aicore__ inline void ComputeClipMasks")]
    store = encoder[encoder.index("    __aicore__ inline void Store("):encoder.index("    __aicore__ inline void Quantize(")]
    entry = stage[stage.index("__aicore__ inline bool SaveCanonicalGateUp("):]
    stub = """
    void ComputeClipMasks(LocalTensor<int16_t> g, LocalTensor<int16_t> u, uint16_t rows, uint16_t cols, float limit) {
        Masks(g, u, gateHigh_, upLow_, upHigh_, rows, cols, limit);
    }
"""
    (tmp_path / "save_batch_device.hpp").write_text(
        head + stub + store + "}; }\n" + entry[:entry.index("\n}") + 2], encoding="utf-8")
    _run_device_fixture(tmp_path, "save_batch")


def test_forward_save_batch_mx_groups():
    """Whole-row batching preserves MX32 scales, RINT saturation and raw clip bits."""
    torch = pytest.importorskip("torch")
    from experiments.megamoe.tests.bf16.npu_baseline import _mxfp8_saved_roundtrip

    def pack(values):
        rows = values.reshape(2, -1, 8, 32)
        encoded = (rows.view(torch.int16).int() >> 7) & 255
        scales = (encoded.amax(-1, keepdim=True) - 8).clamp_min(0)
        factor = torch.exp2(127.0 - scales).bfloat16()
        data = (rows * factor).float().clamp(-448, 448).to(torch.float8_e4m3fn)
        decoded = (data.float() * torch.exp2(scales - 127.0)).bfloat16().reshape_as(values)
        assert torch.equal(decoded, _mxfp8_saved_roundtrip(values))
        gate, up = values
        masks = torch.stack([gate > 1, up < -1, up > 1])
        return data.view(torch.uint8), scales.byte(), masks

    generator = torch.Generator().manual_seed(1216)
    for size in (1, 63, 64, 65, 119, 128):
        x = torch.randn((2, size, 256), generator=generator).bfloat16()
        x[:, :, :32] = 0
        x[:, :, 32:36] = torch.tensor([1., -1., 1.9921875, -1.9921875])
        x[:, :, 64:66] = torch.tensor([448., -508.])
        # Canonical order is independent of the on-device, wave-ordered chunks.
        order = torch.randperm(size, generator=generator)
        reference = pack(x[:, order])
        batches = [pack(chunk) for chunk in x.split(64, dim=1)]
        for expected, pieces in zip(reference, zip(*batches)):
            assert torch.equal(torch.cat(pieces, dim=1)[:, order], expected)


def test_forward_dispatch_meta_batch(tmp_path):
    _run_device_fixture(tmp_path, "dispatch_meta_batch")


def _run_device_fixture(tmp_path, fixture, detail=False):
    compiler = shutil.which("g++") or shutil.which("clang++")
    zig = os.environ.get("ZIG_EXE")
    if not compiler and not zig:
        pytest.skip("Need a C++17 compiler")
    exe = tmp_path / ("pipeline.exe" if os.name == "nt" else "pipeline")
    command = [compiler] if compiler else [zig, "c++"]
    extra = ["-DDEEPEP_MEGAMOE_TIMER_DETAIL"] if detail else []
    if fixture in ("save_batch", "dp_overlap", "shared_early"):
        extra.append("-I" + str(tmp_path))
    if fixture == "peer_cut":
        extra.extend(["-iquote", str(HERE.parents[3])])
    if fixture in ("dx_teams", "owner_sum", "burst8"):
        headers = (("mc2_common/mc2_kernel_utils.hpp", "timer/ascend_timer_device.hpp")
                   if fixture == "owner_sum" else ("shmem.h",))
        for name in ("kernel_operator.h", *headers):
            (tmp_path / name).parent.mkdir(exist_ok=True)
            (tmp_path / name).touch()
        extra = ["-I" + str(tmp_path)]
    # Zig c++ -O2 sets NDEBUG. The host fixtures check device invariants with assert.
    subprocess.run([*command, "-std=c++17", "-O2", "-UNDEBUG", *extra, "-I" + str(HERE.parents[1] / "csrc"),
                    str(HERE / f"{fixture}_test.cpp"), "-o", str(exe)], check=True, timeout=120)
    subprocess.run([str(exe)], check=True, timeout=45)


def test_physical_wave_coverage():
    """Replay row-group ownership independent of hardware timings, including partial groups."""
    fwd = helpers("test_forward_pipeline")
    placement = helpers("test_owner_cost")
    rng = random.Random(1214)
    for name, initial in placement.cases():
        plans = [initial]
        alternative = placement.oc.owner_cost(initial)
        if not np.array_equal(initial, alternative):
            plans.append(alternative)
        for a in plans:
            for rank in range(32):
                home = a[rank * 8:rank * 8 + 8, rank]
                guests = a[np.arange(256)//8 != rank, rank]
                counts = np.r_[home, guests[guests > 0]]
                assert len(counts) <= 16
                groups = fwd.groups(counts)
                # A split final GMM1 wave and the six-group Dispatch cursor
                # must name identical rows even with holes in the home slots.
                produced, returned = [], []
                while len(produced) < len(groups):
                    index = len(produced)
                    width = 3 if len(groups) - index <= 6 else 6
                    produced.extend(groups[index:index + width])
                pending = 0
                for wave, first in enumerate(range(0, len(groups), 6)):
                    rows = groups[first:first + 6]
                    order, mask = fwd.turns(len(rows), [rng.randrange(5) for _ in rows], 2 + wave % 2)
                    assert not mask
                    for i, _ in order:
                        returned.append(rows[i])
                        # Rotated ownership sends at most ceil(valid / 32)
                        # rows per worker. Include one in-flight GET window.
                        pending += (rows[i][2] + 31) // 32
                        assert pending <= 192 and pending + 24 <= 216
                    if (wave + 1) % 4 == 0 or first + len(rows) == len(groups):
                        pending = 0
                assert pending == 0 and sorted(returned) == produced == groups, (name, rank)
                assert sum(n for _, _, n in returned) == int(a[:, rank].sum())
                # dP cannot borrow a page across a nonaligned home/guest split.
                split, total = int(sum(home)), int(sum(counts))
                first_guest = (split + 1023) // 1024 * 1024
                pages = list(range(first_guest, total - 1023, 1024)) + list(range(0, split - 1023, 1024))
                pages = pages[:rng.randrange(len(pages) + 1)]
                done = np.zeros(total, dtype=np.uint8)
                for page in pages:
                    assert page >= split or page + 1024 <= split
                    done[page:page+1024] += 1
                for start in range(0, total, 1024):
                    if start not in pages:
                        done[start:start+1024] += 1
                assert np.all(done == 1), (name, rank, split, total)
