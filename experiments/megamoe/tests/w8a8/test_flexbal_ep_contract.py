"""Exercise the proportional routing oracle across the product EP range."""

import numpy as np
import pytest

from deep_ep_experimental.megamoe._flexbal.balancing_plan import (
    _proportional_source_quota,
    plan_from_quota,
    remap_physical_ids,
)


@pytest.mark.parametrize("ep", (2, 4, 8, 16, 32, 64, 128))
def test_proportional_remap_conserves_tokens_with_hot_and_empty_experts(ep):
    experts, tokens, topk = 256, 4096, 8
    home = experts // ep
    # Use a scalar hotspot shared by every rank. Routes remain unique within
    # each token, and one logical expert has no routes anywhere.
    rows = np.arange(tokens * (topk - 1)).reshape(tokens, topk - 1)
    ids = np.empty((ep, tokens, topk), dtype=np.int32)
    ids[:, :, 0] = 0
    ids[:, :, 1:] = 1 + (rows + np.arange(ep)[:, None, None]) % (experts - 2)
    source = np.stack([np.bincount(routes.ravel(), minlength=experts) for routes in ids])
    destination = np.zeros((experts, ep), dtype=np.int64)
    totals = source.sum(axis=0)
    destination[np.arange(experts), np.arange(experts) // home] = totals
    destination[0, 0] //= 2
    destination[0, -1] = totals[0] - destination[0, 0]

    copies = np.full((ep, min(home, 32)), -1, dtype=np.int32)
    copies[-1, 0] = 0
    quota = _proportional_source_quota(source, destination)
    capacity = int(destination.sum(axis=0).max())
    plan = plan_from_quota(source, copies, quota, home_experts=home, max_recv_tokens=capacity)

    physical_to_logical = np.concatenate((np.arange(experts).reshape(ep, home), copies), axis=1).ravel()
    received = np.zeros(ep * plan.physical_slots, dtype=np.int64)
    for rank, routes in enumerate(ids):
        physical = remap_physical_ids(plan, rank, routes)
        np.testing.assert_array_equal(physical_to_logical[physical], routes)
        received += np.bincount(physical.ravel(), minlength=received.size)
    np.testing.assert_array_equal(received.reshape(ep, plan.physical_slots), plan.execution_counts)
    np.testing.assert_array_equal(received.reshape(ep, plan.physical_slots).sum(axis=1), destination.sum(axis=0))
    assert sum(received) == ep * tokens * topk
    assert plan.contributors[-1] == ()

    with pytest.raises(ValueError, match="capacity"):
        plan_from_quota(source, copies, quota, home_experts=home, max_recv_tokens=capacity - 1)


def test_cross_core_bypass_release_fences():
    """Guard against removing DataSyncBarrier<MemDsbT::ALL>() around cross-core bypass flag releases."""
    from pathlib import Path

    csrc = Path(__file__).resolve().parents[2] / "csrc"
    root = csrc / "w8a8" / "flexbal" / "kernels" / "mega_moe"
    common = csrc / "kernels" / "mega_moe"
    checks = [
        (
            root / "mega_moe_wave_a8w8.hpp",
            "void SetSharedFlag(SharedWaveFlag flag, uint32_t worker, int32_t value, bool fence = true)",
            ("if (fence) DataSyncBarrier<MemDsbT::ALL>();",),
            2,
        ),
        (
            root / "stage" / "mega_moe_token_dispatch.hpp",
            "WriteGmByPassDCache(countTableReady, static_cast<int32_t>(1));",
            ("DataSyncBarrier<MemDsbT::ALL>();",),
            2,
        ),
        (
            root / "common" / "mega_moe_gradient_tiles.hpp",
            "WriteGmByPassDCache(handoff->aiv0Done, OwnerReplyFor(share, handoff->fold));",
            ("DataSyncBarrier<MemDsbT::ALL>();",),
            2,
        ),
        (
            root / "common" / "mega_moe_gradient_tiles.hpp",
            "WriteGmByPassDCache(handoff->aiv0Done, int32_t(OwnerComplete));",
            ("DataSyncBarrier<MemDsbT::ALL>();",),
            2,
        ),
        (
            root / "stage" / "mega_moe_w8a8_vector_backward.hpp",
            "WriteGmByPassDCache(pair->mine, int32_t(next + OwnerDpTail::bias));",
            ("DataSyncBarrier<MemDsbT::ALL>();",),
            2,
        ),
        (
            common / "common" / "gmm2_aiv_completion.hpp",
            "AscendC::WriteGmByPassDCache(submitted, sequence);",
            ("AscendC::DataSyncBarrier<AscendC::MemDsbT::ALL>();",),
            1,
        ),
        (
            root / "mega_moe_w8a8_backward.hpp",
            "AscendC::AtomicAdd(pending.dx, int32_t(1));",
            ("DataSyncBarrier<MemDsbT::ALL>();",),
            2,
        ),
        (
            root / "stage" / "mega_moe_w8a8_schedule_backward.hpp",
            "FlagAddress(DISPATCH_ROW_READY, e, row / plan.tileM)",
            ("DataSyncBarrier<MemDsbT::ALL>();",),
            2,
        ),
        (
            root / "stage" / "mega_moe_w8a8_schedule_backward.hpp",
            "AscendC::AtomicAdd(DzStripeReady(e, col / 256), static_cast<int32_t>(rows));",
            ("DataSyncBarrier<MemDsbT::ALL>();",),
            2,
        ),
        (
            root / "stage" / "mega_moe_w8a8_requantize_backward.hpp",
            "AscendC::AtomicAdd(line, static_cast<int32_t>(pendingCount));",
            ("DataSyncBarrier<MemDsbT::ALL>();",),
            2,
        ),
        (
            root / "stage" / "mega_moe_w8a8_vector_backward.hpp",
            "AscendC::AtomicAdd(HpStripeLine(e, col / 256U), static_cast<int32_t>(batch));",
            ("DataSyncBarrier<MemDsbT::ALL>();",),
            2,
        ),
        (
            root / "stage" / "mega_moe_gmm1_activation.hpp",
            "AscendC::AtomicAdd(flagBase, 1);",
            ("AscendC::DataSyncBarrier<AscendC::MemDsbT::ALL>();",),
            2,
        ),
        (
            root / "stage" / "mega_moe_w8a8_schedule_backward.hpp",
            "AscendC::AtomicAdd(ready + DxDoneWord(coord.n()), int32_t(1));",
            ("DataSyncBarrier<MemDsbT::ALL>();",),
            2,
        ),
        (
            common / "stage" / "mega_moe_send_mask.hpp",
            "PublishExpertCounts(common, winRankAddr, config, scratch, ownedExpertBegin, ownedExpertNum, arrivalEpoch);",
            ("DataSyncBarrier<MemDsbT::ALL>();",),
            1,
        ),
    ]
    for path, anchor, needles, min_count in checks:
        lines = path.read_text(encoding="utf-8").splitlines()
        hits = [i for i, line in enumerate(lines) if anchor in line]
        assert len(hits) == 1, f"{path.name}: expected 1 anchor match for {anchor!r}, got {len(hits)}"
        window = "\n".join(lines[max(0, hits[0] - 8) : min(len(lines), hits[0] + 6)])
        total = sum(window.count(n) for n in needles)
        assert total >= min_count, f"{path.name}: expected >= {min_count} DSB ALL fences around {anchor!r}"


def test_no_ddr_barriers_or_normal_grad_l2_and_aligned_planner_slices() -> None:
    from pathlib import Path

    csrc = Path(__file__).resolve().parents[2] / "csrc"
    root = csrc / "w8a8" / "flexbal" / "kernels" / "mega_moe"
    common = csrc / "kernels" / "mega_moe"
    moonep = (root / "moonep_rank.cpp").read_text(encoding="utf-8")
    assert "MemDsbT::DDR" not in moonep, "moonep_rank.cpp must use MemDsbT::ALL instead of DDR"
    assert "AlignUpInt32((N + route_core_num - 1) / route_core_num)" in moonep

    grad_tiles = (root / "common" / "mega_moe_gradient_tiles.hpp").read_text(encoding="utf-8")
    assert "CACHE_MODE_NORMAL" not in grad_tiles, "GradientTiles must bypass L2 on reused weight_grad_out"

    planner = (common / "moonep_rank.cpp").read_text(encoding="utf-8")
    assert "MemDsbT::DDR" not in planner
    assert "RankRouteSlice(N, route_core_num, combineAdmission ? topk : 1)" in planner

    for tree in (root, common, csrc / "w8a8" / "native" / "kernels" / "mega_moe"):
        _check_flag_acquires(tree)


def _check_flag_acquires(root):
    utils = (root / "common" / "mega_moe_utils.hpp").read_text(encoding="utf-8")
    for fn in ("WaitUntilGmFlagIsNonZero", "WaitUntilGmFlagEquals", "WaitUntilGmFlagAtLeast"):
        idx = utils.index(f"void {fn}(")
        body = utils[idx : utils.index("\n}", idx)]
        assert "DataSyncBarrier<AscendC::MemDsbT::ALL>();" in body, f"{fn} missing acquire DSB ALL"


def test_small_bs_early_gmm2_guard_and_owner_phase0_acquire() -> None:
    from pathlib import Path

    root = Path(__file__).resolve().parents[2] / "csrc" / "w8a8" / "flexbal" / "kernels" / "mega_moe"
    wave = (root / "mega_moe_wave_a8w8.hpp").read_text(encoding="utf-8")
    assert "if (gap && produce && lagGmm2 && !stageActivation && wave >= gmm2Queue.depth &&" in wave
    assert "gmm2Position.expertIdx > waveEndPosition.expertIdx" in wave

    bwd = (root / "stage" / "mega_moe_w8a8_schedule_backward.hpp").read_text(encoding="utf-8")
    idx = bwd.index("if (ownerLane) {")
    snippet = bwd[idx : idx + 1200]
    assert "if (replayByExpert) {" in snippet, "ownerLane must acquire phase-0 peers whenever replayByExpert is set"
    assert "WaitReplaySource(r);" in snippet
    assert "DataSyncBarrier<MemDsbT::ALL>();" in snippet

    for variant in ("native", "flexbal"):
        tree = root.parents[2] / variant / "kernels" / "mega_moe"
        schedule = tree / "stage" / "mega_moe_w8a8_schedule_backward.hpp"
        wave = (tree / "mega_moe_wave_a8w8.hpp").read_text(encoding="utf-8")
        guard = wave.index("gmm2Position.expertIdx > waveEndPosition.expertIdx")
        assert guard < wave.index("while (!IsSameExpertTokenPosition(gmm2Position, waveEndPosition)")
        text = schedule.read_text(encoding="utf-8")
        start = text.index("void FusedTrain::WaitReplaySource(")
        wait = text[start : text.index("\n}", start)]
        assert wait.index("ReadGmByPassDCache(signal)") < wait.index("DataSyncBarrier<MemDsbT::ALL>();") < wait.index(
            "cached |= bit;"
        )


def test_flexbal_plan_round_trips_through_public_remapper():
    from deep_ep_experimental.megamoe import FixedOwnerPlan
    from deep_ep_experimental.megamoe.balancing_plan import remap_physical_ids as public_remap
    from deep_ep_experimental.megamoe._flexbal.balancing_plan import identity_plan

    counts = np.ones((2, 4), dtype=np.int32)
    plan = identity_plan(counts, home_experts=2, replica_slots=2, max_recv_tokens=8)
    assert isinstance(plan, FixedOwnerPlan)
    ids = np.arange(4, dtype=np.int32).reshape(2, 2)
    np.testing.assert_array_equal(public_remap(plan, 0, ids), [[0, 1], [4, 5]])


def test_acquire_fast_paths_have_dsb_all() -> None:
    """Every bypass-flag acquire fast path must issue DSB ALL before consuming payload."""
    from pathlib import Path

    csrc = Path(__file__).resolve().parents[2] / "csrc"
    flex = csrc / "w8a8" / "flexbal" / "kernels" / "mega_moe"
    wave = (flex / "mega_moe_wave_a8w8.hpp").read_text(encoding="utf-8")
    assert "DataSyncBarrier<MemDsbT::ALL>();\n                        RunSharedMxDown(true);" in wave

    gmm1 = (flex / "stage" / "mega_moe_gmm1_activation.hpp").read_text(encoding="utf-8")
    assert (
        "if (ready) {\n                        AscendC::DataSyncBarrier<AscendC::MemDsbT::ALL>();\n"
        "                        prefetchedGroup = mLoc / config.tileM;"
    ) in gmm1
    assert "if (newWave && nextInputReady) AscendC::DataSyncBarrier<AscendC::MemDsbT::ALL>();" in gmm1
    assert (
        "if (ReadGmByPassDCache(statusAddr) == roundTag) {\n"
        "                AscendC::DataSyncBarrier<AscendC::MemDsbT::ALL>();\n"
        "                return;\n            }"
    ) in gmm1

    gmm2 = (flex / "stage" / "mega_moe_gmm2_combine.hpp").read_text(encoding="utf-8")
    assert (
        "if (ready) {\n                        AscendC::DataSyncBarrier<AscendC::MemDsbT::ALL>();\n"
        "                        prefetchedGroup = group;"
    ) in gmm2
    assert "if (nextAReady) AscendC::DataSyncBarrier<AscendC::MemDsbT::ALL>();" in gmm2

    bwd = (flex / "stage" / "mega_moe_w8a8_schedule_backward.hpp").read_text(encoding="utf-8")
    for fn_name in (
        "FusedTrain::WaitFlagValue(",
        "FusedTrain::WaitWorkers(",
        "FusedTrain::WaitReplayRows(",
        "FusedTrain::WaitDhpInput(",
        "FusedTrain::PrepareDPrefix(",
    ):
        start = bwd.index(fn_name)
        end = bwd.index("\n}", start)
        assert "DataSyncBarrier<MemDsbT::ALL>();" in bwd[start:end], f"{fn_name} missing acquire DSB ALL"
    assert "if (dyReady) {\n                        DataSyncBarrier<MemDsbT::ALL>();" in bwd
    assert "if (nextReady) DataSyncBarrier<MemDsbT::ALL>();" in bwd

    native = csrc / "w8a8" / "native" / "kernels" / "mega_moe"
    ngmm1 = (native / "stage" / "mega_moe_gmm1_activation.hpp").read_text(encoding="utf-8")
    assert (
        "if (headReady) {\n                    AscendC::DataSyncBarrier<AscendC::MemDsbT::ALL>();\n"
        "                    lastWaveWaited = group;"
    ) in ngmm1
    assert "if (newWave && nextInputReady) AscendC::DataSyncBarrier<AscendC::MemDsbT::ALL>();" in ngmm1
    nbwd = (native / "stage" / "mega_moe_w8a8_schedule_backward.hpp").read_text(encoding="utf-8")
    for fn_name in (
        "FusedTrain::WaitWorkers(",
        "FusedTrain::WaitDhpInput(",
        "FusedTrain::PrepareDPrefix(",
        "FusedTrain::CanRunReadyDw1Tile(",
    ):
        start = nbwd.index(fn_name)
        end = nbwd.index("\n}", start)
        assert "DataSyncBarrier<AscendC::MemDsbT::ALL>();" in nbwd[start:end], f"native {fn_name} missing DSB ALL"
    assert "if (nextReady) AscendC::DataSyncBarrier<AscendC::MemDsbT::ALL>();" in nbwd

    bf16 = csrc / "kernels" / "mega_moe"
    bf16_fwd = (bf16 / "catlass_gmm" / "mega_moe_bf16_catlass_impl.hpp").read_text(encoding="utf-8")
    assert bf16_fwd.count("AscendC::DataSyncBarrier<AscendC::MemDsbT::ALL>();\n                AscendC::SyncFunc<AscendC::HardEvent::S_MTE2>();") == 1
    assert "AscendC::DataSyncBarrier<AscendC::MemDsbT::ALL>();\n                    AscendC::SyncFunc<AscendC::HardEvent::S_MTE2>();" in bf16_fwd
    bf16_bwd = (bf16 / "catlass_gmm" / "mega_moe_bf16_catlass_impl_backward.hpp").read_text(encoding="utf-8")
    assert "if (AscendC::ReadGmByPassDCache(slot) >= required) {\n                AscendC::DataSyncBarrier<AscendC::MemDsbT::ALL>();\n                return;\n            }" in bf16_bwd
    bf16_grad = (bf16 / "common" / "mega_moe_gradient_tiles.hpp").read_text(encoding="utf-8")
    assert "while (ReadGmByPassDCache(flag) != epoch) {}\n        DataSyncBarrier<MemDsbT::ALL>();" in bf16_grad
    assert "DataSyncBarrier<MemDsbT::ALL>();\n        return true;" in bf16_grad
    bf16_wave = (bf16 / "mega_moe_wave_bf16.hpp").read_text(encoding="utf-8")
    assert "if (ReadGmByPassDCache(sig_addr) != cmp_val) {\n                DataSyncBarrier<MemDsbT::ALL>();\n                return;\n            }" in bf16_wave


def test_p2_host_and_diagnostic_guards() -> None:
    """Verify diagnostic stageActivation guard, 32B planner alignment checks, and late generation increments."""
    from pathlib import Path

    csrc = Path(__file__).resolve().parents[2] / "csrc"
    flex = csrc / "w8a8" / "flexbal"
    wave = (flex / "kernels" / "mega_moe" / "mega_moe_wave_a8w8.hpp").read_text(encoding="utf-8")
    assert "if (!lagGmm2 && !stageActivation) finishWave(wave, current);" in wave

    for bal_path in (flex / "balance.cpp", csrc / "balance.cpp"):
        bal = bal_path.read_text(encoding="utf-8")
        assert "(reinterpret_cast<uintptr_t>(t->data_ptr()) % 32) == 0" in bal, f"{bal_path} missing 32B check"

    for bwd_path in (flex / "backward.cpp", csrc / "w8a8" / "native" / "backward.cpp"):
        bwd_cpp = bwd_path.read_text(encoding="utf-8")
        gen_pos = bwd_cpp.index("a.generation = ++generation_;")
        alloc_pos = bwd_cpp.index("AllocateW8A8Timer(")
        launch_pos = bwd_cpp.index("mega_moe_w8a8_backward_do(")
        assert alloc_pos < gen_pos < launch_pos, f"{bwd_path}: generation_ must increment after checks/allocations"
