"""Cross-core publication contracts shared by the training entry points."""

from pathlib import Path


CSRC = Path(__file__).resolve().parents[2] / "csrc"
BF16 = CSRC / "kernels" / "mega_moe"
NATIVE = CSRC / "w8a8" / "native" / "kernels" / "mega_moe"


def test_bf16_active_table_precedes_peer_notification_and_owner_read():
    text = (BF16 / "mega_moe_bf16_backward.hpp").read_text(encoding="utf-8")
    replay = text[text.index("::PublishReplay()") : text.index("::FetchReplay()")]
    assert replay.index("gradients_.Begin(") < replay.index("SyncAll<true>()") < replay.rindex("CrossRankSyncInWorldSize()")
    process = text[text.index("::Process(bool dyPublishedDuringShared") :]
    start = process.index("const bool publishActive = gradients_.map && !Hy4Pipe()")
    publish = process.index("gradients_.Begin(", start)
    sync = process.index("if (!dyPublishedDuringShared || publishActive) SyncAll<true>()", publish)
    assert sync < process.index("if (!Hy4Pipe()) CrossRankSyncInWorldSize()", start)
    # Both split-vector schedules publish the same slot before the owner can collect.
    assert text.count("Aiv0CrossRankSync(2U)") == 2
    acquire = process.index("WaitUntilGmFlagAtLeast(Aiv0Arrivals(2U), static_cast<int32_t>(2U * blockNum_))")
    assert process.index("deferredSharedGrads || doDispatchedDuringShared") < acquire < process.index("gradients_.Reduce(")


def test_counter_and_fix_publication_order():
    for path, anchor in (
        (NATIVE / "mega_moe_wave_a8w8.hpp", "AscendC::AtomicAdd(done,"),
        (NATIVE / "stage/mega_moe_w8a8_schedule_backward.hpp", "AscendC::AtomicAdd(reinterpret_cast"),
        (NATIVE / "stage/mega_moe_gmm2_combine.hpp", "AscendC::AtomicAdd(gmmAddrInfo.combineRowsReady + pendingFixGroup"),
        (BF16 / "mega_moe_bf16_backward.hpp", "AtomicAdd(doReleased,"),
        (BF16 / "epilogue/block_epilogue_swiglu_bf16.hpp", "AscendC::AtomicAdd(groupFlagListGmAddr_"),
    ):
        lines = path.read_text(encoding="utf-8").splitlines()
        index, = (i for i, line in enumerate(lines) if anchor in line)
        for offset in (-1, 1):
            assert "MemDsbT::ALL>" in lines[index + offset], (path, anchor, offset)
    for path in (NATIVE / "common/mega_moe_types.hpp", BF16 / "common/mega_moe_fix_carry.hpp"):
        text = path.read_text(encoding="utf-8")
        start = text.index("AscendC::WaitFlag<AscendC::HardEvent::FIX_S>")
        batch = text[start : text.index("count = 0;", start)]
        assert batch.index("MemDsbT::ALL>") < batch.index("if (tag)") < batch.rindex("MemDsbT::ALL>")


def test_native_lagged_wave_is_finished_once():
    wave = (NATIVE / "mega_moe_wave_a8w8.hpp").read_text(encoding="utf-8")
    assert "if (wave != 0) finishWave(wave - 1, pending);" in wave
    assert "if (lagGmm2 && wave != 0) finishWave(wave - 1, pending);" in wave
    assert "finishWave(wave, current);" in wave
    assert "activationReady(gmm2Queue.pending)" not in wave
