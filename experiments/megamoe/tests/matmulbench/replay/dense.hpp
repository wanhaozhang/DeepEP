// Local balanced replay. Include inside MegaMoeTrainW8A8 after the extracted
// training bodies. All input/weight planes are resident and DX is terminal.
__aicore__ inline void FusedTrain::ConsumeGradientTiles()
{
    const uint32_t worker = VCore() / 2, sub = VCore() % 2, workers = GetBlockNum();
    const uint32_t cols = a.ffn / 256;
    uint32_t precedingTiles = 0;
    for (uint32_t e = 0; e < a.experts; ++e) {
        const auto plan = LoadWavePlan(e, Rows(e), precedingTiles);
        uint32_t sequence = 0;
        auto consume = [&](uint32_t row, uint32_t, uint32_t col, uint32_t columns) __aicore__ {
            WaitFlagValue(DB_SEQUENCE, e, worker, ++sequence);
            ConsumeGradientTile(e, row + sub * 128, 128, col, columns, false);
        };
    // INSERT_DHP_ROWS
                               });
        precedingTiles += plan.tiles;
        PublishFlag(DZ_DONE, e, VCore(), 1);
    }
}

__aicore__ inline void FusedTrain::ComputeEarlyDw2()
{
    const uint32_t jobs = (a.hidden / 256) * (a.ffn / 256);
    for (uint32_t e = 0; e < a.experts; ++e) {
        if (live_) WaitWorkers(DZ_DONE, e, VCores());
        const auto dw2 = MakeDw2Params(e, Rows(e));
        if (e + 1 == a.experts) {
            const uint32_t tail = Dw2SplitTail(jobs, GetBlockNum(), a.experts, Rows(e), e,
                                               [&](uint32_t i) __aicore__ { return Rows(i); });
            cubeGemm->RunWeight(dw2, false, true, Dw2Start(e), jobs + tail, jobs - tail);
        } else {
            cubeGemm->RunWeightRange(dw2, Dw2Start(e), false, true);
        }
        const auto dx = MakeOutputParams(true, e, Rows(e));
        cubeGemm->RunDxRange(dx, DxStart(e), ReplayShape::total > 8192U ? 8U : 4U, false,
                            [](uint32_t) __aicore__ {}, [](Scheduler&, uint32_t) __aicore__ {});
    }
}

__aicore__ inline void FusedTrain::ComputeWgrad()
{
    for (uint32_t e = 0; e < a.experts; ++e) {
        cubeGemm->RunWeightRange(MakeDw1Params(e, Rows(e)), Dw1Start(e), false, true);
    }
}
