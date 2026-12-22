"""Isolate compute from mixed communication headers at benchmark build time.

Include unmodified training headers wherever possible. For functions sharing a
class with SHMEM transport, retain named source ranges, substitute dense row
metadata and omit transport waits. Keep the generated headers in the build
directory so a change to the production schedule is reviewable.
"""

from pathlib import Path

KERNEL = Path(__file__).resolve().parents[3] / "csrc/kernels/mega_moe"


def text(name):
    return (KERNEL / name).read_text(encoding="utf8")


def write(root, name, value):
    if value.count("{") != value.count("}"):
        raise ValueError(f"unbalanced training fragment in {name}")
    (root / name).write_bytes(value.encode())


def segment(source, start, stop, occurrence=0):
    i = source.index(start, occurrence)
    return source[i : source.index(stop, i + len(start))]


def patch(source, before, after):
    if source.count(before) != 1:
        raise ValueError(f"expected one training anchor: {before!r}")
    return source.replace(before, after)


def cut(src, start, stop):
    return patch(src, segment(src, start, stop), "")


def fn(name):
    return "__aicore__ inline void FusedTrain::" + name + "("


def forward(root):
    g = text("stage/mega_moe_gmm2_combine.hpp")
    # Preserve the license, generic GMM2 input, scheduler, FIX and wrapper.
    s = g[: g.index("#ifndef MEGA_MOE_GMM2_COMBINE_H")]
    s += "namespace MegaMoeImpl {\nusing namespace AscendC;\n"
    s += segment(
        g,
        "// Prefetch, FIX batching",
        "template <typename ElementC, typename MakeLayoutC, typename Scheduler, typename TensorC, typename Config>",
    )
    s += segment(
        g,
        "template <uint8_t CombineQuantMode, typename BlockMmad, typename ElementC, bool IsLayered = false,",
        "template <typename ElementC, bool IsShared, bool IsLayered, bool NotifyCombineTileReady, bool TokenCombine,",
    )
    s += segment(g, "}  // namespace GmmKernel", "\n}\n") + "\n}\n"
    if s.count("inline void RunGmm2Generic") != 1:
        raise ValueError("GMM2 wrapper changed")
    # AIC produces combineRowsReady. No peer data, AIV transport or
    # CombineTokenRange definition exists in the local replay.
    s = cut(s, "    } else if constexpr (NotifyCombineTileReady) {", "\n    }\n}\n")
    write(root, "fwd_down.hpp", s + "} // namespace MegaMoeImpl\n")


def backward(root):
    h = text("mega_moe_w8a8_backward.hpp")
    s = text("stage/mega_moe_w8a8_schedule_backward.hpp")
    v = text("stage/mega_moe_w8a8_vector_backward.hpp")
    shared = text("stage/mega_moe_shared_bf16.hpp")
    header = h[: h.index("__aicore__ inline void FusedTrain::Copy(")]
    header = cut(
        header, '#include "epilogue/topk_grad_reduce.hpp"', '#include "stage/mega_moe_staged_wave_backward.hpp"'
    )
    header = cut(
        header, '#include "stage/mega_moe_unpermute_bf16.hpp"', '#include "stage/mega_moe_shared_bf16.hpp"'
    )
    header = cut(header, "// Flag 6", "class FusedTrain")
    header = patch(
        header,
        "    __aicore__ inline void Backward();",
        """    __aicore__ inline void Replay(uint32_t mode);
    bool live_ = false;
    uint32_t mode_ = 0;
""",
    )
    # Replay dense local slots only. Replicas, collective bookkeeping and
    # network credit state have no backing addresses in this arena.
    header = cut(header, '#include "common/mega_moe_gradient_tiles.hpp"', '#include "epilogue/block_epilogue_mx_quant_backward.hpp"')
    header = cut(header, "    MegaMoeBalance::GradientTiles gradientTiles_", "    __aicore__ inline uint64_t DgradExpert")
    header = cut(header, "        if (a.balanceMap && expert", "        const uint64_t bytes =")
    header = cut(header, "    __aicore__ inline void RecordReplicaRelease", "    MegaMoeTrainTimerDevice* timer_;")
    header = cut(header, "    // Per-Cube cursor", "    __aicore__ inline uint32_t RotatedStart")
    header = cut(header, "    __aicore__ inline bool CanRunReadyDw1Tile", "    __aicore__ inline uint32_t WeightBytes")
    header = cut(header, "    __aicore__ inline bool UsesBackwardUdma", "    __aicore__ inline GM_ADDR Addr")
    header = cut(header, "    __aicore__ inline GM_ADDR Peer", "    __aicore__ inline uint64_t DqData")
    header = cut(header, "        if (splitDy_.Contains(e))", "    __aicore__ inline uint64_t DqScale")
    header = patch(header, "    __aicore__ inline uint64_t DqScale", """        return a.packedY + uint64_t(Begin(e)) * a.hidden * 2U;
    }
    __aicore__ inline uint64_t DqScale""")
    header = cut(header, "    __aicore__ inline uint32_t TokenPitch", "    template <bool WaitForVector = true>")
    header = cut(header, "    __aicore__ inline void PublishDy", "    __aicore__ inline void GradientTile")
    header = cut(header, "    __aicore__ inline void TokenQuantRange", "    __aicore__ inline void QuantizeDzTokens")
    header = cut(header, "    __aicore__ inline bool UsesFlexVectorPath", "    __aicore__ inline uint32_t RowFlagCount")
    header = cut(header, "    __aicore__ inline bool AggregatesDzDone", "    __aicore__ inline __gm__ int32_t* DzStripeReady")
    header = header[:header.index("    struct ExpertPeerEnds")]
    header += """
    uint32_t dw1Phase_ = 0;
    static constexpr bool readyGrad_ = false;
    __aicore__ inline bool UsesDyStripes(uint32_t, uint32_t) const {return false;}
    __aicore__ inline uint32_t Begin(uint32_t e) const {return e * ReplayShape::rows;}
    __aicore__ inline uint32_t Rows(uint32_t) const {return ReplayShape::rows;}
    __aicore__ inline uint32_t TokenPitch(uint32_t) const {return ReplayShape::rows;}
    __aicore__ inline uint32_t PadBegin(uint32_t e) const {return Begin(e);}
    __aicore__ inline WavePlan LoadWavePlan(uint32_t, uint32_t rows, uint32_t precedingTiles) const
    {
        return WavePlan(rows, a.ffn, GetBlockNum(), a.rank * (rows / a.world), precedingTiles, ReplayShape::chunk);
    }
    __aicore__ inline void ComputeDBTiles();
    __aicore__ inline void ConsumeGradientTiles();
    __aicore__ inline void ConsumeGradientTile(uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, bool);
    __aicore__ inline void PrepareSharedGradientInputs();
    __aicore__ inline void ComputeStreamedSharedGradients(KernelGemm*);
    __aicore__ inline Gemm::Params MakeDw1Params(uint32_t, uint32_t) const;
    __aicore__ inline Gemm::Params MakeDw2Params(uint32_t, uint32_t) const;
    __aicore__ inline Gemm::Params MakeOutputParams(bool, uint32_t, uint32_t) const;
    __aicore__ inline void ComputeEarlyDw2();
    __aicore__ inline void ComputeWgrad();
};
"""
    header += segment(h, "template <bool WaitForVector>\n" + fn("LoadBFMatrix"), "__aicore__ inline __gm__ int32_t* FusedTrain::SharedDyReady")
    header += patch(v[:v.index("// Across independent rows,")], '#include "mega_moe_w8a8_hp_pipe.hpp"', '#include "stage/mega_moe_w8a8_hp_pipe.hpp"')
    header += segment(v, "// Token-direction MX quantization", fn("TokenQuantRange"))
    header += segment(v, fn("TokenQuantRows"), fn("DecodeRange"))
    header += cut(s[:s.index(fn("FenceReturnedDxDp"))], "// D_WGRAD_READY uses only", "// DZ_DONE[0]")
    header += segment(s, fn("PublishDzFeature"), "// AIV0 only. Match")
    header += patch(segment(s, "__aicore__ inline Gemm::Params FusedTrain::MakeOutputParams", "__aicore__ inline bool FusedTrain::UsesEarlyGuestDx"), "a.packedY +", "a.output +")
    header += segment(s, "__aicore__ inline Gemm::Params FusedTrain::MakeDw2Params", "__aicore__ inline bool FusedTrain::CanBorrowDw2")
    header += segment(s, "__aicore__ inline Gemm::Params FusedTrain::MakeDw1Params", "// Borrow exactly one local tile")

    # Preserve the producer's ping-pong FIX completion and the consumer's
    # per-Cube iteration order. All dY planes are ready on entry.
    db = segment(s, fn("ComputeDBTiles"), fn("PublishDzFeature"))
    db = cut(db, "    dw2Job_ =", "    uint32_t precedingTiles")
    db = patch(db, "BackwardExpert(visit)", "visit")
    db = patch(db, "replica_.IsReplicaSlot(e)", "false")
    db = cut(db, "                    if (hasPendingDb", "                    MegaMoeTrainTimerPassiveScope timer(")
    db = cut(db, "                        if (replicaWeights)", "                        cubeGemm->Run(")
    db = cut(db, "                            const uint32_t nextRows =", "                                cubeGemm->PrefetchNext(params, 0, nextRow")
    db = patch(db, "true, nextReady", "true, true")
    db = patch(db, "                        ++sequence;", "                        if (!live_) continue;\n                        ++sequence;")
    db = cut(db, "        } else {\n            retirePendingDb();", "    }\n    retirePendingDb();\n}")
    header += patch(db, "            precedingTiles += plan.tiles;", "            precedingTiles += plan.tiles;\n        }")
    grad = segment(s, "            plan.ForEachDhpRow(worker, cols,", "                                   bool issuedDx =")
    body = (Path(__file__).parent / "dense.hpp").read_text(encoding="utf8")
    header += patch(body, "    // INSERT_DHP_ROWS", grad)
    header += segment(s, fn("PrepareSharedGradientInputs"), fn("ComputeStreamedSharedGradients"))
    stream = segment(s, fn("ComputeStreamedSharedGradients"), "__aicore__ inline uint32_t FusedTrain::BackwardReplicaWeightWorkers")
    stream = stream.replace("if (s.mxDy.data) {", "if (mode_ <= 3U || mode_ == 5U) {", 1)
    stream = patch(
        stream,
        "                    MegaMoeImpl::WaitUntilGmFlagAtLeast",
        "                    if (live_) MegaMoeImpl::WaitUntilGmFlagAtLeast",
    )
    stream = stream[: stream.index("    } else {\n        for (uint32_t side")]
    stream += """    }
    if(mode_ == 5U) return;
    if(live_) WaitWorkers(SHARED_VECTOR, 0, workers);
    auto *vectorReady = live_ ? reinterpret_cast<__gm__ int32_t*>(FlagAddress(SHARED_VECTOR, 0, 0)) : nullptr;
    auto& gemm = *sharedGemm;
    constexpr bool DxAlreadyComputed = true;
    using MegaMoeSharedBF16::TokenDzSlot;
    using MegaMoeSharedBF16::TokenDzTarget;
"""
    stream += segment(
        shared,
        "    const uint32_t pad = (s.m + 63)",
        "    }\n    for (uint32_t i = 0; i < 2; ++i)",
        shared.index("void BackwardGradientsWithGemm("),
    )
    stream = patch(stream, "    gemm.RunWeight(dw2Params", "    if (mode_ != 6U) gemm.RunWeight(dw2Params")
    stream = patch(stream, "    if (jointDw1) {", "    if (jointDw1 && mode_ != 7U) {")
    stream += "    }\n}\n"
    header += stream
    pre = segment(
        s, "        KernelGemm persistentGemm", "            ComputeStreamedSharedGradients(&persistentGemm)"
    )
    pre = cut(pre, "                    if (s.useRoutedQuantizedInput", "                    MegaMoeTrainTimerPassiveScope actual")
    pre = patch(pre, "if (sharedUsesPersistentGemm)", "if (mode <= 4U)")
    pre = patch(
        pre,
        "                    SyncFunc<HardEvent::FIX_S>();",
        "                    if (live_) {\n                        SyncFunc<HardEvent::FIX_S>();",
    )
    pre = patch(
        pre,
        "                    AscendC::AtomicAdd(ready + row * MegaMoeImpl::INT_CACHELINE, 1);",
        "                        AscendC::AtomicAdd(ready + row * MegaMoeImpl::INT_CACHELINE, 1);\n                    }",
    )
    header += (
        """
__aicore__ inline void FusedTrain::Replay(uint32_t mode) {
    live_ = mode == 2U || mode == 3U;
    mode_ = mode;
    bool routed = mode == 1U || mode == 2U;
    if constexpr (g_coreType == AIV) {
        if (live_) {
            const auto old = GetCtrlSpr<60,60>();
            if (old != 0) SetCtrlSpr<60,60>(0);
            if ((VCore() & 1U) == 0U) PrepareSharedGradientInputs();
            if (routed) {
                ConsumeGradientTiles();
            }
            PipeBarrier<PIPE_ALL>();
            if (old != 0) {
                SyncFunc<HardEvent::V_S>();
                SetCtrlSpr<60,60>(old);
            }
        }
    } else {
"""
        + pre
        + """        }
        if (mode != 4U) ComputeStreamedSharedGradients(&persistentGemm);
        if (routed) {
"""
        + """        dw1Phase_ = Dw1RotationPhase(Dw1Tiles(), a.experts, GetBlockNum());
        ComputeDBTiles();
        ComputeEarlyDw2();
        ComputeWgrad();
"""
        + """
        }
        SyncFunc<HardEvent::FIX_S>();
    }
}
} // namespace MegaMoeTrainW8A8
"""
    )
    header = cut(header, "#else\n    for (uint32_t base = 0; base < rows;", "#endif")
    write(root, "bwd_train.hpp", header)
