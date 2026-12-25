// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// Ordinary W8A8 tile policy: no BF16 adaptive/slow-group specialization.
#pragma once
#include "kernel_operator.h"
#include "mc2_common/mc2_kernel_utils.hpp"
#include "catlass/arch/resource.hpp"
#include "catlass/gemm/kernel/mx_matmul_tla.hpp"
#define CATLASS_GEMM_BLOCK_BLOCK_MMAD_HSTU_QK_SPLIT_ROW_TLA_HPP
#define CATLASS_GEMM_BLOCK_BLOCK_MMAD_HSTU_PV_SPLIT_ROW_TLA_HPP
#include "catlass/gemm/block/block_mmad.hpp"
#undef CATLASS_GEMM_BLOCK_BLOCK_MMAD_HSTU_PV_SPLIT_ROW_TLA_HPP
#undef CATLASS_GEMM_BLOCK_BLOCK_MMAD_HSTU_QK_SPLIT_ROW_TLA_HPP
#include "catlass/gemm/block/block_swizzle.hpp"
#include "catlass/gemm/tile/tile_copy.hpp"
#include "catlass/layout/layout.hpp"
#include "tla/layout.hpp"
#include "block_mmad_mx.hpp"
#include "mega_moe_mx_row_pitch.hpp"
#include "w8a8_tuning.hpp"
#include "../common/mega_moe_weight_swizzle.hpp"
#include "../common/mega_moe_w8a8_wgrad_schedule.hpp"

namespace MegaMoeTrainW8A8 {
using MxKSegment = Catlass::Gemm::Block::MxKSegment;
using Arch = Catlass::Arch::Ascend950;
using Data = float8_e4m3_t;
using Scale = float8_e8m0_t;
using Output = bfloat16_t;
using Row = Catlass::layout::RowMajor;
using Col = Catlass::layout::ColumnMajor;
using ScaleA = decltype(tla::MakeMxScaleLayout<Scale, Row, false>(uint32_t{}, uint32_t{}));
using L1 = TunedMxPolicy::L1Tile;
using L0 = tla::Shape<tla::Int<256>, tla::Int<256>, tla::Int<128>>;
using Policy = Catlass::Gemm::MmadMx<Arch, true>;
// Scale writers/readers bypass L2, including reinterpreted E8M0 pairs.
// Locally received/quantized FP8 data use NORMAL on both MTE3 and MTE2;
// repeated A/B tile reads can reuse L2 without retaining stale generations.
template <class Delegate>
struct TrainingGmRead {
    template <class TensorDst, class TensorSrc>
    __aicore__ inline void operator()(const TensorDst& dst, const TensorSrc& src)
    {
        auto fresh = src;
        fresh.data().SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
        Delegate copy;
        copy(dst, fresh);
    }
};
template <class Delegate>
struct TrainingGmWrite {
    template <class TensorDst, class TensorSrc>
    __aicore__ inline void operator()(const TensorDst& dst, const TensorSrc& src, uint8_t flag = 0)
    {
        auto fresh = dst;
        fresh.data().SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
        Delegate copy;
        copy(fresh, src, flag);
    }
};
using Scheduler = Catlass::Gemm::Block::GemmIdentityBlockSwizzle<3, 1>;

template <class BLayout>
struct BackwardMx {
    using ScaleB = decltype(tla::MakeMxScaleLayout<Scale, BLayout, true>(uint32_t{}, uint32_t{}));
    using BaseCopy = Catlass::Gemm::Tile::PackedMxTileCopyTla<
        Arch, Data, Row, Data, BLayout, Scale, ScaleA, Scale, ScaleB, Output, Row>;
    struct Copy : BaseCopy {
        template <class T>
        using CopyL0CToDst = TrainingGmWrite<typename BaseCopy::template CopyL0CToDst<T>>;
    };
    using Mmad = Catlass::Gemm::Block::BlockMmadTla<Policy, L1, L0, Data, Data, Output, void, Copy>;
    using Gemm = Catlass::Gemm::Kernel::MxMatmulTla<Mmad, void, Scheduler>;
};
using Gemm = BackwardMx<Col>::Gemm;

__aicore__ inline Catlass::GemmCoord WeightBlockCoord(const Catlass::GemmCoord& shape, uint32_t job)
{
#if defined(DEEPEP_MEGAMOE_W8A8_TRAINING)
    const auto coord = SwizzleWeightTile(job, (shape.m() + 255) / 256, (shape.n() + 255) / 256);
    return {coord.m, coord.n, 0};
#else
    return Scheduler(shape, Catlass::MatrixCoord{256U, 256U}).GetBlockCoord(job);
#endif
}

// All MMAD layouts share the kernel's TPipe and own its hard events in disjoint scopes.
template <class BLayout>
class FullKGemm {
    using Copy = typename BackwardMx<BLayout>::Copy;
    using Params = typename BackwardMx<BLayout>::Gemm::Params;
#if defined(DEEPEP_MEGAMOE_W8A8_TRAINING)
    Catlass::Gemm::Block::MegaMoeResource scratch_;
    using ActiveMmad = Catlass::Gemm::Block::MegaMoeBlockMmadMx<TunedMxPolicy, L1, L0, Data, Data, Output, void, Copy,
        Catlass::Gemm::Tile::TileMmadTla<Arch, Data, typename Copy::LayoutTagL1A>,
        true, TunedMxPolicy::kScaleStages, true, false>;
    ActiveMmad mm;
#else
    typename BackwardMx<BLayout>::Mmad mm;
#endif

public:
    __aicore__ inline explicit FullKGemm(Catlass::Arch::Resource<Arch>& resource)
#if defined(DEEPEP_MEGAMOE_W8A8_TRAINING)
        : mm(scratch_)
#else
        : mm(resource)
#endif
    {
    }
    __aicore__ inline void PrefetchNext(const Params& p, uint32_t nextJob,
                                        uint32_t explicitM = 0xffffffffU, uint32_t explicitN = 0,
                                        bool weightOrder = false, bool cacheScaleB = false,
                                        bool prefetchA = false)
    {
#if defined(DEEPEP_MEGAMOE_W8A8_TRAINING)
        Scheduler scheduler(p.problemShape, Catlass::MatrixCoord{256U, 256U});
        if (explicitM == 0xffffffffU && nextJob >= scheduler.GetCoreLoops()) return;
        const auto coord = explicitM == 0xffffffffU
            ? (weightOrder ? WeightBlockCoord(p.problemShape, nextJob) : scheduler.GetBlockCoord(nextJob))
            : Catlass::GemmCoord{explicitM, explicitN, 0};
        const auto shape = scheduler.GetActualBlockShape(coord);
        if (shape.n() != 256U || shape.k() < 64U || (shape.k() % 64U) != 0U) return;
        AscendC::GlobalTensor<Data> gb;
        AscendC::GlobalTensor<Scale> sb;
        gb.SetGlobalBuffer((__gm__ Data*)p.ptrB);
        sb.SetGlobalBuffer((__gm__ Scale*)p.ptrMxScaleB);
        gb.SetL2CacheHint(p.problemShape.m() > 256 ? AscendC::CacheMode::CACHE_MODE_NORMAL
                                                   : AscendC::CacheMode::CACHE_MODE_DISABLE);
        sb.SetL2CacheHint((cacheScaleB || p.problemShape.m() > 256) ? AscendC::CacheMode::CACHE_MODE_NORMAL
                                                                    : AscendC::CacheMode::CACHE_MODE_DISABLE);
        auto b = tla::MakeTensor(gb, p.layoutB, Catlass::Arch::PositionGM{});
        auto bs = tla::MakeTensor(sb, p.layoutMxScaleB, Catlass::Arch::PositionGM{});
        auto bv = tla::GetTile(b, tla::MakeCoord(0U, coord.n() * 256), tla::MakeShape(shape.k(), shape.n()));
        auto bvs = tla::GetTile(bs, tla::MakeCoord(0U, coord.n() * 256), tla::MakeShape(shape.k() / 32, shape.n()));
        if (prefetchA) {
            AscendC::GlobalTensor<Data> ga;
            AscendC::GlobalTensor<Scale> sa;
            ga.SetGlobalBuffer((__gm__ Data*)p.ptrA);
            sa.SetGlobalBuffer((__gm__ Scale*)p.ptrMxScaleA);
            ga.SetL2CacheHint(p.problemShape.n() > 256 ? AscendC::CacheMode::CACHE_MODE_NORMAL
                                                       : AscendC::CacheMode::CACHE_MODE_DISABLE);
            sa.SetL2CacheHint(p.problemShape.n() > 256 ? AscendC::CacheMode::CACHE_MODE_NORMAL
                                                       : AscendC::CacheMode::CACHE_MODE_DISABLE);
            auto a = tla::MakeTensor(ga, p.layoutA, Catlass::Arch::PositionGM{});
            auto as = tla::MakeTensor(sa, p.layoutMxScaleA, Catlass::Arch::PositionGM{});
            auto av = tla::GetTile(a, tla::MakeCoord(coord.m() * 256, 0U), tla::MakeShape(shape.m(), shape.k()));
            auto avs = tla::GetTile(as, tla::MakeCoord(coord.m() * 256, 0U), tla::MakeShape(shape.m(), shape.k() / 32));
            mm.PrefetchTile(av, avs, bv, bvs, shape.m(), shape.n(), shape.k());
        } else {
            mm.PrefetchWeight(bv, bvs, shape.n(), shape.k());
        }
#else
        (void)p; (void)nextJob; (void)explicitM; (void)explicitN; (void)weightOrder; (void)cacheScaleB; (void)prefetchA;
#endif
    }
    template <bool TransposeWeightGrad = false, class Result = Output>
    __aicore__ inline void Run(const Params& p, uint32_t singleJob = 0xffffffffU,
                               uint32_t explicitM = 0xffffffffU, uint32_t explicitN = 0,
                               uint32_t lastJob = 0xffffffffU, bool weightOrder = false,
                               bool syncEnd = true, bool cacheScaleB = false,
                               MxKSegment segment = MxKSegment::Complete, uint32_t firstSplit = 0xffffffffU)
    {
        AscendC::GlobalTensor<Data> ga, gb;
        AscendC::GlobalTensor<Scale> sa, sb;
        AscendC::GlobalTensor<Result> gc;
        ga.SetGlobalBuffer((__gm__ Data*)(TransposeWeightGrad ? p.ptrB : p.ptrA));
        gb.SetGlobalBuffer((__gm__ Data*)(TransposeWeightGrad ? p.ptrA : p.ptrB));
        sa.SetGlobalBuffer((__gm__ Scale*)(TransposeWeightGrad ? p.ptrMxScaleB : p.ptrMxScaleA));
        sb.SetGlobalBuffer((__gm__ Scale*)(TransposeWeightGrad ? p.ptrMxScaleA : p.ptrMxScaleB));
        gc.SetGlobalBuffer((__gm__ Result*)p.ptrC);
        // Cache scales in L2 whenever reused across multiple tiles (>256 along orthogonal dim).
        ga.SetL2CacheHint(p.problemShape.n() > 256 ? AscendC::CacheMode::CACHE_MODE_NORMAL
                                                   : AscendC::CacheMode::CACHE_MODE_DISABLE);
        gb.SetL2CacheHint(p.problemShape.m() > 256 ? AscendC::CacheMode::CACHE_MODE_NORMAL
                                                   : AscendC::CacheMode::CACHE_MODE_DISABLE);
        sa.SetL2CacheHint(p.problemShape.n() > 256 ? AscendC::CacheMode::CACHE_MODE_NORMAL
                                                   : AscendC::CacheMode::CACHE_MODE_DISABLE);
        sb.SetL2CacheHint((cacheScaleB || p.problemShape.m() > 256) ? AscendC::CacheMode::CACHE_MODE_NORMAL
                                                                    : AscendC::CacheMode::CACHE_MODE_DISABLE);
        const uint32_t m = p.problemShape.m(), n = p.problemShape.n();
        // Transposing dW swaps the operands. MakeParams gives both the same
        // physical token pitch, which can exceed the logical reduction extent.
        const uint32_t pitch = tla::get<0>(p.layoutA.stride());
        const uint32_t sk = (pitch + 63U) / 64U * 2U;
        auto a = tla::MakeTensor(ga, TransposeWeightGrad ? tla::MakeLayout<Data, Row>(n, pitch) : p.layoutA,
                                 Catlass::Arch::PositionGM{});
        auto b = tla::MakeTensor(gb, TransposeWeightGrad ? tla::MakeLayout<Data, BLayout>(pitch, m) : p.layoutB,
                                 Catlass::Arch::PositionGM{});
        auto as = tla::MakeTensor(
            sa, TransposeWeightGrad ? tla::MakeMxScaleLayout<Scale, Row, false>(n, sk) : p.layoutMxScaleA,
            Catlass::Arch::PositionGM{});
        auto bs = tla::MakeTensor(
            sb, TransposeWeightGrad ? tla::MakeMxScaleLayout<Scale, BLayout, true>(sk, m) : p.layoutMxScaleB,
            Catlass::Arch::PositionGM{});
        auto c = tla::MakeTensor(gc,
                                 tla::MakeLayout<Result, Row>(TransposeWeightGrad ? n : m, TransposeWeightGrad ? m : n),
                                 Catlass::Arch::PositionGM{});
        Scheduler scheduler(p.problemShape, Catlass::MatrixCoord{256U, 256U});
#if !defined(DEEPEP_MEGAMOE_W8A8_TRAINING)
        if (singleJob == 0xffffffffU) mm.RestoreStatus();
#endif
        const uint32_t first = singleJob == 0xffffffffU ? AscendC::GetBlockIdx() : singleJob;
        const uint32_t end =
            lastJob != 0xffffffffU ? lastJob : (singleJob == 0xffffffffU ? scheduler.GetCoreLoops() : singleJob + 1);
        for (uint32_t job = first; job < end; job += AscendC::GetBlockNum()) {
            // A split weight-gradient tail gives two consecutive owners to each logical tile.
            const bool split = job >= firstSplit;
            const uint32_t logical = split ? firstSplit + (job - firstSplit) / 2U : job;
            auto coord = explicitM == 0xffffffffU
                             ? (weightOrder ? WeightBlockCoord(p.problemShape, logical) : scheduler.GetBlockCoord(logical))
                             : Catlass::GemmCoord{explicitM, explicitN, 0};
            auto shape = scheduler.GetActualBlockShape(coord);
            if constexpr (TransposeWeightGrad) {
                // Keep the scheduler's tile ownership and readiness in (M, N) order.
                // Swapping the operands writes (N, M) directly and retains the K traversal.
                coord = Catlass::GemmCoord{coord.n(), coord.m(), coord.k()};
                shape = Catlass::GemmCoord{shape.n(), shape.m(), shape.k()};
            }
            // Split physical N after the optional operand swap. Both halves retain full K.
            const uint32_t col = coord.n() * 256U + (split ? ((job - firstSplit) & 1U) * 128U : 0U);
            if (split) shape = Catlass::GemmCoord{shape.m(), 128U, shape.k()};
            auto av = tla::GetTile(a, tla::MakeCoord(coord.m() * 256, 0U), tla::MakeShape(shape.m(), shape.k()));
            auto bv = tla::GetTile(b, tla::MakeCoord(0U, col), tla::MakeShape(shape.k(), shape.n()));
            auto avs = tla::GetTile(as, tla::MakeCoord(coord.m() * 256, 0U), tla::MakeShape(shape.m(), shape.k() / 32));
            auto bvs = tla::GetTile(bs, tla::MakeCoord(0U, col), tla::MakeShape(shape.k() / 32, shape.n()));
            auto cv =
                tla::GetTile(c, tla::MakeCoord(coord.m() * 256, col), tla::MakeShape(shape.m(), shape.n()));
#if defined(DEEPEP_MEGAMOE_W8A8_TRAINING)
            if constexpr (std::is_same_v<Result, float>) {
                // Check physical M/N after transposition and any dW tail split.
                if (weightOrder && segment == MxKSegment::Complete &&
                    UseDualNWeightTile(shape.m(), shape.n(), shape.k())) {
                    mm.template operator()<true>(av, bv, cv, shape, avs, bvs, {}, segment);
                } else {
                    mm(av, bv, cv, shape, avs, bvs, {}, segment);
                }
            } else {
                mm(av, bv, cv, shape, avs, bvs, {}, segment);
            }
            const uint32_t nextJob = job + AscendC::GetBlockNum();
            if (explicitM == 0xffffffffU && nextJob < end && nextJob < firstSplit) {
                auto ncoord = weightOrder ? WeightBlockCoord(p.problemShape, nextJob)
                                          : scheduler.GetBlockCoord(nextJob);
                auto nshape = scheduler.GetActualBlockShape(ncoord);
                if constexpr (TransposeWeightGrad) {
                    ncoord = Catlass::GemmCoord{ncoord.n(), ncoord.m(), ncoord.k()};
                    nshape = Catlass::GemmCoord{nshape.n(), nshape.m(), nshape.k()};
                }
                if (nshape.n() == 256U && nshape.k() >= 64U && (nshape.k() % 64U) == 0U) {
                    auto nav = tla::GetTile(a, tla::MakeCoord(ncoord.m() * 256, 0U),
                                            tla::MakeShape(nshape.m(), nshape.k()));
                    auto navs = tla::GetTile(as, tla::MakeCoord(ncoord.m() * 256, 0U),
                                             tla::MakeShape(nshape.m(), nshape.k() / 32));
                    auto nbv = tla::GetTile(b, tla::MakeCoord(0U, ncoord.n() * 256),
                                            tla::MakeShape(nshape.k(), nshape.n()));
                    auto nbvs = tla::GetTile(bs, tla::MakeCoord(0U, ncoord.n() * 256),
                                             tla::MakeShape(nshape.k() / 32, nshape.n()));
                    mm.PrefetchTile(nav, navs, nbv, nbvs, nshape.m(), nshape.n(), nshape.k());
                }
            }
#else
            mm(av, bv, cv, shape, avs, bvs);
#endif
        }
        if (singleJob == 0xffffffffU && syncEnd) AscendC::PipeBarrier<PIPE_ALL>();
    }
    __aicore__ inline void RunWeight(const Params& p, bool transposed, bool fp32, uint32_t job = 0xffffffffU,
                                     uint32_t lastJob = 0xffffffffU, uint32_t firstSplit = 0xffffffffU)
    {
        if (fp32) {
            if (transposed) {
                Run<true, float>(p, job, 0xffffffffU, 0, lastJob, true, false, false,
                                 MxKSegment::Complete, firstSplit);
            } else {
                Run<false, float>(p, job, 0xffffffffU, 0, lastJob, true, false, false,
                                  MxKSegment::Complete, firstSplit);
            }
        } else if (transposed) {
            Run<true>(p, job, 0xffffffffU, 0, lastJob, true, false, false);
        } else {
            Run<false>(p, job, 0xffffffffU, 0, lastJob, true, false, false);
        }
    }
    __aicore__ inline void RunWeightTile(const Params& p, uint32_t job, bool transposed, bool fp32)
    {
        RunWeight(p, transposed, fp32, job, job + 1);
    }
    __aicore__ inline void RunWeightRange(const Params& p, uint32_t first, bool transposed, bool fp32)
    {
        const uint32_t jobs = ((p.problemShape.m() + 255) / 256) * ((p.problemShape.n() + 255) / 256);
        RunWeight(p, transposed, fp32, first, jobs);
    }
};
struct VectorNoGemm {
    __aicore__ inline explicit VectorNoGemm(Catlass::Arch::Resource<Arch>&) {}
    __aicore__ inline void PrefetchNext(const Gemm::Params&, uint32_t, uint32_t = 0xffffffffU, uint32_t = 0,
                                        bool = false, bool = false, bool = false) {}
    template <bool TransposeWeightGrad = false, class Result = Output, class Params>
    __aicore__ inline void Run(const Params&, uint32_t = 0xffffffffU, uint32_t = 0xffffffffU, uint32_t = 0,
                               uint32_t = 0xffffffffU, bool = false, bool = true, bool = false,
                               MxKSegment = MxKSegment::Complete, uint32_t = 0xffffffffU) {}
    __aicore__ inline void RunWeight(const Gemm::Params&, bool, bool, uint32_t = 0xffffffffU,
                                     uint32_t = 0xffffffffU, uint32_t = 0xffffffffU) {}
    __aicore__ inline void RunWeightTile(const Gemm::Params&, uint32_t, bool, bool) {}
    __aicore__ inline void RunWeightRange(const Gemm::Params&, uint32_t, bool, bool) {}
};
template <class BLayout>
using KernelGemmFor = std::conditional_t<g_coreType == AscendC::AIC, FullKGemm<BLayout>, VectorNoGemm>;
using KernelGemm = KernelGemmFor<Col>;

// B is physically [N,K] row-major (logically [K,N] column-major).
// Both scale arrays are physically [..., ceil(K/64), 2].
#if defined(__NPU_DEVICE__) || defined(__ASC_NPU_HOST__)
__host_aicore__
#elif defined(__CCE__)
__host__ __aicore__
#endif
    inline Gemm::Params
    MakeParams(GM_ADDR a, GM_ADDR b, GM_ADDR sa, GM_ADDR sb, GM_ADDR c, uint32_t m, uint32_t n, uint32_t k,
               uint32_t pitch = 0)
{
    // Strides can exceed the iteration extent. Prefetch and MMAD still use k.
    const uint32_t stride = pitch ? pitch : k;
    const uint32_t sk = (stride + 63) / 64 * 2;
    return {Catlass::GemmCoord(m, n, k),
            a,
            tla::MakeLayout<Data, Row>(m, stride),
            b,
            tla::MakeLayout<Data, Col>(stride, n),
            sa,
            tla::MakeMxScaleLayout<Scale, Row, false>(m, sk),
            sb,
            tla::MakeMxScaleLayout<Scale, Col, true>(sk, n),
            c,
            tla::MakeLayout<Output, Row>(m, n)};
}

// Interleaved receive buffers change only the activation and activation-scale pitches.
template <class BLayout = Col>
__aicore__ inline typename BackwardMx<BLayout>::Gemm::Params MakeReceivedParams(
    GM_ADDR a, GM_ADDR b, GM_ADDR sa, GM_ADDR sb, GM_ADDR c, uint32_t m, uint32_t n, uint32_t k,
    uint32_t rowBytes, uint32_t weightPitch = 0)
{
    // Gate and Up can be column slices of the same [K, 2F] matrix. Keep the
    // parent pitch for both the FP8 data and the paired E8M0 scales.
    const uint32_t parentN = weightPitch ? weightPitch : n;
    return {Catlass::GemmCoord(m, n, k),
            a,
            MegaMoeImpl::GmmKernel::MxRowLayout<Data>(m, k, rowBytes),
            b,
            tla::MakeLayout<Data, BLayout>(k, parentN),
            sa,
            MegaMoeImpl::GmmKernel::MxScaleRowLayout<Scale>(m, k / 32U, rowBytes),
            sb,
            tla::MakeMxScaleLayout<Scale, BLayout, true>(k / 32U, parentN),
            c,
            tla::MakeLayout<Output, Row>(m, n)};
}
}  // namespace MegaMoeTrainW8A8
