// Copyright (c) 2026, Lu Lu
// Modified by SimpleBright_Man 2026
#ifndef MEGA_MOE_CATLASS_MX_MATMUL_H
#define MEGA_MOE_CATLASS_MX_MATMUL_H

#include "tensor_api/tensor.h"
#include "catlass/detail/alignment.hpp"
#include "catlass/gemm/block/block_mmad.hpp"
#include "block_mmad_mx.hpp"
#include "mega_moe_mx_row_pitch.hpp"
#include "w8a8_tuning.hpp"
#include "../common/mega_moe_forward_burst.hpp"

namespace MegaMoeImpl::GmmKernel {

// The stage supplies either GM or AIV0 UB output. Select the CATLASS Fixpipe
// primitive by destination; UB must explicitly target AIV0, without splitting.
template <class Base>
struct MxStageTileCopy : Base {
    template <class TensorC>
    struct CopyL0CToDst {
        template <class TensorL0C>
        __aicore__ inline void operator()(const TensorC& dst, const TensorL0C& src, uint8_t unitFlag = 0)
        {
            if constexpr (TensorC::position == AscendC::TPosition::VECCALC) {
                Catlass::Gemm::Tile::CopyL0CToUBTla<Catlass::Arch::Ascend950, TensorL0C, TensorC,
                                                    Catlass::Gemm::Tile::CopyL0CToUBMode::NO_SPLIT,
                                                    Catlass::Gemm::Tile::ScaleGranularity::NO_QUANT, false>
                    copy;
                copy(dst, src, false, unitFlag);
            } else {
                typename Base::template CopyL0CToDst<TensorC> copy;
                copy(dst, src, unitFlag);
            }
        }
    };
};

// Adapter for the stage's tensor-API views. Slices already carry their byte
// offsets; reconstruct TLA views with the parent strides, never compact a tile.
template <class Config, bool WeightRowMajor = false, bool ScaleRowMajor = false>
class CatlassMxMatmul {
    using A = typename Config::ElementAType;
    using B = typename Config::ElementBType;
    using C = typename Config::ElementCType;
    using SA = typename Config::ElementMxScaleAType;
    using SB = typename Config::ElementMxScaleBType;
    using Arch = Catlass::Arch::Ascend950;
    using Row = Catlass::layout::RowMajor;
    using Col = Catlass::layout::ColumnMajor;
    using BLayout = std::conditional_t<Config::IS_WEIGHT_NZ, Catlass::layout::nZ,
                                       std::conditional_t<WeightRowMajor, Row, Col>>;
    using SALayout = decltype(tla::MakeMxScaleLayout<SA, Row, false>(uint32_t{}, uint32_t{}));
    // K-scale pairs are contiguous in both [K/64,N,2] and [N,K/64,2].
    using SBLayoutTag = std::conditional_t<ScaleRowMajor, Row, Col>;
    using SBLayout = decltype(tla::MakeMxScaleLayout<SB, SBLayoutTag, true>(uint32_t{}, uint32_t{}));
    using TileCopy = MxStageTileCopy<
        Catlass::Gemm::Tile::PackedMxTileCopyTla<Arch, A, Row, B, BLayout, SA, SALayout, SB, SBLayout, C, Row, void>>;
    static constexpr bool kTuned = true;
    using Policy = MegaMoeTrainW8A8::TunedMxPolicy;
    using L1 = MegaMoeTrainW8A8::TunedMxPolicy::L1Tile;
    using L0 = tla::Shape<tla::Int<256>, tla::Int<256>, tla::Int<128>>;
    using Block = Catlass::Gemm::Block::MegaMoeBlockMmadMx<Policy, L1, L0, A, B, C, void, TileCopy,
        Catlass::Gemm::Tile::TileMmadTla<Arch, A, typename TileCopy::LayoutTagL1A>,
        kTuned, MegaMoeTrainW8A8::TunedMxPolicy::kScaleStages, kTuned, false>;
    Catlass::Gemm::Block::MegaMoeResource resource_;
    Block block_;
    uint32_t k_ = 0;
    uint32_t n_ = 0;
    uint32_t aRowPitch_ = 0;
    bool burst8_ = false;

    template <class Element, class Tensor, class Layout>
    __aicore__ inline auto GlobalView(const Tensor& src, const Layout& layout)
    {
        AscendC::GlobalTensor<Element> gm;
        gm.SetGlobalBuffer(reinterpret_cast<__gm__ Element*>(src.Data().Get()));
        const bool bypass =
            src.Engine().GetCacheMode() == static_cast<uint8_t>(AscendC::Te::CacheMode::CACHE_MODE_DISABLE);
        gm.SetL2CacheHint(bypass ? AscendC::CacheMode::CACHE_MODE_DISABLE : AscendC::CacheMode::CACHE_MODE_NORMAL);
        return tla::MakeTensor(gm, layout, Catlass::Arch::PositionGM{});
    }

public:
    __aicore__ inline void SetForwardBurst8(bool enabled) { burst8_ = enabled; }
    using BlockShape = AscendC::Shape<int64_t, int64_t, int64_t, int64_t>;
    using ProblemShape = BlockShape;
    struct L1Params {
        uint64_t kL1;
        uint64_t scaleKL1;
        uint32_t l1BufNum = 2;
    };

    __aicore__ inline CatlassMxMatmul() : block_(resource_) {}
    __aicore__ inline ~CatlassMxMatmul()
    {
        AscendC::SetFlag<AscendC::HardEvent::FIX_S>(0);
        AscendC::WaitFlag<AscendC::HardEvent::FIX_S>(0);
    }
    __aicore__ inline void Init(const ProblemShape& shape, const BlockShape&, const L1Params&, bool, bool,
                               uint32_t aRowPitch = 0)
    {
        if (n_ != AscendC::Std::get<1>(shape) || k_ != AscendC::Std::get<2>(shape) || aRowPitch_ != aRowPitch)
            block_.DiscardWeightPrefetch();
        aRowPitch_ = aRowPitch;
        n_ = AscendC::Std::get<1>(shape);
        k_ = AscendC::Std::get<2>(shape);
    }

    template <class TB, class TSB>
    __aicore__ inline void PrefetchWeight(TB& b, TSB& sb, const BlockShape& shape)
    {
        if (k_ >= 64U && (k_ % 64U == 0U)) {
            const uint32_t cols = AscendC::Std::get<1>(shape);
            const uint32_t k = AscendC::Std::get<2>(shape);
            if (cols != 256U || k != k_) return;
            const uint32_t sk = ::CeilDiv(k_, 64U) * 2U;
            auto bv = GlobalView<B>(b, tla::MakeLayout<B, BLayout>(k_, n_));
            auto sv = GlobalView<SB>(sb, tla::MakeMxScaleLayout<SB, SBLayoutTag, true>(sk, n_));
            auto bt = tla::GetTile(bv, tla::MakeCoord(0, 0), tla::MakeShape(k, cols));
            auto st = tla::GetTile(sv, tla::MakeCoord(0, 0), tla::MakeShape(sk, cols));
            block_.PrefetchWeight(bt, st, cols, k);
        }
    }

    template <class TA, class TSA, class TB, class TSB>
    __aicore__ inline void PrefetchTile(TA& a, TSA& sa, TB& b, TSB& sb, const BlockShape& shape)
    {
        if (k_ >= 64U && (k_ % 64U == 0U)) {
            const uint32_t rows = AscendC::Std::get<0>(shape);
            const uint32_t cols = AscendC::Std::get<1>(shape);
            const uint32_t k = AscendC::Std::get<2>(shape);
            if (cols != 256U || k != k_) return;
            const uint32_t sk = ::CeilDiv(k_, 64U) * 2U;
            auto av = GlobalView<A>(a, MxRowLayout<A>(rows, k_, aRowPitch_));
            auto sav = GlobalView<SA>(sa, MxScaleRowLayout<SA>(rows, sk, aRowPitch_));
            auto bv = GlobalView<B>(b, tla::MakeLayout<B, BLayout>(k_, n_));
            auto sbv = GlobalView<SB>(sb, tla::MakeMxScaleLayout<SB, SBLayoutTag, true>(sk, n_));
            auto at = tla::GetTile(av, tla::MakeCoord(0, 0), tla::MakeShape(rows, k));
            auto sat = tla::GetTile(sav, tla::MakeCoord(0, 0), tla::MakeShape(rows, sk));
            auto bt = tla::GetTile(bv, tla::MakeCoord(0, 0), tla::MakeShape(k, cols));
            auto sbt = tla::GetTile(sbv, tla::MakeCoord(0, 0), tla::MakeShape(sk, cols));
            block_.PrefetchTile(at, sat, bt, sbt, rows, cols, k);
        }
    }

    template <class TA, class TB, class TSA, class TSB, class TBias, class TC>
    __aicore__ inline void operator()(TA& a, TB& b, TSA& sa, TSB& sb, TBias&, TC& c, const BlockShape& shape)
    {
#if defined(DEEPEP_MEGAMOE_W8A8_TRAINING)
        // Specialize only the parent strides and loop trip count. The actual
        // M/N tile, each K128 MMAD and its accumulation order are unchanged.
        // Only persistent routed forward contexts opt into these 200B
        // specializations. RunFixed retains the runtime A/SA row pitch.
        const auto fixed = ForwardBurst8::FixedK(burst8_, n_, k_, AscendC::Std::get<0>(shape),
                                                  AscendC::Std::get<1>(shape), AscendC::Std::get<2>(shape));
        if (fixed == 3584U) { RunFixed<3584, 3584>(a,b,sa,sb,c,shape); return; }
        if (fixed == 1792U) { RunFixed<3584, 1792>(a,b,sa,sb,c,shape); return; }
        if (AscendC::Std::get<0>(shape) == 256 && AscendC::Std::get<1>(shape) == 256 &&
            AscendC::Std::get<2>(shape) == k_) {
            if (n_ == 7168 && k_ == 2560) { RunFixed<7168, 2560>(a,b,sa,sb,c,shape); return; }
            if (n_ == 5120 && k_ == 7168) { RunFixed<5120, 7168>(a,b,sa,sb,c,shape); return; }
            if (n_ == 2560 && k_ == 7168) { RunFixed<2560, 7168>(a,b,sa,sb,c,shape); return; }
            if (n_ == 7168 && k_ == 5120) { RunFixed<7168, 5120>(a,b,sa,sb,c,shape); return; }
            if (n_ == 6144 && k_ == 7168) { RunFixed<6144, 7168>(a,b,sa,sb,c,shape); return; }
            if (n_ == 7168 && k_ == 3072) { RunFixed<7168, 3072>(a,b,sa,sb,c,shape); return; }
            if (n_ == 3072 && k_ == 7168) { RunFixed<3072, 7168>(a,b,sa,sb,c,shape); return; }
            if (n_ == 7168 && k_ == 6144) { RunFixed<7168, 6144>(a,b,sa,sb,c,shape); return; }
            if (n_ == 4608 && k_ == 5120) { RunFixed<4608, 5120>(a,b,sa,sb,c,shape); return; }
            if (n_ == 5120 && k_ == 2304) { RunFixed<5120, 2304>(a,b,sa,sb,c,shape); return; }
            if (n_ == 2304 && k_ == 5120) { RunFixed<2304, 5120>(a,b,sa,sb,c,shape); return; }
            if (n_ == 5120 && k_ == 4608) { RunFixed<5120, 4608>(a,b,sa,sb,c,shape); return; }
            if (n_ == 4096 && k_ == 6144) { RunFixed<4096, 6144>(a,b,sa,sb,c,shape); return; }
            if (n_ == 6144 && k_ == 2048) { RunFixed<6144, 2048>(a,b,sa,sb,c,shape); return; }
            if (n_ == 2048 && k_ == 6144) { RunFixed<2048, 6144>(a,b,sa,sb,c,shape); return; }
            if (n_ == 6144 && k_ == 4096) { RunFixed<6144, 4096>(a,b,sa,sb,c,shape); return; }
        }
#endif
        RunFixed<0, 0>(a,b,sa,sb,c,shape);
    }

    template <uint32_t FixedN, uint32_t FixedK, class TA, class TB, class TSA, class TSB, class TC>
    __aicore__ inline void RunFixed(TA& a, TB& b, TSA& sa, TSB& sb, TC& c, const BlockShape& shape)
    {
        const uint32_t parentK = FixedK ? FixedK : k_;
        const uint32_t parentN = FixedN ? FixedN : n_;
        const uint32_t rows = AscendC::Std::get<0>(shape);
        const uint32_t cols = AscendC::Std::get<1>(shape);
        const uint32_t k = FixedK ? FixedK : AscendC::Std::get<2>(shape);
        const uint32_t scaleK = ::CeilDiv(parentK, 64U) * 2U;
        auto av = GlobalView<A>(a, MxRowLayout<A>(rows, parentK, aRowPitch_));
        auto bv = GlobalView<B>(b, tla::MakeLayout<B, BLayout>(parentK, parentN));
        auto sav = GlobalView<SA>(sa, MxScaleRowLayout<SA>(rows, scaleK, aRowPitch_));
        auto sbv = GlobalView<SB>(sb, tla::MakeMxScaleLayout<SB, SBLayoutTag, true>(scaleK, parentN));
        auto at = tla::GetTile(av, tla::MakeCoord(0, 0), tla::MakeShape(rows, k));
        auto bt = tla::GetTile(bv, tla::MakeCoord(0, 0), tla::MakeShape(k, cols));
        auto sat = tla::GetTile(sav, tla::MakeCoord(0, 0), tla::MakeShape(rows, scaleK));
        auto sbt = tla::GetTile(sbv, tla::MakeCoord(0, 0), tla::MakeShape(scaleK, cols));
        if constexpr (std::is_same_v<AscendC::Te::GetMemLocation<TC>, AscendC::Te::Location::UB>) {
            AscendC::LocalTensor<C> ub(AscendC::TPosition::VECCALC, reinterpret_cast<uint64_t>(c.Data().Get()),
                                       rows * 256U);
            auto cv = tla::MakeTensor(ub, tla::MakeLayout<C, Row>(rows, 256U), Catlass::Arch::PositionUB{});
            auto ct = tla::GetTile(cv, tla::MakeCoord(0, 0), tla::MakeShape(rows, cols));
            block_(at, bt, ct, Catlass::GemmCoord{rows, cols, k}, sat, sbt);
        } else {
            auto cv = GlobalView<C>(c, tla::MakeLayout<C, Row>(rows, parentN));
            auto ct = tla::GetTile(cv, tla::MakeCoord(0, 0), tla::MakeShape(rows, cols));
            block_(at, bt, ct, Catlass::GemmCoord{rows, cols, k}, sat, sbt);
        }
    }
};
}  // namespace MegaMoeImpl::GmmKernel
#endif
