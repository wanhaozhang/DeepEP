// Training schedule replay for balanced local experts. Inputs are already in GM.
// This uses independent, already prepared Down inputs, so no SwiGLU, DMA handoff or inter-core waits.
#include "shape.hpp"
#if defined(__NPU_DEVICE__)
#include "slices.hpp"
#include "stage/mega_moe_staged_wave_backward.hpp"
namespace {
namespace R = ReplayShape;
using P = MegaMoeTrainW8A8::TunedMxPolicy;
using CoreTile = tla::Shape<tla::Int<256>, tla::Int<256>, tla::Int<128>>;
using Y = bfloat16_t;
using Basic = Catlass::Gemm::Tile::PackedMxTileCopyTla<Arch, A, Row, A, Col, S, SA, S, SB, Y, Row, void>;
template <class Copier>
using Cube =
    Catlass::Gemm::Block::MegaMoeBlockMmadMx<P, typename P::L1Tile, CoreTile, A, A, Y, void, Copier,
                                             Catlass::Gemm::Tile::TileMmadTla<Arch, A, typename Copier::LayoutTagL1A>,
                                             true, P::kScaleStages, true, false>;

template <bool paired>
__aicore__ inline void slice(Cube<Basic>& mm, GM_ADDR x, GM_ADDR w, GM_ADDR sx, GM_ADDR sw, GM_ADDR out, uint32_t part,
                             uint32_t& job, bool phased)
{
    constexpr uint32_t n = paired ? R::ffn : R::hidden;
    constexpr uint32_t width = paired ? 2U * R::ffn : R::hidden;
    constexpr uint32_t k = paired ? R::hidden : R::ffn;
    constexpr uint32_t pitch = paired ? R::xPitch : 0U;
    const R::Wave wave(part, phased);
    for (uint32_t start = wave.begin; start < wave.end;) {
        const R::Slice sliceRange(start, wave.end);
        const uint32_t expert = sliceRange.expert, firstRow = start, height = sliceRange.count;
        start += height;
        auto a = view<A>(x, MegaMoeImpl::GmmKernel::MxRowLayout<A>(R::total, k, pitch));
        auto as = view<S>(sx, MegaMoeImpl::GmmKernel::MxScaleRowLayout<S>(R::total, k / 32, pitch));
        auto b = view<A>(w, tla::MakeLayout<A, Col>(k, R::experts * width));
        auto bs = view<S>(sw, tla::MakeMxScaleLayout<S, Col, true>(k / 32, R::experts * width));
        auto c = view<Y>(out, tla::MakeLayout<Y, Row>(R::total, width));
        Catlass::Gemm::Block::GemmIdentityBlockSwizzle<3, 0> scheduler(Catlass::GemmCoord{height, n, k},
                                                                       Catlass::MatrixCoord{256U, 256U});
        const uint32_t end = scheduler.GetCoreLoops();
        bool first = true;
        for (; job < end; job += 32U) {
            const auto coord = scheduler.GetBlockCoord(job);
            const uint32_t row = firstRow + coord.m() * 256U;
            auto av = tla::GetTile(a, tla::MakeCoord(row, 0U), tla::MakeShape(256U, k));
            auto sav = tla::GetTile(as, tla::MakeCoord(row, 0U), tla::MakeShape(256U, k / 32));
            for (uint32_t side = 0; side < (paired ? 2U : 1U); ++side) {
                const uint32_t col = coord.n() * 256U + side * n, src = expert * width + col;
                auto bv = tla::GetTile(b, tla::MakeCoord(0U, src), tla::MakeShape(k, 256U));
                auto sbv = tla::GetTile(bs, tla::MakeCoord(0U, src), tla::MakeShape(k / 32, 256U));
                auto cv = tla::GetTile(c, tla::MakeCoord(row, col), tla::MakeShape(256U, 256U));
                if (!first) mm.PrefetchTile(av, sav, bv, sbv, 256U, 256U, k);
                mm(av, bv, cv, Catlass::GemmCoord{256U, 256U, k}, sav, sbv);
                first = false;
            }
        }
        job -= end;
    }
}

__aicore__ inline void routedDhp(GM_ADDR x, GM_ADDR w, GM_ADDR sx, GM_ADDR sw, GM_ADDR out, uint32_t mode,
                                 uint32_t pivot)
{
    Catlass::Gemm::Block::MegaMoeResource resource;
    Cube<NoCacheWrite<Basic>> mm(resource);
    constexpr uint32_t m = R::rows, n = R::ffn, k = R::hidden, pitch = R::dyPitch;
    auto b = view<A>(w, tla::MakeLayout<A, Col>(k, R::experts * n));
    auto bs = view<S>(sw, tla::MakeMxScaleLayout<S, Col, true>(k / 32, R::experts * n));
    auto c = view<Y>(out, tla::MakeLayout<Y, Row>(R::experts * m, n));
    const uint32_t lane = AscendC::GetBlockIdx();
    for (uint32_t expert = 0; expert < R::experts; ++expert) {
        const uint32_t offset = expert * m * (2U * k);
        auto a = view<A>(x + offset, MegaMoeImpl::GmmKernel::MxRowLayout<A>(m, k, pitch));
        auto as = view<S>(sx + offset, MegaMoeImpl::GmmKernel::MxScaleRowLayout<S>(m, k / 32, pitch));
        bool first = true;
        auto emit = [&](uint32_t row, uint32_t column) __aicore__ {
            const uint32_t col = column * 256U, src = expert * n + col;
            auto av = tla::GetTile(a, tla::MakeCoord(row, 0U), tla::MakeShape(256U, k));
            auto sav = tla::GetTile(as, tla::MakeCoord(row, 0U), tla::MakeShape(256U, k / 32));
            auto bv = tla::GetTile(b, tla::MakeCoord(0U, src), tla::MakeShape(k, 256U));
            auto sbv = tla::GetTile(bs, tla::MakeCoord(0U, src), tla::MakeShape(k / 32, 256U));
            auto cv = tla::GetTile(c, tla::MakeCoord(expert * m + row, col), tla::MakeShape(256U, 256U));
            if (!first) mm.PrefetchTile(av, sav, bv, sbv, 256U, 256U, k);
            mm(av, bv, cv, Catlass::GemmCoord{256U, 256U, k}, sav, sbv);
            first = false;
        };
        const uint32_t preceding = expert * R::groups, start = preceding * R::cols % 32U;
        const MegaMoeImpl::StagedBackwardWavePlan<256> plan(m, n, 32U, pivot * 256U, preceding,
                                                            mode >= 2U ? R::chunk : 1U);
        if (mode == 1U || mode == 2U) {
            plan.ForEachDhpRowWithNext(lane, R::cols, start,
                                       [&](uint32_t row, uint32_t rows, uint32_t col, uint32_t owners, bool hasNext,
                                           uint32_t nextRow, uint32_t nextCol) __aicore__ { emit(row, col); });
        } else {
            for (uint32_t i = MegaMoeImpl::GetGmmFirstOwnedTile(lane, 32U, start); i < R::groups * R::cols; i += 32U) {
                uint32_t j = i / R::cols;
                if (mode == 3U) j = (pivot + plan.TileOffset(j)) % R::groups;
                emit(j * 256U, i % R::cols);
            }
        }
    }
}
}  // namespace
#endif

template <int What>
__global__ __cube__ void run_forward(GM_ADDR x1, GM_ADDR w1, GM_ADDR a1, GM_ADDR s1, GM_ADDR c1, GM_ADDR x2, GM_ADDR w2,
                                     GM_ADDR a2, GM_ADDR s2, GM_ADDR c2, uint32_t variant)
{
#if defined(__NPU_DEVICE__)
    AscendC::InitSocState();
    Catlass::Gemm::Block::MegaMoeResource res;
    Cube<Basic> mm(res);
    uint32_t first = AscendC::GetBlockIdx(), second = first;
    const bool phased = variant & 1U;
    const uint32_t waves = phased ? ReplayShape::waves : ReplayShape::experts;
    if constexpr (What == 1) {
        for (uint32_t i = 0; i < waves; ++i) slice<true>(mm, x1, w1, a1, s1, c1, i, first, phased);
    } else if constexpr (What == 2) {
        for (uint32_t i = 0; i < waves; ++i) slice<false>(mm, x2, w2, a2, s2, c2, i, second, phased);
    } else {
        // 0/1 first all GMM1 then all GMM2, 2/3 one-stage lag, two independent cursors.
        if (variant < 2U) {
            for (uint32_t i = 0; i < waves; ++i) slice<true>(mm, x1, w1, a1, s1, c1, i, first, phased);
            for (uint32_t i = 0; i < waves; ++i) slice<false>(mm, x2, w2, a2, s2, c2, i, second, phased);
        } else {
            for (uint32_t i = 0; i < waves; ++i) {
                slice<true>(mm, x1, w1, a1, s1, c1, i, first, phased);
                if (i) slice<false>(mm, x2, w2, a2, s2, c2, i - 1U, second, phased);
            }
            slice<false>(mm, x2, w2, a2, s2, c2, waves - 1U, second, phased);
        }
    }
    AscendC::SetFlag<AscendC::HardEvent::FIX_S>(0);
    AscendC::WaitFlag<AscendC::HardEvent::FIX_S>(0);
#endif
}

__global__ __cube__ void run_dhp(GM_ADDR x, GM_ADDR w, GM_ADDR a, GM_ADDR s, GM_ADDR c, uint32_t variant,
                                 uint32_t pivot)
{
#if defined(__NPU_DEVICE__)
    AscendC::InitSocState();
    routedDhp(x, w, a, s, c, variant, pivot);
    AscendC::SetFlag<AscendC::HardEvent::FIX_S>(0);
    AscendC::WaitFlag<AscendC::HardEvent::FIX_S>(0);
#endif
}

extern "C" int launch_wave(void* stream, uint8_t* x1, uint8_t* w1, uint8_t* a1, uint8_t* s1, uint8_t* c1, uint8_t* x2,
                           uint8_t* w2, uint8_t* a2, uint8_t* s2, uint8_t* c2, uint32_t what, uint32_t variant,
                           uint32_t pivot, uint32_t batch)
{
    if (!stream || !x1 || !w1 || !a1 || !s1 || !c1 || !batch || what < 1 || what > 4 || pivot >= ReplayShape::groups ||
        variant > 3)
        return -1;
    if ((what == 2 || what == 3) && (!x2 || !w2 || !a2 || !s2 || !c2)) return -2;
#define FWD(N) run_forward<N><<<32, nullptr, stream>>>(x1, w1, a1, s1, c1, x2, w2, a2, s2, c2, variant)
    for (uint32_t i = 0; i < batch; ++i) {
        if (what == 1)
            FWD(1);
        else if (what == 2)
            FWD(2);
        else if (what == 3)
            FWD(3);
        else
            run_dhp<<<32, nullptr, stream>>>(x1, w1, a1, s1, c1, variant, pivot);
    }
#undef FWD
    return 0;
}
