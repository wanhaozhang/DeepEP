// W8A8 forward and backward compute in isolation. Feed ready operands to the training MX block.
// Each GMM1 job keeps both projections on the same AIC and writes BF16 to GM.
#define DEEPEP_MEGAMOE_W8A8_TRAINING 1
#include "kernel_operator.h"
#if defined(__NPU_DEVICE__)
#include "catlass/arch/resource.hpp"
#include "catlass/gemm/kernel/mx_matmul_tla.hpp"
#include "catlass/gemm/block/block_swizzle.hpp"
#include "catlass/gemm/tile/tile_copy.hpp"
#include "catlass/gemm/tile/tile_mmad.hpp"
#include "catlass/layout/layout.hpp"
#include "catlass_gmm/block_mmad_mx.hpp"
#include "catlass_gmm/mega_moe_mx_row_pitch.hpp"
#include "catlass_gmm/w8a8_tuning.hpp"
#include "common/mega_moe_weight_swizzle.hpp"
#include "common/mega_moe_w8a8_wgrad_schedule.hpp"

namespace {
using Arch = Catlass::Arch::Ascend950;
using A = float8_e4m3_t;
using S = float8_e8m0_t;
using Row = Catlass::layout::RowMajor;
using Col = Catlass::layout::ColumnMajor;
using SA = decltype(tla::MakeMxScaleLayout<S, Row, false>(uint32_t{}, uint32_t{}));
using SB = decltype(tla::MakeMxScaleLayout<S, Col, true>(uint32_t{}, uint32_t{}));
template <class T, class Layout>
__aicore__ inline auto view(GM_ADDR ptr, Layout layout)
{
    AscendC::GlobalTensor<T> gm;
    gm.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(ptr));
    return tla::MakeTensor(gm, layout, Catlass::Arch::PositionGM{});
}

#include "write_policy.hpp"
template <class BaseCopy>
struct NoCacheWrite : BaseCopy {
    template <class T>
    using CopyL0CToDst = TrainingGmWrite<typename BaseCopy::template CopyL0CToDst<T>>;
};
// schedule: 0=forward, 1=dHp (row-major without wave slicing), 2=dX, 3=dW1, 4=dW2.
// All operands are ready. Every expert is one contiguous, fully aligned rectangle.
template <int TM, int TN, int TK, bool Back, bool Weight, bool Split>
__aicore__ inline void compute(GM_ADDR x, GM_ADDR w, GM_ADDR sx, GM_ADDR sw, GM_ADDR out, uint32_t m, uint32_t n,
                               uint32_t k, uint32_t paired, uint32_t experts, uint32_t pitch, uint32_t schedule)
{
    using C = std::conditional_t<Weight, float, bfloat16_t>;
    using Plain = Catlass::Gemm::Tile::PackedMxTileCopyTla<Arch, A, Row, A, Col, S, SA, S, SB, C, Row, void>;
    using Copy = std::conditional_t<Back, NoCacheWrite<Plain>, Plain>;
    using Policy = MegaMoeTrainW8A8::MxTilePolicy<TM, TN, TK>;
    using L1 = typename Policy::L1Tile;
    using L0 = tla::Shape<tla::Int<TM>, tla::Int<TN>, tla::Int<TK / 2>>;
    using Mmad =
        Catlass::Gemm::Block::MegaMoeBlockMmadMx<Policy, L1, L0, A, A, C, void, Copy,
                                                 Catlass::Gemm::Tile::TileMmadTla<Arch, A, typename Copy::LayoutTagL1A>,
                                                 true, Policy::kScaleStages, true, false>;
    Catlass::Gemm::Block::MegaMoeResource resource;
    Mmad mm(resource);
    const uint32_t width = n * (1 + paired);
    const uint32_t sk = k / 32;
    auto a = view<A>(x, MegaMoeImpl::GmmKernel::MxRowLayout<A>(experts * m, k, pitch));
    auto as = view<S>(sx, MegaMoeImpl::GmmKernel::MxScaleRowLayout<S>(experts * m, sk, pitch));
    auto b = view<A>(w, tla::MakeLayout<A, Col>(k, experts * width));
    auto bs = view<S>(sw, tla::MakeMxScaleLayout<S, Col, true>(sk, experts * width));
    auto c = view<C>(out, tla::MakeLayout<C, Row>(experts * m, width));
    const uint32_t cores = AscendC::GetBlockNum();
    uint32_t job = AscendC::GetBlockIdx();
    Catlass::Gemm::Block::GemmIdentityBlockSwizzle<3, Back ? 1 : 0> scheduler(
        Catlass::GemmCoord{m, n, k}, Catlass::MatrixCoord{uint32_t(TM), uint32_t(TN)});
    const uint32_t original = scheduler.GetCoreLoops();
    if constexpr (Weight) {
        if (schedule == 3U) job = (job + MegaMoeTrainW8A8::Dw1RotationPhase(original, experts, cores)) % cores;
    }
    for (uint32_t expert = 0; expert < experts; ++expert) {
        uint32_t tail = 0;
        if constexpr (Split) {
            if (expert + 1 == experts)
                tail = MegaMoeTrainW8A8::Dw2SplitTail(original, cores, experts, k, expert,
                                                      [&](uint32_t i) __aicore__ { return k; });
        }
        const uint32_t prefix = original - tail;
        const uint32_t end = original + tail;
        bool first = true;
        for (; job < end; job += cores) {
            const bool half = Split && job >= prefix;
            const uint32_t logical = half ? prefix + (job - prefix) / 2 : job;
            auto coord = scheduler.GetBlockCoord(logical);
            if constexpr (Weight) {
                const auto tile = MegaMoeTrainW8A8::SwizzleWeightTile(logical, m / TM, n / TN);
                coord = Catlass::GemmCoord{tile.m, tile.n, 0U};
            } else if constexpr (Back) {
                if (schedule == 1U) coord = Catlass::GemmCoord{logical / (n / TN), logical % (n / TN), 0U};
            }
            const uint32_t row = expert * m + coord.m() * TM;
            const uint32_t rows = TM, cols = half ? TN / 2 : TN;
            const uint32_t halfOffset = half ? ((job - prefix) & 1U) * (TN / 2) : 0U;
            auto av = tla::GetTile(a, tla::MakeCoord(row, 0U), tla::MakeShape(rows, k));
            auto sav = tla::GetTile(as, tla::MakeCoord(row, 0U), tla::MakeShape(rows, sk));
            for (uint32_t side = 0; side <= paired; ++side) {
                const uint32_t col = coord.n() * TN + halfOffset + side * n;
                const uint32_t src = expert * width + col;
                auto bv = tla::GetTile(b, tla::MakeCoord(0U, src), tla::MakeShape(k, cols));
                auto sbv = tla::GetTile(bs, tla::MakeCoord(0U, src), tla::MakeShape(sk, cols));
                auto cv = tla::GetTile(c, tla::MakeCoord(row, col), tla::MakeShape(rows, cols));
                if (!first && cols == TN) mm.PrefetchTile(av, sav, bv, sbv, rows, cols, k);
                // Match production FP32 dW for its native tile, including split N128 jobs.
                constexpr bool dualN = Weight && TM == 256 && TN == 256 && TK == 256;
                mm.template operator()<dualN>(av, bv, cv, Catlass::GemmCoord{rows, cols, k}, sav, sbv);
                first = false;
            }
        }
        job -= end;
    }
    AscendC::SetFlag<AscendC::HardEvent::FIX_S>(0);
    AscendC::WaitFlag<AscendC::HardEvent::FIX_S>(0);
}
}  // namespace
#endif

template <int TM, int TN, int TK, bool Back, bool Weight, bool Split>
__global__ __cube__ void six(GM_ADDR x, GM_ADDR w, GM_ADDR sx, GM_ADDR sw, GM_ADDR out, uint32_t m, uint32_t n,
                             uint32_t k, uint32_t paired, uint32_t experts, uint32_t pitch, uint32_t schedule)
{
#if defined(__NPU_DEVICE__)
    AscendC::InitSocState();
    compute<TM, TN, TK, Back, Weight, Split>(x, w, sx, sw, out, m, n, k, paired, experts, pitch, schedule);
#endif
}

extern "C" int launch_six(void* stream, uint8_t* x, uint8_t* w, uint8_t* sx, uint8_t* sw, uint8_t* out, uint32_t m,
                          uint32_t n, uint32_t k, uint32_t paired, uint32_t experts, uint32_t pitch, uint32_t batch,
                          uint32_t mode, uint32_t schedule)
{
    if (!stream || !x || !w || !sx || !sw || !out || !m || !n || !k || !batch || !experts || m % 256 || n % 256 ||
        k % 128 || paired > 1 || schedule > 4 || mode > 5 || (mode == 1 && schedule != 4) ||
        (pitch && (pitch % 128 || pitch < k + k / 32)) || uint64_t(m) * experts * (pitch ? pitch : k) > 0xffffffffULL ||
        uint64_t(experts) * n * (1 + paired) * k > 0xffffffffULL)
        return -1;
#define GO(M, N, K, B, W, S) \
    six<M, N, K, B, W, S><<<32, nullptr, stream>>>(x, w, sx, sw, out, m, n, k, paired, experts, pitch, schedule)
#define GRID(B, W)                          \
    do {                                    \
        if (mode == 0)                      \
            GO(256, 256, 256, B, W, false); \
        else if (mode == 2)                 \
            GO(128, 256, 256, B, W, false); \
        else if (mode == 3)                 \
            GO(256, 128, 256, B, W, false); \
        else if (mode == 4)                 \
            GO(128, 128, 256, B, W, false); \
        else if (mode == 5)                 \
            GO(128, 128, 512, B, W, false); \
        else                                \
            return -2;                      \
    } while (0)
    for (uint32_t i = 0; i < batch; ++i) {
        if (mode == 1)
            GO(256, 256, 256, true, true, true);
        else if (schedule >= 3)
            GRID(true, true);
        else if (schedule)
            GRID(true, false);
        else
            GRID(false, false);
    }
#undef GRID
#undef GO
    return 0;
}

#ifdef BENCH_WAVE
#include "wave.hpp"
#endif
