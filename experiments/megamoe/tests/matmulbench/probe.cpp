// W8A8 forward compute in isolation. Feed ready operands to the training MX block.
// Each GMM1 job keeps both projections on the same AIC and writes BF16 to GM.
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

namespace {
using Arch = Catlass::Arch::Ascend950;
using A = float8_e4m3_t;
using S = float8_e8m0_t;
using C = bfloat16_t;
using Row = Catlass::layout::RowMajor;
using Col = Catlass::layout::ColumnMajor;
using SA = decltype(tla::MakeMxScaleLayout<S, Row, false>(uint32_t{}, uint32_t{}));
using SB = decltype(tla::MakeMxScaleLayout<S, Col, true>(uint32_t{}, uint32_t{}));
using Copy = Catlass::Gemm::Tile::PackedMxTileCopyTla<Arch, A, Row, A, Col, S, SA, S, SB, C, Row, void>;

template <class T, class Layout>
__aicore__ inline auto view(GM_ADDR ptr, Layout layout)
{
    AscendC::GlobalTensor<T> gm;
    gm.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(ptr));
    return tla::MakeTensor(gm, layout, Catlass::Arch::PositionGM{});
}

template <int TM, int TN, int TK>
__aicore__ inline void compute(GM_ADDR x, GM_ADDR w, GM_ADDR sx, GM_ADDR sw, GM_ADDR out,
                               uint32_t m, uint32_t n, uint32_t k, uint32_t paired,
                               uint32_t experts, uint32_t edge, uint32_t pitch, uint32_t waveRows, uint32_t reset)
{
    using L1 = tla::Shape<tla::Int<TM>, tla::Int<TN>, tla::Int<TK>>;
    using L0 = tla::Shape<tla::Int<TM>, tla::Int<TN>, tla::Int<TK / 2>>;
    // Keep scale coverage at K=4096 when doubling the K panel for 128x128.
    using Policy = std::conditional_t<TK == 256, MegaMoeTrainW8A8::TunedMxPolicy,
                                      Catlass::Gemm::MmadMx<Arch, true, 8, 1, false, 3, 3, 2, 2>>;
    using Mmad = Catlass::Gemm::Block::MegaMoeBlockMmadMx<
        Policy, L1, L0, A, A, C, void, Copy,
        Catlass::Gemm::Tile::TileMmadTla<Arch, A, typename Copy::LayoutTagL1A>, true, 2, true, false>;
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
    bool first = true;
    uint32_t base = 0;
    // Carry the cyclic cursor across experts, never wait for a whole wave.
    // For eight experts, splitting the two edges gives 8,8,16*6,8,8 M-groups.
    while (base < experts * m) {
        const uint32_t expert = base / m;
        const bool half = edge && (expert == 0 || expert == experts - 1);
        const uint32_t height = waveRows ? waveRows : (half ? m / 2 : m);
        Catlass::Gemm::Block::GemmIdentityBlockSwizzle<3, 0> scheduler(
            Catlass::GemmCoord{height, n, k}, Catlass::MatrixCoord{uint32_t(TM), uint32_t(TN)});
        const uint32_t end = scheduler.GetCoreLoops();
        // No ready flags: the next full tile is already available. Give N128
        // the same prefetch opportunity as the N256 training specialization.
        for (; job < end; job += cores) {
            const auto coord = scheduler.GetBlockCoord(job);
            const auto shape = scheduler.GetActualBlockShape(coord);
            const uint32_t row = base + coord.m() * TM;
            const uint32_t rows = shape.m(), cols = shape.n();
            auto av = tla::GetTile(a, tla::MakeCoord(row, 0U), tla::MakeShape(rows, k));
            auto sav = tla::GetTile(as, tla::MakeCoord(row, 0U), tla::MakeShape(rows, sk));
            for (uint32_t side = 0; side <= paired; ++side) {
                const uint32_t col = coord.n() * TN + side * n;
                const uint32_t src = expert * width + col;
                auto bv = tla::GetTile(b, tla::MakeCoord(0U, src), tla::MakeShape(k, cols));
                auto sbv = tla::GetTile(bs, tla::MakeCoord(0U, src), tla::MakeShape(sk, cols));
                auto cv = tla::GetTile(c, tla::MakeCoord(row, col), tla::MakeShape(rows, cols));
                if (!first && cols == TN)
                    mm.PrefetchTile(av, sav, bv, sbv, rows, cols, k);
                mm(av, bv, cv, shape, sav, sbv);
                first = false;
            }
        }
        // Diagnostic reset deliberately puts remainder jobs on the same cores.
        job = reset ? AscendC::GetBlockIdx() : job - end;
        base += height;
    }
    AscendC::SetFlag<AscendC::HardEvent::FIX_S>(0);
    AscendC::WaitFlag<AscendC::HardEvent::FIX_S>(0);
}
}  // namespace
#endif

template <int TM, int TN, int TK>
__global__ __cube__ void mx_bench(GM_ADDR x, GM_ADDR w, GM_ADDR sx, GM_ADDR sw, GM_ADDR out,
                                  uint32_t m, uint32_t n, uint32_t k, uint32_t paired,
                                  uint32_t experts, uint32_t edge, uint32_t pitch, uint32_t waveRows, uint32_t reset)
{
#if defined(__NPU_DEVICE__)
    AscendC::InitSocState();
    compute<TM, TN, TK>(x, w, sx, sw, out, m, n, k, paired, experts, edge, pitch, waveRows, reset);
#endif
}

extern "C" int matmulbench_abi()
{
    return 3;
}

extern "C" int launch_matmulbench(void* stream, uint8_t* x, uint8_t* w, uint8_t* sx, uint8_t* sw,
                                  uint8_t* out, uint32_t m, uint32_t n, uint32_t k, uint32_t paired,
                                  uint32_t tm, uint32_t tn, uint32_t batch, uint32_t experts,
                                  uint32_t edge, uint32_t pitch, uint32_t deepK, uint32_t waveRows, uint32_t reset)
{
    if (!stream || !x || !w || !sx || !sw || !out || !m || !n || !k || k % 64 || n % 128 ||
        paired > 1 || !batch || !experts || edge > 1 || (edge && (experts < 2 || m % 512)) ||
        (pitch && (!paired || pitch < k + k / 32 || pitch % 128 || pitch > 65535)) ||
        (waveRows && (edge || waveRows % 256 || m % waveRows)) || reset > 1 ||
        uint64_t(m) * experts > 0xffffffffULL || uint64_t(experts) * n * (1 + paired) > 0xffffffffULL ||
        deepK > 1 || (deepK && (tm != 128 || tn != 128))) return -1;
#define LAUNCH(M, N, K) mx_bench<M, N, K><<<32, nullptr, stream>>>( \
    x, w, sx, sw, out, m, n, k, paired, experts, edge, pitch, waveRows, reset)
    for (uint32_t i = 0; i < batch; ++i) {
        if (tm == 256 && tn == 256) LAUNCH(256, 256, 256);
        else if (tm == 128 && tn == 128 && deepK) LAUNCH(128, 128, 512);
        else if (tm == 128 && tn == 128) LAUNCH(128, 128, 256);
        else if (tm == 128 && tn == 256) LAUNCH(128, 256, 256);
        else if (tm == 256 && tn == 128) LAUNCH(256, 128, 256);
        else return -2;
    }
#undef LAUNCH
    return 0;
}
