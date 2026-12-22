// Balanced AIC/AIV replay. Dense expert path, without replica weight transfers.
// Input X, route descriptors and flags are prebuilt. No network, dispatch, combine or unpermute.
// 0 shared GMMs, 1 shared+routed GMMs, 2 shared+routed with activation,
// 3 shared with activation, 4 shared GMM1, 5 shared GMM2. Reuse the activation buffers from mode 2.
#define MegaMoeImpl MegaMoeW8A8TrainingImpl
#define MegaMoeTrainW8A8 MegaMoeW8A8Training
#define DEEPEP_MEGAMOE_W8A8_TRAINING 1
#define DEEPEP_MEGAMOE_W8A8_TRAINING_FORWARD 1
#define DEEPEP_MEGAMOE_W8A8_CANONICAL_WEIGHTS 1
#if __has_include("version/asc_devkit_version.h")
#include "version/asc_devkit_version.h"
#endif
#include "basic_api/kernel_basic_intf.h"
#include "mega_moe_quantized_tiling.hpp"
#include "common/mega_moe_constants.hpp"
using namespace AscendC;
#if defined(__NPU_DEVICE__)
#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "mc2_common/mc2_kernel_utils.hpp"
#include "kernel_operator_list_tensor_intf.h"
#include "common/mega_moe_types.hpp"
#include "common/mega_moe_workspace.hpp"
#include "common/mega_moe_utils.hpp"
#include "epilogue/block_epilogue_activation_mx_quant.hpp"
#include "stage/mega_moe_shared_bf16.hpp"
#include "stage/mega_moe_gmm1_activation.hpp"
#include "fwd_down.hpp"
#include "fwd_layout.hpp"
#include "slices.hpp"

namespace FwdReplay {
using namespace MegaMoeImpl;
namespace A = FwdArena;
using Q = fp8_e4m3fn_t;
using S = fp8_e8m0_t;
using SharedResource = Catlass::Arch::Resource<Catlass::Arch::Ascend950>;
using Epilogue = BlockEpilogueActivationMxQuant<Q, bfloat16_t, 128, 256, true, false>;
using Persistent =
    GmmKernel::BlockMmadContext<GmmKernel::CatlassMxMatmul<GmmKernel::MxMatmulKey<Q, Q, bfloat16_t, S, S, false>>>;
namespace R = ReplayShape;
using R::ffn;
using R::hidden;
using R::rows;

__aicore__ inline SharedBF16Args SharedArgs(GM_ADDR mem)
{
    SharedBF16Args s{};
    const auto base = reinterpret_cast<uint64_t>(mem);
    s.m = R::tokens;
    s.h = hidden;
    s.f = ffn;
    s.limit = R::limit;
    s.mxX = {base + A::sh_x, base + A::sh_x_scale};
    s.mxW1 = {base + A::sh_w1, base + A::sh_w1_scale};
    s.mxW2 = {base + A::sh_w2, base + A::sh_w2_scale};
    s.mxActivation = {base + A::sh_act, base + A::sh_act_scale};
    s.gateUp = base + A::sh_gate_up;
    s.output = base + A::sh_down;
    return s;
}

__aicore__ inline __gm__ int32_t* Flag(GM_ADDR mem, uint64_t offset, uint32_t slot = 0U)
{
    return reinterpret_cast<__gm__ int32_t*>(mem + offset) + slot * MegaMoeImpl::INT_CACHELINE;
}

__aicore__ inline void SharedDown(const SharedBF16Args& s, SharedResource& res, GM_ADDR mem)
{
    // Same N-major row sweep and FIX retirement as the production shared Down.
    MegaMoeTrainW8A8::KernelGemm gemm(res);
    const auto down = MegaMoeTrainW8A8::MakeParams(
        reinterpret_cast<GM_ADDR>(s.mxActivation.data), reinterpret_cast<GM_ADDR>(s.mxW2.data),
        reinterpret_cast<GM_ADDR>(s.mxActivation.scale), reinterpret_cast<GM_ADDR>(s.mxW2.scale),
        reinterpret_cast<GM_ADDR>(s.output), s.m, s.h, s.f);
    const uint32_t nTiles = CeilDiv(s.h, 256U);
    const uint32_t total = CeilDiv(s.m, 256U) * nTiles;
    bool pending = false;
    uint32_t prev = 0, slot = 0;
    auto retire = [&]() __aicore__ {
        if (!pending) return;
        AscendC::WaitFlag<AscendC::HardEvent::FIX_S>(slot ? EVENT_ID7 : EVENT_ID6);
        AscendC::AtomicAdd(Flag(mem, A::sh_down_done, prev), 1);
        pending = false;
    };
    for (uint32_t j = GetBlockIdx(); j < total; j += GetBlockNum()) {
        const uint32_t group = j / nTiles, next = j + GetBlockNum();
        gemm.Run(down, j, group, j % nTiles, 0xffffffffU, false, false, true);
        if (next < total) gemm.PrefetchNext(down, next, next / nTiles, next % nTiles, false, true, true);
        retire();
        slot ^= 1U;
        AscendC::SetFlag<AscendC::HardEvent::FIX_S>(slot ? EVENT_ID7 : EVENT_ID6);
        prev = group;
        pending = true;
    }
    retire();
}

__aicore__ inline void Routed(GM_ADDR mem, bool enabled, MegaMoeSharedBF16::ActivationCursor* cursor, void* mm)
{
    BlockJobContext job{static_cast<uint32_t>(GetBlockIdx() / GetTaskRation()), static_cast<uint32_t>(GetBlockNum())};
    Params p{};
    p.workspaceInfo.dispatchRowPitch = R::xPitch;
    Epilogue ep;
    ep.Init({.yGmAddr = mem + A::ract, .yScaleGmAddr = mem + A::ract_scale, .clampLimit = R::limit});
    uint32_t first = 0U, second = 0U;
    int32_t sync = 0;
    uint16_t ping = 0;
    GMMAddrInfo g1{}, g2{};
    g1.sharedActivation = cursor;
    g1.gmm1OutRowStride = 2 * ffn;
    g1.metaInfoGlobal = mem + A::routes;
    g1.savedPlaneRows = R::total;
    g1.savedGateUp = mem + A::rsaved;
    g1.saveGateUpBf16 = true;
    g1.savedClampLimit = -1.f;
    auto down = [&](uint32_t w) __aicore__ {
        const R::Wave wave(w);
        for (uint32_t begin = wave.begin; begin < wave.end;) {
            const R::Slice part(begin, wave.end);
            begin += part.count;
            const uint32_t r = part.first;
            const uint32_t weight = part.expert * hidden * ffn;
            g2.eagerPublish = w + 1U == R::waves;
            g2.aGlobal = mem + A::ract + r * ffn;
            g2.aScaleGlobal = mem + A::ract_scale + r * (ffn / 32);
            g2.bGlobal = mem + A::rw2 + weight;
            g2.bScaleGlobal = mem + A::rw2_scale + weight / 32;
            g2.gmm2OutGlobal = mem + A::rdown + r * hidden * 2U;
            g2.activationToGmm2Flag = Flag(mem, enabled ? A::act_ready : A::act_prefilled, r / 256);
            g2.combineRowsReady = Flag(mem, A::combine_ready, r / 256 + part.expert);
            ProblemShape shape{part.count, 2 * ffn, hidden, 0};
            RunGmm2Generic<COMBINE_NO_QUANT, Q, Q, bfloat16_t, S, S, false, false, 256, true, false, false, true, true,
                           false>(shape, g2, second, job, mm, part.count == rows, r % rows, &p, nullptr);
        }
    };
    // Replay dense dispatch boundaries. Independent AIC cursors.
    for (uint32_t w = 0U; w < R::waves; ++w) {
        const R::Wave wave(w);
        for (uint32_t begin = wave.begin; begin < wave.end;) {
            const R::Slice part(begin, wave.end);
            begin += part.count;
            const uint32_t r = part.first;
            const uint32_t weight = part.expert * hidden * 2 * ffn;
            g1.eagerPublish = w == 0U || R::tokens <= 1024U || r + part.count == R::total;
            g1.aGlobal = mem + A::rx + r * R::xPitch;
            g1.aScaleGlobal = g1.aGlobal + hidden;
            g1.bGlobal = mem + A::rw1 + weight;
            g1.bScaleGlobal = mem + A::rw1_scale + weight / 32;
            g1.gmm1OutGlobal = mem + A::rgate_up + r * 2 * ffn * 2U;
            g1.gmm1TileStatus = Flag(mem, A::tile_status, (r / 256) * R::cols);
            g1.dispatchToGmm1Flag = Flag(mem, A::dispatch, r / 256);
            g1.activationToGmm2Flag = Flag(mem, A::act_ready, r / 256);
            if constexpr (g_coreType == AIV) {
                ep.UpdateGlobalAddr({int64_t(r) * ffn, int64_t(r) * (ffn / 32), int64_t(r / 256), 0L, 0L, 0L});
            }
            ProblemShape shape{part.count, 2 * ffn, hidden, 0};
            RunGmm1Generic<Q, Q, Q, bfloat16_t, S, S, false, 256, 128, true, false, false, true, false>(
                ep, p, shape, g1, first, sync, job, r, part.expert, ping, mm, part.count == rows);
        }
        if constexpr (g_coreType == AIC) {
            if (w) down(w - 1);
        }
    }
    if constexpr (g_coreType == AIC) down(R::waves - 1U);
}

__aicore__ inline void Run(GM_ADDR mem, uint32_t mode)
{
    const bool activation = mode == 2U || mode == 3U;
    const bool routed = mode == 1U || mode == 2U;
    const auto s = SharedArgs(mem);
    if constexpr (g_coreType == AIC) {
        SharedResource resource;
        if (mode != 5U) {
            MegaMoeSharedBF16::Projections(s, resource);
            SyncFuncStatic<HardEvent::FIX_S, SYNC_EVENT_ID0>();
            WriteGmByPassDCache(Flag(mem, A::sh_gate_done, GetBlockIdx()), 1);
        }
        if (routed) {
            Persistent mm;
            Routed(mem, activation, nullptr, &mm);
        }
        if (activation) WaitUntilGmFlagAtLeast(Flag(mem, A::sh_act_done), static_cast<int32_t>(GetBlockNum()));
        if (mode != 4U) SharedDown(s, resource, mem);
        MegaMoeSharedBF16::Fence();
    } else {
        TPipe pipe;
        if (activation && GetSubBlockIdx() == 0U) {
            WaitForAllCoreFlags(mem + A::sh_gate_done, GetBlockNum());
            const uint32_t lane = GetBlockIdx() / 2U;
            MegaMoeSharedBF16::ActivationCursor cursor{&s, nullptr, lane};
            if (routed) Routed(mem, true, &cursor, nullptr);
            while (cursor.RunTile()) {
            }
            SyncFuncStatic<HardEvent::MTE3_S, SYNC_EVENT_ID0>();
            AscendC::AtomicAdd(Flag(mem, A::sh_act_done), int32_t(1));
        }
        MegaMoeSharedBF16::Fence();
    }
}
}  // namespace FwdReplay
#endif

__schedmode__(1) __global__ __mix__(1, 2) void forward_replay(GM_ADDR mem, uint64_t ffts, uint32_t mode)
{
#if defined(__NPU_DEVICE__)
    InitSocState();
    // Same as SHMEM util_set_ffts_config on Ascend 950 (DAV C310).
#if !defined(__DAV_C310_VEC__) && !defined(__DAV_C310_CUBE__)
    AscendC::SetSyncBaseAddr(ffts);
#else
    (void)ffts;
#endif
    AscendC::SetCtrlSpr<60, 60>(0);
    FwdReplay::Run(mem, mode);
#endif
}

extern "C" __attribute__((visibility("default"))) int launch_fwd(void* stream, uint8_t* arena, uint64_t ffts,
                                                                 uint32_t mode, uint32_t batch)
{
    if (!stream || !arena || !ffts || mode > 5U || batch != 1U) return -1;
    forward_replay<<<32, 240U * 1024U, stream>>>(arena, ffts, mode);
    return 0;
}
