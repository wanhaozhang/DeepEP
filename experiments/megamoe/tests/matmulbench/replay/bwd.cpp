// Communication-free balanced replay. See isolate.py for source extraction.
#define MegaMoeImpl MegaMoeW8A8TrainingImpl
#define MegaMoeTrainW8A8 MegaMoeW8A8Training
#define DEEPEP_MEGAMOE_W8A8_TRAINING 1
#define DEEPEP_MEGAMOE_TRAIN_ONLY 1
#if __has_include("version/asc_devkit_version.h")
#include "version/asc_devkit_version.h"
#endif
#include "basic_api/kernel_basic_intf.h"
#include "kernel_operator.h"
#include "shape.hpp"
#include "common/mega_moe_w8a8_backward_params.hpp"
#if defined(__NPU_DEVICE__)
#include "bwd_train.hpp"
#endif
__schedmode__(1) __global__ __mix__(1, 2) void act_bwd(GM_ADDR arena, uint64_t ffts, uint32_t mode)
{
#if defined(__NPU_DEVICE__)
    AscendC::InitSocState();
    // Same as SHMEM util_set_ffts_config on Ascend 950 (DAV C310).
#if !defined(__DAV_C310_VEC__) && !defined(__DAV_C310_CUBE__)
    AscendC::SetSyncBaseAddr(ffts);
#else
    (void)ffts;
#endif
    uint64_t base = reinterpret_cast<uint64_t>(arena);
    MegaMoeTrainW8A8::TrainParams a{};
    namespace R = ReplayShape;
    a.rank = mode >> 8U;
    a.world = R::world;
    a.ranksPerNode = R::ranksPerNode;
    a.tokens = a.maxTokens = R::tokens;
    a.topk = R::topk;
    a.experts = R::experts;
    a.capacity = R::total;
    a.tokenCapacity = R::total;
    a.hidden = R::hidden;
    a.ffn = R::ffn;
    a.limit = R::limit;
    a.dyRowBytes = R::dyPitch;
    a.fp32WeightGrad = 1;
    a.saveMode = MegaMoeTrainW8A8::kSaveBf16;
    auto& s = a.shared;
    s.m = R::tokens;
    s.h = R::hidden;
    s.f = R::ffn;
    s.limit = R::limit;
    s.fp32WeightGrad = 1;
#include "bwd_layout.hpp"
    if constexpr (g_coreType == AscendC::AIV) {
        AscendC::TPipe pipe;
        MegaMoeTrainW8A8::FusedTrain(a, nullptr).Replay(mode & 255U);
    } else {
        Catlass::Arch::Resource<MegaMoeTrainW8A8::Arch> resource;
        MegaMoeTrainW8A8::FusedTrain(a, nullptr, &resource).Replay(mode & 255U);
    }
#endif
}
extern "C" __attribute__((visibility("default"))) int launch_bwd(void* stream, uint8_t* arena, uint64_t ffts,
                                                                 uint32_t mode, uint32_t batch)
{
    if (!stream || !arena || (mode & 255U) > 7U || (mode >> 8U) >= ReplayShape::world || batch != 1U) return -1;
    act_bwd<<<32, 240U * 1024U, stream>>>(arena, ffts, mode);
    return 0;
}
