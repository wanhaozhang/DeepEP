// Copyright (c) 2026, FlexBal contributors
// MoonEP placement in both extensions. Only BF16 publishes home weights here.

#if __has_include("version/asc_devkit_version.h")
#include "version/asc_devkit_version.h"
#endif
#include "basic_api/kernel_basic_intf.h"
#ifdef DEEPEP_MEGAMOE_W8A8_FLEXBAL
#include "common/mega_moe_balance_layout.hpp"
#else
#include "common/mega_moe_peer_slots.hpp"
#endif

#if defined(__NPU_DEVICE__)
#include "kernel_operator.h"
#include "common/moonep_placement.hpp"
#include "common/moonep_rank_barrier.hpp"
#include "mc2_common/mc2_moe_context.hpp"

#ifndef DEEPEP_MEGAMOE_W8A8_FLEXBAL
#include <type_traits>
namespace MegaMoeBalance {
using namespace AscendC;

template <typename T>
__aicore__ inline void Load(LocalTensor<T> scratch, GM_ADDR source, uint32_t count)
{
    GlobalTensor<T> input;
    input.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(source));
    input.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
    SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
    WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
    DataCopyExtParams copy{1, count * uint32_t(sizeof(T)), 0, 0, 0};
    DataCopyPadExtParams<T> pad{false, 0, 0, 0};
    DataCopyPad(scratch, input, copy, pad);
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
}

template <typename T>
__aicore__ inline void Store(LocalTensor<T> scratch, GM_ADDR destination, uint32_t count)
{
    GlobalTensor<T> output;
    output.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(destination));
    output.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
    SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
    WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
    DataCopyExtParams copy{1, count * uint32_t(sizeof(T)), 0, 0, 0};
    DataCopyPad(output, scratch, copy);
    // Complete the read of this UB before the next load reuses it.
    SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
    WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
}

constexpr uint32_t kPingCopyBytes = 64U * 1024U;

template <typename T>
__aicore__ inline void Copy(LocalTensor<T> scratch, GM_ADDR source, GM_ADDR destination,
                             uint64_t elements, uint32_t lane, uint32_t workers, bool localSource = true)
{
    constexpr uint32_t kPingCopyElements = kPingCopyBytes / sizeof(T);
    GlobalTensor<T> input, output;
    input.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(source));
    output.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(destination));
    input.SetL2CacheHint(localSource ? CacheMode::CACHE_MODE_NORMAL : CacheMode::CACHE_MODE_DISABLE);
    output.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
    SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
    SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID1);
    uint32_t slot = 0U;
    for (uint64_t begin = uint64_t(lane) * kPingCopyElements; begin < elements;
         begin += uint64_t(workers) * kPingCopyElements, slot ^= 1U) {
        const uint32_t count =
            elements - begin < kPingCopyElements ? static_cast<uint32_t>(elements - begin) : kPingCopyElements;
        const auto ev = slot ? EVENT_ID1 : EVENT_ID0;
        auto buf = scratch[slot * kPingCopyElements];
        DataCopyExtParams cp{1U, count * uint32_t(sizeof(T)), 0U, 0U, 0U};
        DataCopyPadExtParams<T> pad{false, 0U, 0U, 0U};
        WaitFlag<HardEvent::MTE3_MTE2>(ev);
        DataCopyPad(buf, input[begin], cp, pad);
        SetFlag<HardEvent::MTE2_MTE3>(ev);
        WaitFlag<HardEvent::MTE2_MTE3>(ev);
        DataCopyPad(output[begin], buf, cp);
        SetFlag<HardEvent::MTE3_MTE2>(ev);
    }
    WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
    WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID1);
    PipeBarrier<PIPE_ALL>();
}

template <typename T>
__aicore__ inline void Reduce(LocalTensor<T> scratch, LocalTensor<float> temporary,
                               LocalTensor<float> accumulator, GM_ADDR source, GM_ADDR destination,
                               GM_ADDR const* regions, GM_ADDR mapping, uint64_t gradientOffset,
                               uint64_t planeElements, const KernelConfig& cfg, uint32_t lane, uint32_t workers)
{
    auto* physical = reinterpret_cast<__gm__ int32_t*>(mapping);
    const uint32_t physicalExperts = cfg.home + cfg.replicas;
    // Each peer can contribute at most one entry per replica slot.
    // Scan once per logical expert, then reuse the ordered list for every tile.
    PeerSlots contributors;
    contributors.Init(regions[cfg.rank], WindowLayout(cfg.world, cfg.hidden, cfg.ffn, cfg.home, cfg.replicas,
                                                      cfg.zeroCopyWeights, cfg.fp32Dw), lane);
    for (uint32_t expert = 0; expert < cfg.home; ++expert) {
        const int32_t logical = cfg.rank * cfg.home + expert;
        uint32_t countContributors = 0;
        for (uint32_t peer = 0; peer < cfg.world; ++peer) {
            for (uint32_t slot = 0; slot < cfg.replicas; ++slot) {
                if (ReadGmByPassDCache(physical + peer * physicalExperts + cfg.home + slot) == logical) {
                    contributors.Set(countContributors++, peer * cfg.replicas + slot);
                }
            }
        }
        for (uint64_t begin = uint64_t(lane) * kCopyElements; begin < planeElements;
             begin += uint64_t(workers) * kCopyElements) {
            const uint32_t count = planeElements - begin < kCopyElements ? planeElements - begin : kCopyElements;
            const uint64_t localElement = uint64_t(expert) * planeElements + begin;
            constexpr bool fp32 = std::is_same_v<T, float>;
            if constexpr (fp32) {
                Load(accumulator, source + localElement * sizeof(T), count);
            } else {
                Load(scratch, source + localElement * sizeof(T), count);
                if (countContributors == 0) {
                    Store(scratch, destination + localElement * sizeof(T), count);
                    continue;
                }
                Cast(accumulator, scratch, RoundMode::CAST_NONE, count);
                PipeBarrier<PIPE_V>();
            }
            for (uint32_t i = 0; i < countContributors; ++i) {
                const uint32_t index = contributors.Get(i);
                const uint32_t peer = index / cfg.replicas, slot = index % cfg.replicas;
                GM_ADDR partial = regions[peer] + gradientOffset + (uint64_t(slot) * planeElements + begin) * sizeof(T);
                if constexpr (fp32) {
                    Load(temporary, partial, count);
                } else {
                    Load(scratch, partial, count);
                    Cast(temporary, scratch, RoundMode::CAST_NONE, count);
                    PipeBarrier<PIPE_V>();
                }
                Add(accumulator, accumulator, temporary, count);
                PipeBarrier<PIPE_V>();
            }
            if constexpr (fp32) {
                Store(accumulator, destination + localElement * sizeof(T), count);
            } else {
                Cast(scratch, accumulator, RoundMode::CAST_RINT, count);
                PipeBarrier<PIPE_V>();
                Store(scratch, destination + localElement * sizeof(T), count);
            }
        }
    }
}

}  // namespace MegaMoeBalance
#endif
#endif

using namespace AscendC;

#ifndef DEEPEP_MEGAMOE_W8A8_FLEXBAL
__mix__(1, 2) __global__ __aicore__ void mega_moe_balance(
    GM_ADDR context, GM_ADDR first, GM_ADDR second, GM_ADDR mapping, GM_ADDR output1, GM_ADDR output2,
    MegaMoeBalance::KernelConfig cfg, bool reduce)
{
#if defined(__NPU_DEVICE__)
    InitSocState();
    if constexpr (g_coreType == AIV) {
        using namespace MegaMoeBalance;
        auto* ctx = reinterpret_cast<__gm__ Mc2Aclnn::Bf16MoeContext*>(context);
        GM_ADDR regions[kMaxWorld];
        for (uint32_t peer = 0; peer < cfg.world; ++peer) {
            regions[peer] = reinterpret_cast<GM_ADDR>(ctx->epHcclBuffer[peer]) + cfg.baseOffset;
        }
        const uint32_t lane = GetBlockIdx(), workers = GetBlockNum() * 2;
        const WindowLayout layout(cfg.world, cfg.hidden, cfg.ffn, cfg.home, cfg.replicas, cfg.zeroCopyWeights,
                                  cfg.fp32Dw);
        const auto barrier = [&]() __aicore__ {
            CrossRankBarrier(regions, layout.counterOffset, cfg.rank, cfg.world, lane, workers);
        };
        // Every preceding local kernel has finished on this stream. This
        // collective also retires peer consumers before payload replacement.
        barrier();
        TPipe pipe;
        TBuf<TPosition::VECCALC> b, t, a;
        // Ping-pong Copy uses 128 KiB. Reduction reuses that scratch plus two 16 KiB FP32 buffers.
        pipe.InitBuffer(b, 2U * kPingCopyBytes);
        pipe.InitBuffer(t, kCopyElements * 4);
        pipe.InitBuffer(a, kCopyElements * 4);
        auto scratch = b.Get<bfloat16_t>();
        if (reduce) {
            const auto publish = [&](auto data) __aicore__ {
                const uint64_t skip = uint64_t(cfg.home) * GradientElementBytes(cfg.fp32Dw);
                Copy(data, first + skip * layout.weight1Elements, regions[cfg.rank] + layout.grad1Offset,
                     uint64_t(cfg.replicas) * layout.weight1Elements, lane, workers);
                Copy(data, second + skip * layout.weight2Elements, regions[cfg.rank] + layout.grad2Offset,
                     uint64_t(cfg.replicas) * layout.weight2Elements, lane, workers);
            };
            if (cfg.fp32Dw) publish(b.Get<float>());
            else publish(scratch);
        } else if (mapping) {
            // Every lane sees the same map. Publish each selected owner plane once even
            // when several destinations pull it. Other ranks take both fences as usual.
            uint32_t selected = 0;
            auto* map = reinterpret_cast<__gm__ int32_t*>(mapping);
            const uint32_t slots = cfg.home + cfg.replicas;
            for (uint32_t peer = 0; peer < cfg.world; ++peer) {
                for (uint32_t slot = cfg.home; slot < slots; ++slot) {
                    const int32_t expert = ReadGmByPassDCache(map + peer * slots + slot);
                    const int32_t local = expert - static_cast<int32_t>(cfg.rank * cfg.home);
                    if (local >= 0 && local < static_cast<int32_t>(cfg.home)) selected |= 1U << local;
                }
            }
            for (uint32_t expert = 0; expert < cfg.home; ++expert) {
                if (!(selected & (1U << expert))) continue;
                const uint64_t w1 = expert * layout.weight1Elements * 2, w2 = expert * layout.weight2Elements * 2;
                Copy(scratch, first + w1, regions[cfg.rank] + layout.weight1Offset + w1, layout.weight1Elements, lane, workers);
                Copy(scratch, second + w2, regions[cfg.rank] + layout.weight2Offset + w2, layout.weight2Elements, lane, workers);
            }
        } else {
            Copy(scratch, first, regions[cfg.rank] + layout.weight1Offset,
                 uint64_t(cfg.home) * layout.weight1Elements, lane, workers);
            Copy(scratch, second, regions[cfg.rank] + layout.weight2Offset,
                 uint64_t(cfg.home) * layout.weight2Elements, lane, workers);
        }
        // Publication is collective, so owner pulls never observe partial DMA.
        barrier();
        if (reduce) {
            const auto sum = [&](auto data) __aicore__ {
                Reduce(data, t.Get<float>(), a.Get<float>(), first, output1, regions, mapping, layout.grad1Offset,
                       layout.weight1Elements, cfg, lane, workers);
                Reduce(data, t.Get<float>(), a.Get<float>(), second, output2, regions, mapping, layout.grad2Offset,
                       layout.weight2Elements, cfg, lane, workers);
            };
            if (cfg.fp32Dw) sum(b.Get<float>());
            else sum(scratch);
            // No rank can reuse its replica scratch until every owner is done reading it.
            barrier();
        } else if (mapping && output1 && output2) {
            // Pull this rank's active replica slots from peer home mirrors into
            // the shared reusable replica weight buffer [replicas, ...].
            auto* map = reinterpret_cast<__gm__ int32_t*>(mapping);
            const uint32_t slots = cfg.home + cfg.replicas;
            for (uint32_t slot = 0; slot < cfg.replicas; ++slot) {
                const int32_t logical = ReadGmByPassDCache(map + cfg.rank * slots + cfg.home + slot);
                if (logical < 0) continue;
                const uint32_t owner = static_cast<uint32_t>(logical) / cfg.home;
                const uint32_t expert = static_cast<uint32_t>(logical) % cfg.home;
                const uint64_t srcW1 = uint64_t(expert) * layout.weight1Elements * 2;
                const uint64_t srcW2 = uint64_t(expert) * layout.weight2Elements * 2;
                const uint64_t dstW1 = uint64_t(slot) * layout.weight1Elements * 2;
                const uint64_t dstW2 = uint64_t(slot) * layout.weight2Elements * 2;
                Copy(scratch, regions[owner] + layout.weight1Offset + srcW1, output1 + dstW1,
                     layout.weight1Elements, lane, workers, false);
                Copy(scratch, regions[owner] + layout.weight2Offset + srcW2, output2 + dstW2,
                     layout.weight2Elements, lane, workers, false);
            }
            // No rank can overwrite its SHMEM home mirror until all peers finish pulling.
            barrier();
        }
        PipeBarrier<PIPE_ALL>();
        pipe.Destroy();
    }
#endif
}

extern "C" __attribute__((visibility("default"))) void mega_moe_balance_kernel_do(
    uint32_t block_dim, void* stream, uint8_t* context, uint8_t* first, uint8_t* second, uint8_t* mapping,
    uint8_t* output1, uint8_t* output2, const MegaMoeBalance::KernelConfig* config, bool reduce)
{
    mega_moe_balance<<<block_dim, nullptr, stream>>>(context, first, second, mapping, output1, output2, *config,
                                                    reduce);
}
#endif

__mix__(1, 2) __global__ __aicore__ void mega_moe_moonep_placement(
    GM_ADDR countsAddress, GM_ADDR destinationsAddress, GM_ADDR copiesAddress, int32_t home, int32_t capacity)
{
#if defined(__NPU_DEVICE__)
    if constexpr (g_coreType == AIV) {
        if (GetBlockIdx() != 0) return;
        InitSocState();
        constexpr int maxExperts = 8 * MegaMoeBalance::kMaxHomeExperts;
        int counts[maxExperts], destinations[maxExperts * 8], copies[maxExperts];
        const int experts = home * 8;
        for (int e = 0; e < experts; ++e) {
            counts[e] = ReadGmByPassDCache(reinterpret_cast<__gm__ int*>(countsAddress) + e);
        }
        const bool valid = MegaMoeBalance::PlaceMoonEp(counts, home, capacity, destinations, copies);
        for (int i = 0; i < experts * 8; ++i) {
            WriteGmByPassDCache(reinterpret_cast<__gm__ int*>(destinationsAddress) + i,
                                valid ? destinations[i] : -1);
        }
        for (int i = 0; i < experts; ++i) {
            WriteGmByPassDCache(reinterpret_cast<__gm__ int*>(copiesAddress) + i, valid ? copies[i] : -2);
        }
    }
#endif
}

extern "C" __attribute__((visibility("default"))) void moonep_placement_do(
    void* stream, uint8_t* counts, uint8_t* destinations, uint8_t* copies, int32_t home, int32_t capacity)
{
    mega_moe_moonep_placement<<<1, nullptr, stream>>>(counts, destinations, copies, home, capacity);
}
