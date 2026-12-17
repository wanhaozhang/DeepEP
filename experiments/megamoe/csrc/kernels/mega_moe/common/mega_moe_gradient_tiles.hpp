// Copyright (c) 2026, FlexBal contributors
// Tile publication and FP32 Owner SUM, adapted from FlexBal's mega_moe_gradient_pipe.h.
#pragma once
#include "mega_moe_peer_slots.hpp"

namespace MegaMoeBalance {
// One writer (AIV0) decides both the remaining SUM suffix and the second
// fold. AIV1 requests the suffix only after completing its own fold.
enum OwnerReply : int32_t { AssistSum = 1, OwnerComplete = 2, OwnerBusy = 3 };

#if defined(__NPU_DEVICE__) || defined(__ASC_NPU_HOST__)
__host_aicore__
#endif
constexpr int32_t OwnerReplyFor(bool share, bool dualFold)
{
    return share ? AssistSum : dualFold ? OwnerBusy : OwnerComplete;
}

// One round-robin over all active (projection, home) queues. The exact
// strided head, including the rotation, is preserved by OwnerAssistCut.
#if defined(__NPU_DEVICE__) || defined(__ASC_NPU_HOST__)
__host_aicore__
#endif
constexpr uint32_t OwnerQueueStart(uint32_t worker, uint64_t preceding)
{
    return (worker + 32U - uint32_t(preceding % 32U)) % 32U;
}

// Ownership stays worker-strided. Keep the first unresolved tile and any
// out-of-order completions on lane 0. The helper gets a contiguous suffix
// of at most half the still-live work, without inheriting a stale bitmap.
#if defined(__NPU_DEVICE__) || defined(__ASC_NPU_HOST__)
__host_aicore__
#endif
constexpr uint64_t OwnerAssistCut(uint64_t head, uint64_t limit,
                                                    uint32_t completed, uint32_t workers)
{
    if (head >= limit || !workers) return limit;
    const uint64_t rounds = (limit - head + workers - 1U) / workers;
    uint32_t used = 0, keep = 1;
    for (uint32_t i = 0; completed; ++i, completed >>= 1U) {
        used += completed & 1U;
        keep = i + 1U;
    }
    if (rounds <= keep || used >= rounds) return limit;
    const uint64_t half = (rounds - used) / 2U;
    if (!half) return limit;
    return head + (rounds - half < keep ? keep : rounds - half) * workers;
}
}  // namespace MegaMoeBalance

#if defined(__NPU_DEVICE__)
#include "kernel_operator.h"
#include "mc2_common/mc2_kernel_utils.hpp"
#include "timer/ascend_timer_device.hpp"

namespace MegaMoeBalance {
using namespace AscendC;

// The producer writes directly to its final local dW plane or its symmetric
// replica partial plane. A unique cache line releases that tile after FIX.
__aicore__ inline void PublishGradientTile(__gm__ uint64_t* flags, uint64_t epoch,
                                          uint32_t row, uint32_t col, uint32_t columns)
{
    if (flags == nullptr) return;
    SetFlag<HardEvent::FIX_S>(EVENT_ID0);
    WaitFlag<HardEvent::FIX_S>(EVENT_ID0);
    DataSyncBarrier<MemDsbT::ALL>();
    WriteGmByPassDCache(flags + GradientTileIndex(row, col, columns) * kEpochLineWords, epoch);
    DataSyncBarrier<MemDsbT::ALL>();
}

// Publish two vertically adjacent 128x256 owner reduction tiles from one 256x256 W8A8 FIX tile
// under a single FIX_S + DSB pair (cutting synchronization overhead in half).
__aicore__ inline void PublishGradientTilePair(__gm__ uint64_t* flags, uint64_t epoch,
                                               uint32_t row, uint32_t col, uint32_t columns)
{
    if (flags == nullptr) return;
    SetFlag<HardEvent::FIX_S>(EVENT_ID0);
    WaitFlag<HardEvent::FIX_S>(EVENT_ID0);
    DataSyncBarrier<MemDsbT::ALL>();
    WriteGmByPassDCache(flags + GradientTileIndex(row, col, columns) * kEpochLineWords, epoch);
    WriteGmByPassDCache(flags + GradientTileIndex(row + 128U, col, columns) * kEpochLineWords, epoch);
    DataSyncBarrier<MemDsbT::ALL>();
}

// Caller has already waited on FIX_S (e.g., via 1-tile ping-pong EVENT_ID6/7).
__aicore__ inline void WriteGradientTilePairFlags(__gm__ uint64_t* flags, uint64_t epoch,
                                                  uint32_t row, uint32_t col, uint32_t columns)
{
    if (flags == nullptr) return;
    DataSyncBarrier<MemDsbT::ALL>();
    WriteGmByPassDCache(flags + GradientTileIndex(row, col, columns) * kEpochLineWords, epoch);
    WriteGmByPassDCache(flags + GradientTileIndex(row + 128U, col, columns) * kEpochLineWords, epoch);
    DataSyncBarrier<MemDsbT::ALL>();
}

// One interval for a continuous polling spell, even when a producer is
// many scans away. Stop before borrowing work or entering tile service.
struct GradientPoll {
#ifdef DEEPEP_MEGAMOE_TIMER_DETAIL
    int index = -1;
    MegaMoeTrainTimerDevice* active = nullptr;
    MegaMoeTrainTimer::DynamicTimingType stage{};
#endif
    __aicore__ inline void Start(MegaMoeTrainTimerDevice* timer, MegaMoeTrainTimer::DynamicTimingType type,
                                 uint32_t expert, uint32_t row, uint32_t rows, uint32_t flags)
    {
#ifdef DEEPEP_MEGAMOE_TIMER_DETAIL
        if (active || !timer || !timer->Enabled()) return;
        active = timer;
        stage = type;
        const auto saved = timer->SaveMetadataContext();
        timer->SetScopedTask(expert, row, rows, UINT32_MAX, 0, 0, flags);
        index = timer->BeginPassiveInterval(stage, UINT32_MAX, 256);
        timer->RestoreMetadataContext(saved);
#endif
    }
    __aicore__ inline void Stop()
    {
#ifdef DEEPEP_MEGAMOE_TIMER_DETAIL
        if (active) active->EndPassiveInterval(stage, index);
        active = nullptr;
#endif
    }
};

struct GradientTiles {
    GM_ADDR regions[kMaxWorld]{};
    __gm__ int32_t* map = nullptr;
    uint32_t rank = 0, world = 0, home = 0, slots = 0, hidden = 0, ffn = 0;
    uint64_t epochOffset = 0, activeOffset = 0, flagOffset = 0, partialOffset[2]{};
    uint64_t tileCount[2]{};
    uint32_t sharedHomes = 0;
    bool prefetchRemote = false, fp32 = false, packedPartials = false;
    bool singleRemoteBf16 = false;
    bool ownerPrefetch = false;
    bool balanceOwner = false;

    __aicore__ inline void Init(GM_ADDR physicalMap, uint64_t baseOffset, uint32_t homeCount,
                                GM_ADDR const* windows, uint32_t rankId, uint32_t ranks,
                                uint32_t physical, uint32_t h, uint32_t f, bool prefetch, bool fp32Gradient, bool transposed,
                                bool packBf16 = false)
    {
        if (physicalMap == nullptr) return;
        map = reinterpret_cast<__gm__ int32_t*>(physicalMap);
        rank = rankId;
        world = ranks;
        home = homeCount;
        slots = physical;
        hidden = h;
        ffn = f;
        prefetchRemote = prefetch;
        fp32 = fp32Gradient;
        // Every producer and every reader must select the same layout, even
        // on ranks with no local shared homes or no active guest slots.
        packedPartials = (fp32 || packBf16) && !transposed && h % 256 == 0 && f % 256 == 0;
        const WindowLayout layout(world, h, f, home, slots - home);
        for (uint32_t p = 0; p < world; ++p) regions[p] = windows[p] + baseOffset;
        epochOffset = layout.epochOffset;
        activeOffset = layout.activeOffset;
        flagOffset = layout.tileReadyOffset;
        partialOffset[0] = layout.grad1Offset;
        partialOffset[1] = layout.grad2Offset;
        tileCount[0] = GradientTilesPerPlane(2 * f, h);
        tileCount[1] = GradientTilesPerPlane(h, f);
        const int32_t first = rank * home;
        const auto* cachedMap = reinterpret_cast<const __gm__ int32_t*>(physicalMap);
        for (uint32_t p = 0; p < world; ++p) {
            for (uint32_t s = home; s < slots; ++s) {
                const int32_t local = cachedMap[p * slots + s] - first;
                if (local >= 0 && static_cast<uint32_t>(local) < home) sharedHomes |= uint32_t(1) << local;
            }
        }
    }

    __aicore__ inline uint64_t Epoch() const
    {
        return ReadGmByPassDCache(reinterpret_cast<__gm__ uint64_t*>(regions[rank] + epochOffset));
    }
    __aicore__ inline __gm__ uint32_t* Active(uint32_t peer) const
    {
        return reinterpret_cast<__gm__ uint32_t*>(regions[peer] + activeOffset);
    }
    __aicore__ inline __gm__ uint64_t* Flags(uint32_t peer, uint32_t slot, uint32_t matrix) const
    {
        const uint64_t first = slot * (tileCount[0] + tileCount[1]) + (matrix ? tileCount[0] : 0);
        return reinterpret_cast<__gm__ uint64_t*>(regions[peer] + flagOffset) + first * kEpochLineWords;
    }
    __aicore__ inline bool SharedHome(uint32_t expert) const
    {
        return (sharedHomes & (uint32_t(1) << expert)) != 0;
    }
    __aicore__ inline GM_ADDR Partial(uint32_t peer, uint32_t slot, uint32_t matrix) const
    {
        const uint64_t elements = uint64_t(hidden) * ffn * (matrix ? 1 : 2);
        return regions[peer] + partialOffset[matrix] + (slot - home) * elements * ElementBytes();
    }

    __aicore__ inline uint32_t ElementBytes() const { return fp32 ? sizeof(float) : sizeof(bfloat16_t); }

    // P0-A's existing rank barrier publishes both the epoch and row-presence
    // bits. Only active slots have producers. The final P5/P6 barriers retire
    // all consumers before the next kernel may overwrite these regions.
    __aicore__ inline void Begin(GlobalTensor<int32_t> groups, bool cumulative, uint64_t capacity, uint64_t epoch)
    {
        auto* generation = reinterpret_cast<__gm__ uint64_t*>(regions[rank] + epochOffset);
        WriteGmByPassDCache(generation, epoch);
        uint64_t previous = 0;
        for (uint32_t e = 0; e < slots; ++e) {
            const uint64_t count = static_cast<uint32_t>(groups.GetValue(e));
            const uint64_t end = cumulative ? count : previous + count;
            WriteGmByPassDCache(Active(rank) + e, static_cast<uint32_t>(end > previous && previous < capacity));
            previous = end;
        }
        DataSyncBarrier<MemDsbT::ALL>();
    }

    __aicore__ inline void Wait(uint32_t peer, uint32_t slot, uint32_t matrix, uint64_t tile, uint64_t epoch) const
    {
        auto* flag = Flags(peer, slot, matrix) + tile * kEpochLineWords;
        while (ReadGmByPassDCache(flag) != epoch) {}
    }

    static constexpr uint32_t vectorRows = 32;
    static constexpr uint32_t vectorElements = vectorRows * kGradTileN;
    // This phase binds raw UB after P1 has drained. No TPipe owns the event pool.
    template <HardEvent event>
    __aicore__ static inline void Fence()
    {
        SetFlag<event>(EVENT_ID0);
        WaitFlag<event>(EVENT_ID0);
    }

    template <uint32_t Rows, typename Element, bool CacheLocal = false>
    __aicore__ inline void CopyToUb(LocalTensor<Element> ub, GM_ADDR plane, uint64_t start, uint32_t stride) const
    {
        constexpr uint32_t bytes = sizeof(Element);
        GlobalTensor<Element> gm;
        gm.SetGlobalBuffer(reinterpret_cast<__gm__ Element*>(plane) + start);
        gm.SetL2CacheHint(CacheLocal ? AscendC::CacheMode::CACHE_MODE_NORMAL
                                     : AscendC::CacheMode::CACHE_MODE_DISABLE);
        DataCopyExtParams cp{Rows, kGradTileN * bytes, (stride - kGradTileN) * bytes, 0, 0};
        DataCopyPadExtParams<Element> pad{false, 0, 0, 0};
        DataCopyPad(ub, gm, cp, pad);
    }
    template <uint32_t Rows, typename Element, bool CacheLocal = false>
    __aicore__ inline void Load(LocalTensor<Element> ub, GM_ADDR plane, uint64_t start, uint32_t stride) const
    {
        Fence<HardEvent::V_MTE2>();
        CopyToUb<Rows, Element, CacheLocal>(ub, plane, start, stride);
        Fence<HardEvent::MTE2_V>();
    }
    template <uint32_t Rows, typename Element, bool CacheLocal = false>
    __aicore__ inline void Store(LocalTensor<Element> ub, GM_ADDR plane, uint64_t start, uint32_t stride) const
    {
        constexpr uint32_t bytes = sizeof(Element);
        GlobalTensor<Element> gm;
        gm.SetGlobalBuffer(reinterpret_cast<__gm__ Element*>(plane) + start);
        gm.SetL2CacheHint(CacheLocal ? AscendC::CacheMode::CACHE_MODE_NORMAL
                                     : AscendC::CacheMode::CACHE_MODE_DISABLE);
        DataCopyExtParams cp{Rows, kGradTileN * bytes, 0, (stride - kGradTileN) * bytes, 0};
        Fence<HardEvent::V_MTE3>();
        DataCopyPad(gm, ub, cp);
        Fence<HardEvent::MTE3_V>();
        Fence<HardEvent::MTE3_MTE2>();
    }

    struct Contributors {
        PeerSlots ids;
        uint32_t offsets[kMaxHomeExperts + 1]{};
        uint32_t localRows = 0;
    };

    __aicore__ inline void Collect(Contributors& table) const
    {
        uint32_t next = 0;
        for (uint32_t e = 0; e < home; ++e) {
            if (SharedHome(e)) {
                if (ReadGmByPassDCache(Active(rank) + e)) table.localRows |= uint32_t(1) << e;
                for (uint32_t p = 0; p < world; ++p) {
                    for (uint32_t s = home; s < slots; ++s) {
                        if (ReadGmByPassDCache(map + p * slots + s) == static_cast<int32_t>(rank * home + e) &&
                            ReadGmByPassDCache(Active(p) + s)) {
                            table.ids.Set(next++, p * slots + s);
                        }
                    }
                }
            }
            table.offsets[e + 1] = next;
        }
    }

    __aicore__ inline bool TileReady(const Contributors& table, uint32_t e, bool local, uint32_t matrix,
                                     uint64_t tile, uint64_t epoch) const
    {
        const uint64_t index = tile * kEpochLineWords;
        if (local && ReadGmByPassDCache(Flags(rank, e, matrix) + index) != epoch) return false;
        for (uint32_t i = table.offsets[e]; i < table.offsets[e + 1]; ++i) {
            const uint32_t id = table.ids.Get(i);
            if (ReadGmByPassDCache(Flags(id / slots, id % slots, matrix) + index) != epoch) return false;
        }
        return true;
    }

    // Only guest partials use the FIX block layout. Both 128-row ready
    // flags keep their original logical coordinates. Rows is one complete
    // strip within the acquired half, so a copy never touches its sibling.
    template <uint32_t Rows>
    __aicore__ inline void CopyBf16Partial(LocalTensor<bfloat16_t> dst, GM_ADDR partial, uint32_t row,
                                         uint32_t col, uint32_t cols) const
    {
        static_assert(kGradTileM == 128U && kGradTileN == 256U && kGradTileM % Rows == 0U);
        if (packedPartials) {
            const uint64_t block = uint64_t(row / 256U) * (cols / 256U) + col / 256U;
            const uint64_t start = block * 256U * 256U + (row % 256U) * 256U;
            GlobalTensor<bfloat16_t> source;
            source.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(partial) + start);
            source.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
            DataCopy(dst, source, Rows * kGradTileN);
        } else {
            CopyToUb<Rows>(dst, partial, uint64_t(row) * cols + col, cols);
        }
    }

    // TileReady and its acquire barrier cover the entire 128x256 tile. For
    // exactly one remote contributor, load both halves in one DMA
    // and keep the 32-row FP32 conversion and addition order unchanged.
    __aicore__ inline void SumSingleRemoteBf16(GM_ADDR remote, bool local, GM_ADDR output,
                                             uint32_t row, uint32_t col, uint32_t cols) const
    {
        constexpr uint32_t tile = kGradTileM * kGradTileN;
        constexpr uint32_t plane = tile * sizeof(bfloat16_t);
        constexpr uint32_t work = vectorElements * sizeof(float);
        static_assert(tile % vectorElements == 0 && 2 * plane + 2 * work == 192U * 1024U);
        // KiB [0,64) local/result, [64,128) remote, [128,160) tmp,
        // [160,192) accumulator. Same UB extent as the two-strip path.
        LocalTensor<bfloat16_t> value(TPosition::VECCALC, 0, tile);
        LocalTensor<bfloat16_t> partial(TPosition::VECCALC, plane, tile);
        LocalTensor<float> tmp(TPosition::VECCALC, 2 * plane, vectorElements);
        LocalTensor<float> sum(TPosition::VECCALC, 2 * plane + work, vectorElements);
        const uint64_t start = uint64_t(row) * cols + col;
        Fence<HardEvent::V_MTE2>();
        CopyBf16Partial<kGradTileM>(partial, remote, row, col, cols);
        if (local) CopyToUb<kGradTileM, bfloat16_t, true>(value, output, start, cols);
        Fence<HardEvent::MTE2_V>();
        for (uint32_t i = 0; i < tile; i += vectorElements) {
            if (local) Cast(sum, value[i], RoundMode::CAST_NONE, vectorElements);
            else Duplicate(sum, 0.0f, vectorElements);
            Cast(tmp, partial[i], RoundMode::CAST_NONE, vectorElements);
            PipeBarrier<PIPE_V>();
            Add(sum, sum, tmp, vectorElements);
            PipeBarrier<PIPE_V>();
            Cast(value[i], sum, RoundMode::CAST_RINT, vectorElements);
            // Retire this read before reusing the two FP32 workspaces.
            PipeBarrier<PIPE_V>();
        }
        // Store includes V->MTE3 and both MTE3->V/MTE2 reuse edges.
        Store<kGradTileM, bfloat16_t, true>(value, output, start, cols);
        Fence<HardEvent::MTE3_S>();
    }

    template <uint32_t Rows, bool Prefetch>
    __aicore__ inline void SumTileStrips(const Contributors& table, uint32_t e, bool local, uint32_t matrix,
                                         GM_ADDR output, uint32_t row, uint32_t col, uint32_t cols) const
    {
        constexpr uint32_t n = Rows * kGradTileN;
        LocalTensor<bfloat16_t> value(TPosition::VECCALC, 0, n);
        LocalTensor<float> tmp(TPosition::VECCALC, n * sizeof(bfloat16_t), n);
        LocalTensor<float> sum(TPosition::VECCALC, n * (sizeof(bfloat16_t) + sizeof(float)), n);
        LocalTensor<bfloat16_t> nextValue(TPosition::VECCALC, n * (sizeof(bfloat16_t) + 2 * sizeof(float)), n);
        const uint32_t first = table.offsets[e], end = table.offsets[e + 1];
        const auto remote = [&](uint32_t i) __aicore__ {
            const uint32_t id = table.ids.Get(i);
            return Partial(id / slots, id % slots, matrix);
        };
        const auto accumulate = [&](LocalTensor<bfloat16_t> input) __aicore__ {
            for (uint32_t i = 0; i < n; i += vectorElements)
                Cast(tmp[i], input[i], RoundMode::CAST_NONE, vectorElements);
            PipeBarrier<PIPE_V>();
            for (uint32_t i = 0; i < n; i += vectorElements)
                Add(sum[i], sum[i], tmp[i], vectorElements);
            PipeBarrier<PIPE_V>();
        };
        for (uint32_t j = 0; j < kGradTileM; j += Rows) {
            const uint64_t start = uint64_t(row + j) * cols + col;
            if (local) {
                Load<Rows, bfloat16_t, true>(value, output, start, cols);
                for (uint32_t i = 0; i < n; i += vectorElements)
                    Cast(sum[i], value[i], RoundMode::CAST_NONE, vectorElements);
            } else {
                for (uint32_t i = 0; i < n; i += vectorElements)
                    Duplicate(sum[i], 0.0f, vectorElements);
            }
            PipeBarrier<PIPE_V>();
            if (Prefetch && end - first > 1) {
                Fence<HardEvent::V_MTE2>();
                CopyBf16Partial<Rows>(value, remote(first), row + j, col, cols);
                SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
                for (uint32_t i = first; i < end; ++i) {
                    const bool alternate = (i - first) & 1U;
                    WaitFlag<HardEvent::MTE2_V>(alternate ? EVENT_ID1 : EVENT_ID0);
                    if (i + 1 < end) {
                        if (i != first) Fence<HardEvent::V_MTE2>();
                        CopyBf16Partial<Rows>(alternate ? value : nextValue, remote(i + 1), row + j, col, cols);
                        SetFlag<HardEvent::MTE2_V>(alternate ? EVENT_ID0 : EVENT_ID1);
                    }
                    // The next copy can overlap this cast/add. Addition still
                    // follows the original rank/slot order.
                    accumulate(alternate ? nextValue : value);
                }
            } else {
                for (uint32_t i = first; i < end; ++i) {
                    Fence<HardEvent::V_MTE2>();
                    CopyBf16Partial<Rows>(value, remote(i), row + j, col, cols);
                    Fence<HardEvent::MTE2_V>();
                    accumulate(value);
                }
            }
            for (uint32_t i = 0; i < n; i += vectorElements)
                Cast(value[i], sum[i], RoundMode::CAST_RINT, vectorElements);
            Store<Rows, bfloat16_t, true>(value, output, start, cols);
        }
        // The output belongs to this worker until the final write retires.
        Fence<HardEvent::MTE3_S>();
    }

    template <uint32_t Rows, bool Prefetch>
    __aicore__ inline void SumFp32TileStrips(const Contributors& table, uint32_t e, bool local, uint32_t matrix,
                                             GM_ADDR output, uint32_t row, uint32_t col, uint32_t cols) const
    {
        constexpr uint32_t n = Rows * kGradTileN;
        // 64-row prefetch uses 3 * 64 KiB = 192 KiB UB (matching BF16 SumTileStrips<64, true>).
        LocalTensor<float> sum(TPosition::VECCALC, 0, n);
        LocalTensor<float> value(TPosition::VECCALC, n * sizeof(float), n);
        LocalTensor<float> nextValue(TPosition::VECCALC, 2 * n * sizeof(float), n);
        const uint32_t first = table.offsets[e], end = table.offsets[e + 1];
        const auto copyRemote = [&](LocalTensor<float> dst, uint32_t idx, uint32_t j, uint64_t start) __aicore__ {
            const uint32_t id = table.ids.Get(idx);
            GM_ADDR partial = Partial(id / slots, id % slots, matrix);
            if (packedPartials) {
                const uint64_t block = uint64_t(row / 256) * (cols / 256) + col / 256;
                const uint64_t packedStart = block * 256 * 256 + (row % 256 + j) * 256;
                GlobalTensor<float> source;
                source.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(partial) + packedStart);
                source.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
                DataCopy(dst, source, n);
            } else {
                CopyToUb<Rows>(dst, partial, start, cols);
            }
        };
        const auto accumulate = [&](LocalTensor<float> input) __aicore__ {
            for (uint32_t k = 0; k < n; k += vectorElements)
                Add(sum[k], sum[k], input[k], vectorElements);
            PipeBarrier<PIPE_V>();
        };
        // CP-SAT V2-B1 2D-UB optimal 192 KiB cross-strip pipelining for 1-contributor FP32 tiles:
        // L2-cached local output + back-to-back Load(sum0)+Load(rem0) + overlapped Store(sum0) || Load(sum1)+Load(rem1).
        if constexpr (Prefetch && Rows == 64U && kGradTileM == 128U) {
            if (end - first == 1U) {
                const uint64_t start0 = uint64_t(row) * cols + col;
                const uint64_t start1 = uint64_t(row + 64U) * cols + col;
                auto& sum0 = sum;
                auto& rem = value;
                auto& sum1 = nextValue;
                GlobalTensor<float> out0, out1;
                out0.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(output) + start0);
                out1.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(output) + start1);
                out0.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_NORMAL);
                out1.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_NORMAL);
                constexpr uint32_t bytes = sizeof(float);
                DataCopyExtParams stCp{Rows, kGradTileN * bytes, 0, (cols - kGradTileN) * bytes, 0};

                Fence<HardEvent::V_MTE2>();
                if (local) {
                    CopyToUb<Rows, float, true>(sum0, output, start0, cols);
                }
                copyRemote(rem, first, 0U, start0);
                SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
                if (!local) {
                    for (uint32_t k = 0; k < n; k += vectorElements) Duplicate(sum0[k], 0.0f, vectorElements);
                    PipeBarrier<PIPE_V>();
                }
                WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
                accumulate(rem);
                SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
                SetFlag<HardEvent::V_MTE2>(EVENT_ID1);

                WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
                DataCopyPad(out0, sum0, stCp);
                SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);

                WaitFlag<HardEvent::V_MTE2>(EVENT_ID1);
                if (local) {
                    CopyToUb<Rows, float, true>(sum1, output, start1, cols);
                }
                copyRemote(rem, first, 64U, start1);
                SetFlag<HardEvent::MTE2_V>(EVENT_ID1);
                if (!local) {
                    for (uint32_t k = 0; k < n; k += vectorElements) Duplicate(sum1[k], 0.0f, vectorElements);
                    PipeBarrier<PIPE_V>();
                }
                WaitFlag<HardEvent::MTE2_V>(EVENT_ID1);
                for (uint32_t k = 0; k < n; k += vectorElements)
                    Add(sum1[k], sum1[k], rem[k], vectorElements);
                PipeBarrier<PIPE_V>();
                SetFlag<HardEvent::V_MTE3>(EVENT_ID1);
                WaitFlag<HardEvent::V_MTE3>(EVENT_ID1);
                DataCopyPad(out1, sum1, stCp);
                SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID1);

                WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
                WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID1);
                Fence<HardEvent::MTE3_V>();
                Fence<HardEvent::MTE3_S>();
                return;
            }
        }
        for (uint32_t j = 0; j < kGradTileM; j += Rows) {
            const uint64_t start = uint64_t(row + j) * cols + col;
            if (local) {
                Load<Rows, float, true>(sum, output, start, cols);
            } else {
                for (uint32_t k = 0; k < n; k += vectorElements)
                    Duplicate(sum[k], 0.0f, vectorElements);
            }
            PipeBarrier<PIPE_V>();
            if constexpr (Prefetch) {
                if (end - first > 1) {
                    Fence<HardEvent::V_MTE2>();
                    copyRemote(value, first, j, start);
                    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
                    for (uint32_t i = first; i < end; ++i) {
                        const bool alternate = ((i - first) & 1U) != 0U;
                        WaitFlag<HardEvent::MTE2_V>(alternate ? EVENT_ID1 : EVENT_ID0);
                        if (i + 1 < end) {
                            if (i != first) Fence<HardEvent::V_MTE2>();
                            copyRemote(alternate ? value : nextValue, i + 1, j, start);
                            SetFlag<HardEvent::MTE2_V>(alternate ? EVENT_ID0 : EVENT_ID1);
                        }
                        // Overlap remote HCCS MTE2 read with vector Add while preserving exact summation order.
                        accumulate(alternate ? nextValue : value);
                    }
                } else if (end - first == 1) {
                    Fence<HardEvent::V_MTE2>();
                    copyRemote(value, first, j, start);
                    Fence<HardEvent::MTE2_V>();
                    accumulate(value);
                }
            } else {
                for (uint32_t i = first; i < end; ++i) {
                    Fence<HardEvent::V_MTE2>();
                    copyRemote(value, i, j, start);
                    Fence<HardEvent::MTE2_V>();
                    accumulate(value);
                }
            }
            Store<Rows, float, true>(sum, output, start, cols);
        }
        Fence<HardEvent::MTE3_S>();
    }

    __aicore__ inline void SumTile(const Contributors& table, uint32_t e, bool local, uint32_t matrix,
                                   GM_ADDR output, uint32_t row, uint32_t col, uint32_t cols) const
    {
        // The Ascend 950 prefetch path uses 192 KiB of UB with 64-row transfers.
        if (fp32) {
            if (prefetchRemote) {
                SumFp32TileStrips<2 * vectorRows, true>(table, e, local, matrix, output, row, col, cols);
            } else {
                SumFp32TileStrips<vectorRows, false>(table, e, local, matrix, output, row, col, cols);
            }
        } else if (prefetchRemote && singleRemoteBf16 && table.offsets[e + 1] - table.offsets[e] == 1U) {
            const uint32_t id = table.ids.Get(table.offsets[e]);
            SumSingleRemoteBf16(Partial(id / slots, id % slots, matrix), local, output, row, col, cols);
        } else if (prefetchRemote) {
            SumTileStrips<2 * vectorRows, true>(table, e, local, matrix, output, row, col, cols);
        } else {
            SumTileStrips<vectorRows, false>(table, e, local, matrix, output, row, col, cols);
        }
    }

    struct OwnerQueue {
        uint32_t expert, matrix, cols;
        uint64_t head, limit;
        uint32_t completed;
        bool local;
        GM_ADDR output;
    };

    // A final owner drain can acquire several ready tiles of the same
    // worker-strided queue together. This never crosses an unready flag,
    // an out-of-order completion, the eight-bit scan or an assist cut.
    __aicore__ inline uint32_t ReadyRun(const Contributors& table, const OwnerQueue& q,
                                       uint32_t i, uint32_t workers, uint64_t epoch) const
    {
        uint32_t count = 1;  // The caller already validated q.head + i * workers.
        for (uint32_t j = i + 1U; j < 8U; ++j) {
            const uint64_t tile = q.head + uint64_t(j) * workers;
            if (tile >= q.limit || (q.completed & (1U << j)) ||
                !TileReady(table, q.expert, q.local, q.matrix, tile, epoch)) break;
            ++count;
        }
        return count;
    }

    // Only one contributor, hence every element still performs the same
    // (local or +0) + remote in FP32, followed by the same BF16 RINT.
    __aicore__ inline void SumPackedRun(const Contributors& table, const OwnerQueue& q, uint64_t first,
                                       uint32_t workers, uint32_t count, MegaMoeTrainTimerDevice* timer) const
    {
        constexpr uint32_t tile = kGradTileM * kGradTileN;
        constexpr uint32_t plane = tile * sizeof(bfloat16_t);
        constexpr uint32_t chunk = 16U * kGradTileN, scratch = chunk * sizeof(float);
        static_assert(tile % chunk == 0 && 3U * plane + 2U * scratch == 224U * 1024U);
        // KiB [0,64) local/result, [64,128) and [128,192) remote ping-pong,
        // [192,208) and [208,224) FP32 scratch. No live dP or quantizer UB.
        LocalTensor<bfloat16_t> value(TPosition::VECCALC, 0, tile);
        LocalTensor<bfloat16_t> even(TPosition::VECCALC, plane, tile);
        LocalTensor<bfloat16_t> odd(TPosition::VECCALC, 2U * plane, tile);
        LocalTensor<float> tmp(TPosition::VECCALC, 3U * plane, chunk);
        LocalTensor<float> sum(TPosition::VECCALC, 3U * plane + scratch, chunk);
        const uint32_t id = table.ids.Get(table.offsets[q.expert]);
        GM_ADDR remote = Partial(id / slots, id % slots, q.matrix);
        const uint32_t nc = q.cols / kGradTileN;
        const auto stage = q.matrix ? MegaMoeTrainTimer::AIV_BW_OWNER_DW2_SUM
                                    : MegaMoeTrainTimer::AIV_BW_OWNER_DW1_SUM;
        for (uint32_t j = 0; j < count; ++j) {
            const uint64_t current = first + uint64_t(j) * workers;
            const uint32_t row = current / nc * kGradTileM, col = current % nc * kGradTileN;
            MegaMoeTrainTimerTileScope service(timer, stage, q.expert, row, col, kGradTileM, kGradTileN,
                                               0, kGradTileM, kGradTileN, 0U);
            const uint64_t start = uint64_t(row) * q.cols + col;
            if (j == 0) {
                Fence<HardEvent::V_MTE2>();
                CopyBf16Partial<kGradTileM>(even, remote, row, col, q.cols);
            }
            if (q.local) CopyToUb<kGradTileM, bfloat16_t, true>(value, q.output, start, q.cols);
            // Acquire this remote load and any local read. Issue the next
            // load AFTER the event, so V need not wait on an unrelated tile.
            Fence<HardEvent::MTE2_V>();
            if (j + 1U < count) {
                const uint64_t next = current + workers;
                CopyBf16Partial<kGradTileM>(j & 1U ? even : odd, remote,
                    next / nc * kGradTileM, next % nc * kGradTileN, q.cols);
            }
            auto partial = j & 1U ? odd : even;
            for (uint32_t k = 0; k < tile; k += chunk) {
                if (q.local) Cast(sum, value[k], RoundMode::CAST_NONE, chunk);
                else Duplicate(sum, 0.0f, chunk);
                Cast(tmp, partial[k], RoundMode::CAST_NONE, chunk);
                PipeBarrier<PIPE_V>();
                Add(sum, sum, tmp, chunk);
                PipeBarrier<PIPE_V>();
                Cast(value[k], sum, RoundMode::CAST_RINT, chunk);
                PipeBarrier<PIPE_V>();
            }
            // V -> MTE3 -> MTE2 protects both local reuse and the previous
            // remote bank. MTE3 -> V also protects a missing local input.
            Store<kGradTileM, bfloat16_t, true>(value, q.output, start, q.cols);
            if (j + 1U == count) Fence<HardEvent::MTE3_S>();
        }
    }

    struct OwnerDrain {
        Contributors table;
        OwnerQueue queues[2 * kMaxHomeExperts];
        uint64_t epoch;
        uint32_t count = 0, pending = 0, next = 0;
        bool started = false, assisting = false, takeFold = false;
    };

    enum class DrainPart : uint32_t { All, Leading, Trailing };

    __aicore__ inline void StartDrain(OwnerDrain& drain, uint32_t worker, uint32_t workers, GM_ADDR dw1, GM_ADDR dw2,
                                  bool dw2First, DrainPart part = DrainPart::All) const
    {
        if (!sharedHomes) return;
        drain.started = true;
        auto& table = drain.table;
        table.ids.Init(regions[rank], WindowLayout(world, hidden, ffn, home, slots - home), worker + (part == DrainPart::Trailing ? workers : 0));
        Collect(table);
        drain.epoch = Epoch();
        const bool rotate = balanceOwner && part == DrainPart::All && workers == 32U &&
                            tileCount[0] >= workers && tileCount[1] >= workers;
        uint64_t preceding = 0;
        for (uint32_t pass = 0; pass < 2; ++pass) {
            const uint32_t m = dw2First ? 1 - pass : pass;
            const uint32_t cols = m ? ffn : hidden;
            const uint32_t rows = m ? hidden : 2 * ffn;
            // Reserve a disjoint tail for the sister lane after it has delivered
            // dX/dP and finished unpermute. The split is a whole worker round.
            const uint64_t cut = ((tileCount[m] / workers) * 3 / 4) * workers;
            const uint64_t begin = worker + (part == DrainPart::Trailing ? cut : 0);
            const uint64_t end = part == DrainPart::Leading ? cut : tileCount[m];
            if (begin >= end) continue;
            for (uint32_t e = 0; e < home; ++e) {
                const bool local = (table.localRows & (uint32_t(1) << e)) != 0;
                if (!SharedHome(e) || (local && table.offsets[e] == table.offsets[e + 1])) continue;
                GM_ADDR output = (m ? dw2 : dw1) + uint64_t(e) * rows * cols * ElementBytes();
                const uint64_t first = rotate ? OwnerQueueStart(worker, preceding) : begin;
                drain.queues[drain.count++] = {e, m, cols, first, end, 0, local, output};
                preceding += end;
            }
        }
        // Retain static tile ownership and the exact contributor summation order.
        // A stalled tile never blocks progress of another expert or projection.
        drain.pending = drain.count;
    }

    struct AdaptiveHandoff {
        __gm__ int32_t* aiv1Arrived = nullptr;
        __gm__ int32_t* aiv0Done = nullptr;
        __gm__ int32_t* midBase = nullptr;
        uint64_t midStrideInts = 0;
        bool active = false, flex = false, fold = false;
    };

    __aicore__ inline void StartAdaptiveAssistDrain(OwnerDrain& drain, uint32_t worker, uint32_t workers,
                                                    GM_ADDR dw1, GM_ADDR dw2, bool dw2First,
                                                    __gm__ int32_t* midBase, uint64_t midStrideInts) const
    {
        if (!sharedHomes) return;
        auto& table = drain.table;
        table.ids.Init(regions[rank], WindowLayout(world, hidden, ffn, home, slots - home), worker + workers);
        Collect(table);
        drain.epoch = Epoch();
        drain.count = 0;
        drain.next = 0;
        uint32_t qi = 0;
        for (uint32_t pass = 0; pass < 2; ++pass) {
            const uint32_t m = dw2First ? 1 - pass : pass;
            const uint32_t cols = m ? ffn : hidden;
            const uint32_t rows = m ? hidden : 2 * ffn;
            const uint64_t end = tileCount[m];
            if (worker >= end) continue;
            for (uint32_t e = 0; e < home; ++e) {
                const bool local = (table.localRows & (uint32_t(1) << e)) != 0;
                if (!SharedHome(e) || (local && table.offsets[e] == table.offsets[e + 1])) continue;
                const uint64_t begin =
                    static_cast<uint64_t>(ReadGmByPassDCache(midBase + uint64_t(qi) * midStrideInts));
                ++qi;
                if (begin >= end) continue;
                GM_ADDR output = (m ? dw2 : dw1) + uint64_t(e) * rows * cols * ElementBytes();
                drain.queues[drain.count++] = {e, m, cols, begin, end, 0, local, output};
            }
        }
        drain.pending = drain.count;
    }

    // True only when the caller's entire nonblocking SUM budget was used.
    __aicore__ inline bool DrainReady(OwnerDrain& drain, uint32_t workers, bool wait,
                                      MegaMoeTrainTimerDevice* timer,
                                      const AdaptiveHandoff* handoff = nullptr,
                                      uint32_t maxReady = 0) const
    {
        const auto& table = drain.table;
        const auto epoch = drain.epoch;
        const uint32_t count = drain.count;
        auto& pending = drain.pending;
        auto& next = drain.next;
        bool handedOff = false;
        const bool early = maxReady != 0;
        const bool prefetch = ownerPrefetch && wait && !early && !drain.assisting && workers == 32U &&
                              world == 32U && !fp32 && packedPartials && prefetchRemote && singleRemoteBf16;
        GradientPoll poll;
        while (pending != 0) {
#ifdef DEEPEP_MEGAMOE_TIMER_DETAIL
            if (early || drain.assisting || (handoff && handoff->flex)) {
                const auto& q = drain.queues[next];
                const auto type = q.matrix ? MegaMoeTrainTimer::AIV_BW_OWNER_DW2_WAIT
                                           : MegaMoeTrainTimer::AIV_BW_OWNER_DW1_WAIT;
                poll.Start(timer, type, q.expert, 0, pending, 0x4501);
            }
#endif
            if (handoff != nullptr && handoff->active && !handedOff &&
                ReadGmByPassDCache(handoff->aiv1Arrived) >= 1) {
                // For 196/392 tiles, eight reserved rounds can exceed the
                // entire queue. Estimate shareable SUM work from active
                // contributors and *remaining* tiles, after early service.
                uint64_t work = 0;
                if (handoff->flex) {
                    for (uint32_t qi = 0; qi < count; ++qi) {
                        const auto& q = drain.queues[qi];
                        const auto cut = OwnerAssistCut(q.head, q.limit, q.completed, workers);
                        const auto copies = table.offsets[q.expert + 1] - table.offsets[q.expert];
                        work += ((q.limit - cut + workers - 1U) / workers) * (copies + 1U);
                    }
                }
                const bool share = !handoff->flex || work >= 4U;
                for (uint32_t qi = 0; share && qi < count; ++qi) {
                    auto& q = drain.queues[qi];
                    const uint64_t safeHead = q.head + 8ULL * workers;
                    uint64_t mid = q.limit;
                    if (handoff->flex) {
                        mid = OwnerAssistCut(q.head, q.limit, q.completed, workers);
                        q.limit = mid;
                    } else if (safeHead < q.limit) {
                        const uint64_t remRounds = (q.limit - safeHead + workers - 1ULL) / workers;
                        const uint64_t aiv0Extra = (remRounds / 2ULL) * workers;
                        const uint64_t splitTile = safeHead + aiv0Extra;
                        if (splitTile < q.limit) {
                            q.limit = splitTile;
                            mid = splitTile;
                        }
                    }
                    WriteGmByPassDCache(handoff->midBase + uint64_t(qi) * handoff->midStrideInts,
                                        static_cast<int32_t>(mid));
                }
                DataSyncBarrier<MemDsbT::ALL>();
                // The request arrived before completion. In dual-fold mode
                // AIV1 takes the remaining fold even for an unsplittable SUM.
                WriteGmByPassDCache(handoff->aiv0Done, OwnerReplyFor(share, handoff->fold));
                handedOff = true;
            }
            bool progressed = false;
            for (uint32_t scan = 0; scan < count; ++scan) {
                const uint32_t index = (next + scan) % count;
                auto& q = drain.queues[index];
                for (uint32_t i = 0; i < 8; ++i) {
                    const uint64_t tile = q.head + uint64_t(i) * workers;
                    if (tile >= q.limit) break;
                    if ((q.completed & (1U << i)) || !TileReady(table, q.expert, q.local, q.matrix, tile, epoch))
                        continue;
                    const uint32_t run = prefetch && table.offsets[q.expert + 1] - table.offsets[q.expert] == 1U
                                           ? ReadyRun(table, q, i, workers, epoch) : 1U;
                    const uint32_t nc = q.cols / kGradTileN;
                    const uint32_t row = (tile / nc) * kGradTileM, col = (tile % nc) * kGradTileN;
                    DataSyncBarrier<MemDsbT::ALL>();
                    const auto stage = q.matrix ? MegaMoeTrainTimer::AIV_BW_OWNER_DW2_SUM
                                                : MegaMoeTrainTimer::AIV_BW_OWNER_DW1_SUM;
                    poll.Stop();
                    if (run > 1U) {
                        SumPackedRun(table, q, tile, workers, run, timer);
                    } else {
                        MegaMoeTrainTimerTileScope service(timer, stage, q.expert, row, col, kGradTileM, kGradTileN, 0,
                                                          kGradTileM, kGradTileN,
                                                          early ? 0x4502 : drain.assisting ? 0x4504 : 0U);
                        SumTile(table, q.expert, q.local, q.matrix, q.output, row, col, q.cols);
                    }
                    // The whole run retired before its bitmap or a new
                    // handoff can become visible. No prefetched suffix escapes.
                    q.completed |= ((1U << run) - 1U) << i;
                    while (q.completed & 1U) {
                        q.completed >>= 1U;
                        q.head += workers;
                    }
                    if (q.head >= q.limit) --pending;
                    next = (index + 1) % count;
                    // Only the pre-tail, non-blocking caller supplies a slice limit.
                    // Leave pending/head/completed/next intact for the regular final drain.
                    if (!wait && !handoff && maxReady && --maxReady == 0) return true;
                    progressed = true;
                    break;
                }
                if (progressed) break;
            }
            if (!progressed) {
                if (!wait) {
                    poll.Stop();
                    return false;
                }
                const auto start = GetSystemCycle();
                while (GetSystemCycle() - start < 100) {}
            }
        }
        poll.Stop();
        if (handoff != nullptr && handoff->active && !handedOff) {
            drain.takeFold = handoff->fold;
            DataSyncBarrier<MemDsbT::ALL>();
            WriteGmByPassDCache(handoff->aiv0Done, int32_t(OwnerComplete));
        }
        return false;
    }
};
}  // namespace MegaMoeBalance
#endif
