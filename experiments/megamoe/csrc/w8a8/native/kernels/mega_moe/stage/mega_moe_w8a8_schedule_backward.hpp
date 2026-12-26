// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// Ordinary full-K tile pipeline. Include inside MegaMoeTrainW8A8.
#pragma once

// Per-producer cache lines. GM tile outputs are disjoint and remain valid
// until the invocation drains, so a monotonic sequence needs no tile ACK.
enum PipelineFlag : uint32_t {
    G1_SEQUENCE = 0,
    ACTIVATION_DONE = 1,
    G2_SEQUENCE = 2,
    DB_SEQUENCE = 3,
    DZ_DONE = 4,
    DW1_ESTIMATED_END = 5,
    WGRAD_READY = 6,
    DW_DONE = 7,
    SOURCE_PEERS_READY = 8,
    DISPATCH_ROW_READY = 9,
    DISPATCH_EXPERT_DONE = 10,
    D_WGRAD_READY = 11,
    SHARED_CUBE,
    SHARED_VECTOR,
    REPLAY_READY
};

__aicore__ inline uint64_t FusedTrain::FlagAddress(uint32_t section, uint32_t e, uint32_t worker) const
{
    if (section >= SHARED_CUBE) {
        const uint64_t base = RowFlagCount() + uint64_t(a.experts) * (11 * VCores() + DzStripes());
        return a.pipeline + (base + (section - SHARED_CUBE) * GetBlockNum() + worker) * 64;
    }
    const uint64_t index = section == DISPATCH_ROW_READY ? uint64_t(e) * ((a.capacity + 255) / 256) + worker
                                                         : uint64_t(RowFlagCount()) +
                                                               (uint64_t(section == DISPATCH_EXPERT_DONE ? 9
                                                                         : section == D_WGRAD_READY      ? 10
                                                                                                         : section) *
                                                                    a.experts +
                                                                e) *
                                                                   VCores() +
                                                               worker;
    return a.pipeline + index * 64;
}

// One release per producer and stage, including idle lanes. Consumers
// need the entire set, so they can wait on a single counter per stage.
__aicore__ inline bool UsesCompletionCount(uint32_t section)
{
    return section == DZ_DONE || section == D_WGRAD_READY || section == WGRAD_READY || section == SHARED_VECTOR;
}

__aicore__ inline void FusedTrain::PublishFlag(uint32_t section, uint32_t e, uint32_t worker, uint32_t value)
{
    if constexpr (g_coreType == AIC) {
        SetFlag<HardEvent::FIX_S>(7);
        WaitFlag<HardEvent::FIX_S>(7);
    } else {
        SyncFunc<HardEvent::MTE3_S>();
    }
#ifdef DEEPEP_MEGAMOE_TIMER_DETAIL
    MegaMoeTrainTimerFlagScope publication(timer_, true, section, e, worker, value);
#endif
    if (UsesCompletionCount(section)) {
        // A fast dZ producer must not contribute to the activation count.
        const bool dz = section == SHARED_VECTOR && value == MegaMoeSharedBF16::kTokenDzReady;
        const uint32_t slot = dz ? MegaMoeSharedBF16::TokenDzSlot() : 0U;
        AscendC::DataSyncBarrier<AscendC::MemDsbT::ALL>();
        AscendC::AtomicAdd(reinterpret_cast<__gm__ int32_t*>(FlagAddress(section, e, slot)), int32_t(1));
        AscendC::DataSyncBarrier<AscendC::MemDsbT::ALL>();
    } else {
        DataSyncBarrier<MemDsbT::ALL>();
        WriteGmByPassDCache(reinterpret_cast<__gm__ int32_t*>(FlagAddress(section, e, worker)), int32_t(value));
        DataSyncBarrier<MemDsbT::ALL>();
    }
}

__aicore__ inline void FusedTrain::WaitFlagValue(uint32_t section, uint32_t e, uint32_t worker, uint32_t value)
{
    auto ptr = reinterpret_cast<__gm__ int32_t*>(FlagAddress(section, e, worker));
#ifdef DEEPEP_MEGAMOE_TIMER_DETAIL
    // Already-ready dependencies have zero blocking time and need no interval.
    if (ReadGmByPassDCache(ptr) >= int32_t(value)) {
        DataSyncBarrier<MemDsbT::ALL>();
        return;
    }
    MegaMoeTrainTimerFlagScope dependency(timer_, false, section, e, worker, value);
#endif
    while (ReadGmByPassDCache(ptr) < int32_t(value)) {
        const uint64_t begin = GetSystemCycle();
        while (GetSystemCycle() - begin < 64) {
        }
    }
    AscendC::DataSyncBarrier<AscendC::MemDsbT::ALL>();
}

__aicore__ inline void FusedTrain::WaitWorkers(uint32_t section, uint32_t e, uint32_t count, uint32_t value)
{
    if (UsesCompletionCount(section)) {
        WaitFlagValue(section, e, 0, count);
        return;
    }
    for (uint32_t worker = 0; worker < count; ++worker) {
        auto ptr = reinterpret_cast<__gm__ int32_t*>(FlagAddress(section, e, worker));
#ifdef DEEPEP_MEGAMOE_TIMER_DETAIL
        if (ReadGmByPassDCache(ptr) >= int32_t(value)) continue;
        MegaMoeTrainTimerFlagScope dependency(timer_, false, section, e, worker, value);
#endif
        while (ReadGmByPassDCache(ptr) < int32_t(value)) {
            const uint64_t begin = GetSystemCycle();
            while (GetSystemCycle() - begin < 64) {
            }
        }
    }
    AscendC::DataSyncBarrier<AscendC::MemDsbT::ALL>();
}

__aicore__ inline bool FusedTrain::PeerwiseSourceReady() const
{
#ifdef DEEPEP_MEGAMOE_UDMA
    const uint32_t stages = MegaMoeTransport::BackwardDispatch | MegaMoeTransport::BackwardRedispatch;
    return a.shared.f && HasSavedGateUp(a.saveMode) && a.replaySourceX && !a.dispatchBf16 &&
           (a.udmaStages & stages) == stages;
#else
    return false;
#endif
}

__aicore__ inline void FusedTrain::WaitReplaySource(uint32_t rank)
{
    if (rank == a.rank || !PeerwiseSourceReady()) return;
    auto& cached = sourceReady_[rank / 32];
    const uint32_t bit = 1U << (rank % 32);
    if (cached & bit) return;
    auto* signal = reinterpret_cast<__gm__ int32_t*>(Peer(a.rank, uint64_t(rank) * 64));
    while (ReadGmByPassDCache(signal) < int32_t(a.generation)) {
    }
    DataSyncBarrier<MemDsbT::ALL>();
    cached |= bit;
}

__aicore__ inline bool FusedTrain::UsesReplayRowReady(uint32_t expert) const
{
    return PeerwiseSourceReady() && (Rows(expert) + 255) / 256 <= 2 * VCores();
}

__aicore__ inline uint64_t FusedTrain::ReplayRowsReadyAddress(uint32_t expert, uint32_t group) const
{
    // Both counter bands are idle in saved-Gate/Up backward.
    return FlagAddress(group < VCores() ? G1_SEQUENCE : ACTIVATION_DONE, expert, group % VCores());
}

__aicore__ inline void FusedTrain::PublishReplayRows(uint32_t expert, uint32_t first, uint32_t count)
{
    if (!UsesReplayRowReady(expert)) return;
    while (count) {
        const uint32_t available = 256 - first % 256;
        const uint32_t rows = count < available ? count : available;
        auto* counter = reinterpret_cast<__gm__ int32_t*>(ReplayRowsReadyAddress(expert, first / 256));
        AscendC::DataSyncBarrier<AscendC::MemDsbT::ALL>();
        AscendC::AtomicAdd(counter, static_cast<int32_t>(rows));
        AscendC::DataSyncBarrier<AscendC::MemDsbT::ALL>();
        first += rows;
        count -= rows;
    }
}

__aicore__ inline void FusedTrain::WaitReplayRows(uint32_t expert, uint32_t group, uint32_t count)
{
    auto* counter = reinterpret_cast<__gm__ int32_t*>(ReplayRowsReadyAddress(expert, group));
    while (ReadGmByPassDCache(counter) < static_cast<int32_t>(count)) {
        const uint64_t begin = GetSystemCycle();
        while (GetSystemCycle() - begin < 64) {
        }
    }
    AscendC::DataSyncBarrier<AscendC::MemDsbT::ALL>();
}

// All Vector lanes finish publishing source dY/X and send their usual notifications.
// Only AIV1 subsequently reads peer payloads. An AIV0 may start local activation
// immediately after notifying, without participating in the AIV1 completion check.
__aicore__ inline void FusedTrain::SourceFenceForSharedReplay()
{
    MegaMoeTrainTimerWaitScope wait(timer_, MegaMoeTrainTimer::AIV_SYNC_WAIT);
    PipeBarrier<PIPE_ALL>();
    SyncAll<true>();
    for (uint32_t rank = VCore(); rank < a.world; rank += VCores()) {
        auto signal = reinterpret_cast<__gm__ int32_t*>(Peer(rank, uint64_t(a.rank) * 64));
        AscendC::DataSyncBarrier<AscendC::MemDsbT::ALL>();
        WriteGmByPassDCache(signal, int32_t(a.generation));
        AscendC::DataSyncBarrier<AscendC::MemDsbT::ALL>();
    }
    if (VCore() % 2 == 0 || PeerwiseSourceReady()) return;
    const uint32_t worker = VCore() / 2, workers = GetBlockNum();
    for (uint32_t rank = worker; rank < a.world; rank += workers) {
        auto signal = reinterpret_cast<__gm__ int32_t*>(Peer(a.rank, uint64_t(rank) * 64));
        while (ReadGmByPassDCache(signal) < int32_t(a.generation)) {
        }
    }
    AscendC::DataSyncBarrier<AscendC::MemDsbT::ALL>();
    PublishFlag(SOURCE_PEERS_READY, 0, worker, 1);
    WaitWorkers(SOURCE_PEERS_READY, 0, workers);
}

#include "stage/mega_moe_w8a8_dispatch_backward.hpp"

// In saved mode this cache line is free: the expert-complete flag is used only by recompute.
// A single aligned store publishes the peer-derived visit order to all three stages.
__aicore__ inline void FusedTrain::PrepareWavePlans()
{
    for (uint32_t e = VCore(); e < a.experts; e += VCores()) {
        const uint32_t m = Rows(e);
        if (!m) continue;
        const WavePlan geometry(m, a.ffn, GetBlockNum(), 0, 0);
        const uint32_t chunk = geometry.SelectChunkTiles(ExpertPeerEnds{*this, e}, a.world, 1, 0, a.ranksPerNode);
        const uint32_t selfBegin = SourceRow(e, a.rank);
        WriteGmByPassDCache(reinterpret_cast<__gm__ uint64_t*>(FlagAddress(DISPATCH_EXPERT_DONE, e, 0)),
                            (uint64_t(selfBegin) << 32) | chunk);
    }
    DataSyncBarrier<MemDsbT::ALL>();
}

__aicore__ inline FusedTrain::WavePlan FusedTrain::LoadWavePlan(uint32_t e, uint32_t rows,
                                                                uint32_t precedingTiles) const
{
    auto slot = reinterpret_cast<__gm__ uint64_t*>(FlagAddress(DISPATCH_EXPERT_DONE, e, 0));
    uint64_t value;
    do {
        value = ReadGmByPassDCache(slot);
    } while (!value);
    return WavePlan(rows, a.ffn, GetBlockNum(), static_cast<uint32_t>(value >> 32), precedingTiles,
                    static_cast<uint32_t>(value));
}

template <bool Dy, class Visit>
__aicore__ inline void FusedTrain::ForEachExpertPeerRange(uint32_t expert, uint32_t worker, uint32_t workers,
                                                          const Visit& visit) const
{
    const uint32_t parts = (workers + a.world - 1U) / a.world;
    const uint32_t rows = Rows(expert);
#ifdef DEEPEP_MEGAMOE_UDMA
    // Only complete teams can lend lanes. Keep self copies, custom QP plans and
    // the unsaved/recompute path on their original source ownership.
    const bool lend = HasSavedGateUp(a.saveMode) && !a.dispatchQpPlan &&
                      MegaMoeTransport::UseW8A8UdmaSchedule(a.udmaStages) &&
                      (a.udmaStages & (Dy ? MegaMoeTransport::BackwardDispatch :
                                          MegaMoeTransport::BackwardRedispatch)) &&
                      a.ranksPerNode && !(a.ranksPerNode % 8U) && !(a.world % 8U) &&
                      a.world * parts == workers;
#else
    constexpr bool lend = false;
#endif
    const uint32_t base = Begin(expert);
    const auto span = [&](uint32_t peer) __aicore__ {
        return MegaMoeImpl::FindReplayPeerSpan(rows, peer, a.world, [&](uint32_t index) __aicore__ {
            return uint32_t(I32(a.maps, uint64_t(base + index) * a.mapStride));
        });
    };
    for (uint32_t task = worker; task < a.world * parts; task += workers) {
        const uint32_t home = task / parts, member = task % parts;
        const auto primary = span(home);
        const uint32_t begin = primary.begin, end = primary.end;
        const uint32_t n = end - begin, mate = home ^ 4U;
        uint32_t extraSource = mate;
        uint32_t keep = end, extraEnd = 0, extraCount = 0;
        // Both sides decide from immutable source boundaries. A near-average
        // owner cannot be donor or helper, so it never searches for the mate.
        if (lend && home != a.rank && mate != a.rank &&
            (uint64_t(n) * a.world >= 2ULL * rows || 2ULL * n * a.world <= rows)) {
            const auto partner = span(mate);
            const uint32_t otherFirst = partner.begin, otherEnd = partner.end;
            const uint32_t other = otherEnd - otherFirst;
            const uint32_t hi = n > other ? n : other, lo = n > other ? other : n;
            // A second pair is useful only if the source still spans several GET windows.
            // For two lanes per owner toggle the low source bit as well to spread QP planes.
            constexpr uint32_t pairBit = 4U;
            const uint32_t next = (parts & 3U) == 2U ? 3U : 2U;
            const uint32_t third = home ^ next, fourth = third ^ pairBit;
            const uint32_t unit = 128U * parts;
            bool fourWay = false;
            if (third != a.rank && fourth != a.rank && rows >= 4U * unit &&
                (uint64_t(other) * a.world >= 2ULL * rows || 2ULL * other * a.world <= rows)) {
                const auto p2 = span(third), p3 = span(fourth);
                const uint32_t n2 = p2.end - p2.begin, n3 = p3.end - p3.begin;
                const bool firstPair = hi >= n2 && hi >= n3;
                const uint32_t donor = firstPair ? (n >= other ? home : mate) : (n2 >= n3 ? third : fourth);
                const uint32_t length = firstPair ? hi : (n2 >= n3 ? n2 : n3);
                const uint32_t otherHi = firstPair ? (n2 >= n3 ? n2 : n3) : hi;
                const uint32_t light = firstPair ? lo : (n2 < n3 ? n2 : n3);
                const uint32_t limit = otherHi > light ? otherHi : light;
                if (length >= 4U * unit && uint64_t(length) * a.world >= 4ULL * rows &&
                    2ULL * limit * a.world <= rows) {
                    const uint32_t chunk = (length + 4U * unit - 1U) / (4U * unit) * unit;
                    const uint32_t keepPair = length - (length - light) / (2U * unit) * unit;
                    // No new owner when the predicted maximum cannot fall.
                    if (chunk + limit < keepPair && 3U * chunk < length) {
                        fourWay = true;
                        if (home == donor) {
                            keep = begin + chunk;
                        } else {
                            const uint32_t first = firstPair ? otherFirst : (n2 >= n3 ? p2.begin : p3.begin);
                            const uint32_t pos = ((home ^ donor) >> 1U) * chunk;
                            extraSource = donor;
                            extraCount = length - pos < chunk ? length - pos : chunk;
                            extraEnd = first + pos + extraCount;
                        }
                    }
                }
            }
            if (!fourWay && uint64_t(hi) * a.world >= 2ULL * rows && 2ULL * lo * a.world <= rows) {
                // Align each member's donation to a complete remote GET prefix.
                const uint32_t give = (hi - lo) / (256U * parts) * (128U * parts);
                if (n > other) {
                    keep -= give;
                } else {
                    extraEnd = otherEnd;
                    extraCount = give;
                }
            }
        }
        // Primary first, including a possibly empty primary. Preload and
        // continuation enumerate the same disjoint intervals on the same QP.
        for (uint32_t piece = 0; piece < (extraCount ? 2U : 1U); ++piece) {
            const uint32_t source = piece ? extraSource : home;
            const uint32_t from = piece ? extraEnd - extraCount : begin;
            const uint32_t to = piece ? extraEnd : keep;
            uint32_t first, last;
            if constexpr (Dy) {
                const auto band = MegaMoeImpl::GetBalancedTokenRange(to - from, member, parts);
                first = from + band.start;
                last = first + band.count;
            } else {
                const uint32_t share = (to - from + parts - 1U) / parts;
                first = from + member * share;
                last = first + share < to ? first + share : to;
            }
            if (first < last) visit(source, first, last);
        }
    }
}

__aicore__ inline void FusedTrain::DispatchTiles()
{
    const uint32_t worker = VCore() / 2;
    const uint32_t workers = GetBlockNum();
    const uint32_t firstTask =
        MegaMoeTransport::W8A8GetSourceWorker(a, worker, workers, MegaMoeTransport::BackwardDispatch);
    uint32_t ping = 0;
    SyncFunc<HardEvent::MTE3_MTE2>();
    SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
    SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID1);
#ifdef DEEPEP_MEGAMOE_UDMA
    const auto qpPlan = a.dispatchQpPlan;
    const uint32_t lane = qpPlan ? uint32_t(I32(qpPlan, BackwardUdmaQueue())) : worker;
#endif
    uint32_t precedingTiles = 0;
    for (uint32_t e = 0; e < a.experts; ++e) {
        const uint32_t m = Rows(e);
        if (HasSavedGateUp(a.saveMode)) {
            if (!m) continue;
            const auto plan = LoadWavePlan(e, m, precedingTiles);
            const uint32_t base = Begin(e);
            const auto transfer = [&](uint32_t row, uint32_t first, uint32_t count, bool remote) __aicore__ {
                if (timer_) timer_->SetWave(plan.WaveId(row));
                MegaMoeTrainTimerPassiveScope timer(timer_, MegaMoeTrainTimer::AIV_BW_DISPATCH, e, first, count);
                DispatchDy(e, first, count, ping, remote);
                AscendC::DataSyncBarrier<AscendC::MemDsbT::ALL>();
                AscendC::AtomicAdd(
                    reinterpret_cast<__gm__ int32_t*>(FlagAddress(DISPATCH_ROW_READY, e, row / plan.tileM)),
                    static_cast<int32_t>(count));
                AscendC::DataSyncBarrier<AscendC::MemDsbT::ALL>();
            };
            const auto transferBand = [&](uint32_t row, uint32_t first, uint32_t count, uint32_t member,
                                          uint32_t owners) __aicore__ {
                const auto band = MegaMoeImpl::GetBalancedTokenRange(count, member, owners);
                if (!band.count) return;
                first += band.start;
                const uint32_t last = first + band.count - 1U;
                const bool remote = uint32_t(I32(a.maps, uint64_t(base + first) * a.mapStride)) != a.rank ||
                                    uint32_t(I32(a.maps, uint64_t(base + last) * a.mapStride)) != a.rank;
                transfer(row, first, band.count, remote);
            };
#ifdef DEEPEP_MEGAMOE_UDMA
            if (qpPlan) {
                const uint32_t nodeFirst = a.rank / a.ranksPerNode * a.ranksPerNode;
                const uint32_t localBegin = SourceRow(e, nodeFirst);
                const uint32_t localEnd = SourceRow(e, nodeFirst + a.ranksPerNode);
                plan.ForEach<true>(lane, [&](uint32_t row, uint32_t rows, uint32_t member, uint32_t owners) __aicore__ {
                    const uint32_t teamFirst = lane - member;
                    const uint32_t prefix = uint32_t(I32(qpPlan, workers + teamFirst));
                    const uint32_t before = uint32_t(I32(qpPlan, workers + lane)) - prefix;
                    const uint32_t after = uint32_t(I32(qpPlan, workers + lane + 1U)) - prefix;
                    const uint32_t total = uint32_t(I32(qpPlan, workers + teamFirst + owners)) - prefix;
                    const auto transferRemote = [&](uint32_t first, uint32_t count) __aicore__ {
                        const uint32_t from = count * before / total;
                        const uint32_t to = count * after / total;
                        if (to > from) transfer(row, first + from, to - from, true);
                    };
                    const uint32_t end = row + rows;
                    if (localBegin == localEnd || end <= localBegin || row >= localEnd) {
                        transferRemote(row, rows);
                        return;
                    }
                    const uint32_t localFirst = row > localBegin ? row : localBegin;
                    const uint32_t localLast = end < localEnd ? end : localEnd;
                    transferRemote(row, localFirst - row);
                    transferBand(row, localFirst, localLast - localFirst, member, owners);
                    transferRemote(localLast, end - localLast);
                });
            } else if (a.ranksPerNode && a.world > a.ranksPerNode && workers >= a.world && !a.dispatchBf16 &&
                       (a.udmaStages & MegaMoeTransport::BackwardDispatch) &&
                       MegaMoeTransport::UseW8A8UdmaSchedule(a.udmaStages)) {
                // Keep the physical QP and ready counter. DispatchDy splits
                // mixed-source windows into peer runs before issuing GETs.
                plan.ForEachDyStripe(base, firstTask, workers, [&](uint32_t row, uint32_t first, uint32_t count) __aicore__ {
                    transferBand(row, first, count, 0U, 1U);
                });
            } else
#endif
            if (a.world <= workers) {
                ForEachExpertPeerRange<true>(e, firstTask, workers,
                    [&](uint32_t source, uint32_t first, uint32_t last) __aicore__ {
                    const uint32_t firstTile = first / plan.tileM, lastTile = (last - 1U) / plan.tileM;
                    // A single-tile span skips the plan walk but shares the same inlined dY transfer.
                    const bool single = firstTile == lastTile;
                    const uint32_t visits = single ? 1U : plan.tiles;
                    for (uint32_t visit = 0; visit < visits; ++visit) {
                        uint32_t tile = firstTile;
                        if (!single) {
                            tile = (plan.pivot + plan.TileOffset(visit)) % plan.tiles;
                            if (tile < firstTile || tile > lastTile) continue;
                        }
                        const uint32_t row = tile * plan.tileM;
                        const uint32_t from = row > first ? row : first;
                        const uint32_t to = last - row < plan.tileM ? last : row + plan.tileM;
                        transfer(row, from, to - from, source != a.rank);
                    }
                });
            } else {
                // At large EP a lane owns parts of several peers. Move the
                // whole logical lane, preserving team size and M256 counters.
                plan.ForEach(firstTask, [&](uint32_t row, uint32_t rows, uint32_t member, uint32_t owners) __aicore__ {
                    transferBand(row, row, rows, member, owners);
                });
            }
            if (timer_) timer_->SetWave(-1);
            precedingTiles += plan.tiles;
        } else {
            MegaMoeTrainTimerPassiveScope timer(timer_, MegaMoeTrainTimer::AIV_BW_DISPATCH, e, 0, m);
            ForEachExpertPeerRange(e, firstTask, workers, [&](uint32_t source, uint32_t first, uint32_t last) __aicore__ {
                DispatchDy(e, first, last - first, ping, source != a.rank);
            });
            PublishFlag(DISPATCH_EXPERT_DONE, e, worker, 1);
        }
    }
    WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
    WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID1);
}

__aicore__ inline void FusedTrain::ReplayBeforeDispatch()
{
    const uint32_t worker = VCore() / 2, workers = GetBlockNum();
    for (uint32_t e = 0; e < a.experts; ++e) {
        const uint32_t rows = Rows(e);
        if (rows) {
            MegaMoeTrainTimerPassiveScope timer(timer_, MegaMoeTrainTimer::AIV_BW_DISPATCH, e, 0, rows, UINT32_MAX, 256,
                                                256, 0, 0, 0x2000);
            ReplaySourceRows(worker, workers, e, true);
        }
        // Each producer advances through experts, including those with no rows.
        PublishFlag(REPLAY_READY, 0, worker, e + 1);
    }
    WaitWorkers(REPLAY_READY, 0, workers, a.experts);
}

template <class BLayout>
__aicore__ inline void FusedTrain::RecomputeGateUp(KernelGemmFor<BLayout>& gemm, bool waitForReplay)
{
    constexpr bool rowMajor = std::is_same_v<BLayout, Row>;
    const uint32_t weightPitch = rowMajor ? 2U * a.ffn : a.ffn;
    const uint32_t dataPitch = a.replayRowBytes ? a.replayRowBytes : a.hidden;
    const uint32_t scalePitch = a.replayRowBytes ? a.replayRowBytes : a.hidden / 32U;
    for (uint32_t e = 0; e < a.experts; ++e) {
        const uint32_t start = Begin(e), m = Rows(e);
        Scheduler scheduler(Catlass::GemmCoord{m, a.ffn, a.hidden}, Catlass::MatrixCoord{256U, 256U});
        const uint32_t jobs = scheduler.GetCoreLoops();
        if (GetBlockIdx() >= jobs) continue;
        if (waitForReplay) WaitWorkers(REPLAY_READY, 0, GetBlockNum(), e + 1);
        uint32_t sequence = 0;
        MegaMoeTrainTimerPassiveScope timer(timer_, MegaMoeTrainTimer::AIC_BW_RECOMPUTE, e, 0, m);
        for (uint32_t job = GetBlockIdx(); job < jobs; job += GetBlockNum()) {
            const auto coord = scheduler.GetBlockCoord(job);

            for (uint32_t half = 0; half < 2; ++half) {
                const uint64_t expertBase = uint64_t(e) * 2U * a.ffn * a.hidden;
                const uint64_t side = uint64_t(half) * a.ffn;
                const uint64_t dataOffset = expertBase + side * (rowMajor ? 1U : a.hidden);
                const uint64_t scaleOffset = expertBase / 32U + side * (rowMajor ? 2U : a.hidden / 32U);
                gemm.Run(MakeReceivedParams<BLayout>(
                             Addr(a.xq + uint64_t(start) * dataPitch), Addr(a.w1 + dataOffset),
                             Addr(a.sx + uint64_t(start) * scalePitch), Addr(a.s1 + scaleOffset),
                             Addr((half ? a.up : a.gate) + uint64_t(start) * a.ffn * 2), m, a.ffn, a.hidden,
                             a.replayRowBytes, weightPitch),
                         job, coord.m(), coord.n());
            }
            PublishFlag(G1_SEQUENCE, e, GetBlockIdx(), ++sequence);
        }
    }
}

__aicore__ inline void FusedTrain::ComputeOutputExpert(uint32_t e, bool dzChecked)
{
    if (!dzChecked) WaitWorkers(DZ_DONE, e, VCores());
    const uint32_t m = Rows(e), start = Begin(e), k = 2 * a.ffn;
    MegaMoeTrainTimerPassiveScope timer(timer_, MegaMoeTrainTimer::AIC_BW_DX, e, 0, m);
    const uint64_t qa = a.dzq + uint64_t(start) * k;
    const uint64_t sa = a.sz + uint64_t(start) * (k / 32);
    const uint64_t qb = a.w1b + uint64_t(e) * a.hidden * k;
    const uint64_t sb = a.s1b + uint64_t(e) * a.hidden * (k / 32);
    const auto params = MakeParams(Addr(qa), Addr(qb), Addr(sa), Addr(sb),
                                   Addr(a.packedY + uint64_t(start) * a.hidden * 2), m, a.hidden, k);
    Scheduler scheduler(params.problemShape, Catlass::MatrixCoord{256U, 256U});
    const uint32_t totalJobs = scheduler.GetCoreLoops();
    uint32_t pendTiles[8];
    uint32_t pendCnt = 0;
    const uint32_t dxBatch = Total() > 8192U ? 8U : 4U;
    const bool rowFirst = e == hotExpert_;
    const uint32_t workers = GetBlockNum();
    const uint32_t mTiles = m / 256U;
    // On a complete, single-batch grid, enumerate M first so a Cube
    // stays on one row. Each column sweep advances N by workers / mTiles.
    // Preserve the hot expert's dY retirement and all partial grids.
    const bool grouped = !rowFirst && mTiles && ((m | a.hidden) & 255U) == 0U &&
                         totalJobs >= 2U * workers && totalJobs <= dxBatch * workers &&
                         workers % mTiles == 0U && totalJobs % workers == 0U;
    const uint32_t firstDxJob = DxStart(e);
    const uint32_t stripeM = grouped ? firstDxJob % mTiles : 0U;
    uint32_t stripeN = grouped ? firstDxJob / mTiles : 0U;
    const uint32_t stepN = grouped ? workers / mTiles : 0U;
    const auto flushDx = [&]() __aicore__ {
        if (!pendCnt) return;
        SetFlag<HardEvent::FIX_S>(7);
        WaitFlag<HardEvent::FIX_S>(7);
        // All columns of this Cube's row are visible after the same FIX
        // fence. Preserve the consumer's count in units of N tiles.
        const uint32_t count = grouped ? pendCnt : 1U;
        for (uint32_t i = 0; i < pendCnt; i += count) {
            auto* counters = reinterpret_cast<__gm__ int32_t*>(FlagAddress(DISPATCH_ROW_READY, e, pendTiles[i]));
            AscendC::DataSyncBarrier<AscendC::MemDsbT::ALL>();
            AscendC::AtomicAdd(counters + 1, static_cast<int32_t>(count));
            AscendC::DataSyncBarrier<AscendC::MemDsbT::ALL>();
        }
        pendCnt = 0;
    };
    // Combine requires all N tiles of the oldest M group. Avoid waiting for
    // the last column sweep of a tall expert before sending its first group.
    bool pendingDy = rowFirst;
    const uint32_t columns = (a.hidden + 255U) / 256U;
    for (uint32_t job = firstDxJob; job < totalJobs; job += workers) {
        const uint32_t nextJob = job + workers;
        const uint32_t tileM = grouped ? stripeM : (rowFirst ? job / columns : 0xffffffffU);
        const uint32_t tileN = grouped ? stripeN : (rowFirst ? job % columns : 0U);
        // Retire all readers before the first write touching the shifted dY.
        if (pendingDy && tileM >= freeDxTiles_) {
            WaitWorkers(D_WGRAD_READY, e, GetBlockNum());
            pendingDy = false;
        }
        cubeGemm->Run(params, job, tileM, tileN, 0xffffffffU, false, false, true);
        if (nextJob < totalJobs) {
            stripeN += stepN;
            cubeGemm->PrefetchNext(params, nextJob, grouped ? stripeM : (rowFirst ? nextJob / columns : 0xffffffffU),
                                   grouped ? stripeN : (rowFirst ? nextJob % columns : 0U), false, true, true);
        }
        pendTiles[pendCnt++] = grouped || rowFirst ? tileM : scheduler.GetBlockCoord(job).m();
        if (pendCnt >= dxBatch) flushDx();
    }
    flushDx();
    if (pendingDy) WaitWorkers(D_WGRAD_READY, e, GetBlockNum());
}

__aicore__ inline bool FusedTrain::SendNextDxRowGroup(uint32_t& expert, uint32_t& sequence, bool wait,
                                                        DpDuringDxDrain* dp)
{
    const uint32_t worker = VCore() / 2;
    while (expert < a.experts) {
        const uint32_t m = Rows(expert);
        if (sequence * 256U >= m) {
            ++expert;
            sequence = 0;
            continue;
        }
        uint32_t tile = sequence;
#ifdef DEEPEP_MEGAMOE_UDMA
        // Each source peer owns a sorted interval of expert rows. Stagger the
        // first tile across ranks and interleave opposite halves of that list.
        // The hot-expert prefix must still drain in its original ready order.
        if ((a.udmaStages & MegaMoeTransport::BackwardCombine) && expert != hotExpert_ && m > 256U) {
            const uint32_t tiles = (m + 255U) / 256U;
            const uint32_t offset = sequence / 2U + (sequence & 1U) * ((tiles + 1U) / 2U);
            tile = offset + a.rank % tiles;
            if (tile >= tiles) tile -= tiles;
        }
#endif
        const uint32_t row = tile * 256U;
        const uint32_t rows = m - row < 256 ? m - row : 256;
#if defined(DEEPEP_MEGAMOE_UDMA) && defined(__DAV_C310_VEC__)
        // The rotated tile order is identical across workers. Keep its canonical row/ready index.
        const bool pairDx = (a.udmaStages & MegaMoeTransport::BackwardCombine) &&
                            MegaMoeTransport::UseW8A8UdmaTuning(a.udmaStages) && GetBlockNum() == 32U &&
                            rows == 256U && 16U < shm::UDMA_SQ_BASKBLK_CNT;
#else
        constexpr bool pairDx = false;
#endif
        const uint32_t team = (sequence + expert + a.rank) & 1U;
        const auto band = pairDx
            ? MegaMoeImpl::GetBalancedTokenRange(rows, worker / 16U == team ? worker % 16U : 16U, 16U)
            : MegaMoeImpl::GetBalancedTokenRange(rows, worker, GetBlockNum());
        if (band.count) {
            auto* counters = reinterpret_cast<__gm__ int32_t*>(FlagAddress(DISPATCH_ROW_READY, expert, tile));
            const int32_t columns = (a.hidden + 255) / 256;
            while (ReadGmByPassDCache(counters + 1) < columns) {
                if (!wait) return false;
                if (!dp || expert != dp->lastExpert || sequence != 0U || dp->nextRow >= dp->rows) continue;
                // DZ_DONE for the final expert proves all dP products are available.
                if (dp->readyProducers != VCores() &&
                    ReadGmByPassDCache(reinterpret_cast<__gm__ int32_t*>(
                        FlagAddress(DZ_DONE, a.experts - 1U, 0))) >= static_cast<int32_t>(VCores())) {
                    AscendC::DataSyncBarrier<AscendC::MemDsbT::ALL>();
                    dp->readyProducers = VCores();
                }
                if (dp->readyProducers != VCores()) continue;
                if (ReadGmByPassDCache(counters + 1) >= columns) break;
#ifdef DEEPEP_MEGAMOE_UDMA
                RetireDxPut();
#endif
                PipeBarrier<PIPE_ALL>();
                {
                    // Check the original dX ready flag between unchanged dP batches.
                    MegaMoeTrainTimerPassiveScope assist(timer_, MegaMoeTrainTimer::AIV_BW_DP_SEND,
                                                         expert, dp->nextRow, 1U, UINT32_MAX,
                                                         1U, 1U, 0U, 0U, 0x4401);
                    ComputeDp(worker, GetBlockNum(), &dp->nextRow, dp->rows, UINT32_MAX,
                              counters + 1, columns);
                }
                PipeBarrier<PIPE_ALL>();
            }
            AscendC::DataSyncBarrier<AscendC::MemDsbT::ALL>();
            SendDxRows(expert, row + band.start, band.count);
        }
        ++sequence;
        return true;
    }
    return false;
}

__aicore__ inline Gemm::Params FusedTrain::MakeDw2Params(uint32_t e, uint32_t k) const
{
    const uint32_t before = PadBegin(e);
    return MakeParams(Addr(a.dt + uint64_t(before) * a.hidden), Addr(a.bt + uint64_t(before) * a.ffn),
                      Addr(a.sdt + uint64_t(before / 32) * a.hidden), Addr(a.sbt + uint64_t(before / 32) * a.ffn),
                      Addr(a.dw2 + uint64_t(e) * a.hidden * a.ffn * WeightGradBytes()), a.hidden, a.ffn, k, TokenPitch(e));
}

__aicore__ inline bool FusedTrain::CanBorrowDw2(uint32_t currentExpert)
{
    // The token-axis dY and Hp planes are immutable after every producer publishes.
    // This Cube owns the same output tiles when it resumes dW2 in the normal phase.
    const uint32_t jobs = ((a.hidden + 255) / 256) * ((a.ffn + 255) / 256);
    const uint32_t workers = GetBlockNum();
    while (dw2Donor_ < currentExpert) {
        if (dw2Job_ < jobs) {
            const uint32_t dependencies = workers + (WaitDzAtCube(dw2Donor_) ? VCores() : 0U);
            while (dw2Producers_ < dependencies) {
                const bool needDz = dw2Producers_ >= workers;
                auto ready = reinterpret_cast<__gm__ int32_t*>(
                    FlagAddress(needDz ? DZ_DONE : D_WGRAD_READY, dw2Donor_, 0));
                if (ReadGmByPassDCache(ready) < static_cast<int32_t>(needDz ? VCores() : workers)) return false;
                AscendC::DataSyncBarrier<AscendC::MemDsbT::ALL>();
                dw2Producers_ = needDz ? dependencies : workers;
            }
            if (Rows(dw2Donor_)) return true;
        }
        ++dw2Donor_;
        dw2Job_ = Dw2Start(dw2Donor_);
        dw2Producers_ = 0;
    }
    return false;
}

__aicore__ inline void FusedTrain::WaitDhpInput(uint32_t e, uint32_t row, uint32_t rows)
{
    auto ready = reinterpret_cast<__gm__ int32_t*>(FlagAddress(DISPATCH_ROW_READY, e, row / WavePlan::tileM));
    for (;;) {
        {
            MegaMoeTrainTimerPassiveScope wait(timer_, MegaMoeTrainTimer::AIC_BW_DHP_WAIT, e, row, rows);
            for (;;) {
                if (ReadGmByPassDCache(ready) >= static_cast<int32_t>(rows)) {
                    AscendC::DataSyncBarrier<AscendC::MemDsbT::ALL>();
                    return;
                }
                if (CanBorrowDw2(e)) break;
                const uint64_t start = GetSystemCycle();
                while (GetSystemCycle() - start < 64) {
                }
            }
        }
        // The final rows may have arrived while checking the dW2 donor.
        if (ReadGmByPassDCache(ready) >= static_cast<int32_t>(rows)) {
            AscendC::DataSyncBarrier<AscendC::MemDsbT::ALL>();
            return;
        }
        const uint32_t k = (Rows(dw2Donor_) + 63) / 64 * 64;
        const auto params = MakeDw2Params(dw2Donor_, k);
        Scheduler scheduler(params.problemShape, Catlass::MatrixCoord{256U, 256U});
        const auto coord = WeightBlockCoord(params.problemShape, dw2Job_), shape = scheduler.GetActualBlockShape(coord);
        MegaMoeTrainTimerPassiveScope tile(timer_, MegaMoeTrainTimer::AIC_BW_DW2, dw2Donor_, coord.m() * 256, shape.m(),
                                           coord.n() * 256, 256, 256, k, shape.n());
        cubeGemm->RunWeightTile(params, dw2Job_, a.transposeWeightGrad, a.fp32WeightGrad);
        dw2Job_ += GetBlockNum();
    }
}

__aicore__ inline void FusedTrain::ComputeDBTiles()
{
    const uint32_t workers = GetBlockNum();
    dw2Job_ = dwTailSpan_ ? WeightTailStart(0U, false) : GetBlockIdx();
    uint32_t precedingTiles = 0;
    // Keep at most one outstanding dHp publication per AIC. FIX_S 6
    // covers the previous store only, so the next GEMM may run first.
    uint32_t pendingExpert = 0, pendingSequence = 0;
    bool firstTile = true;
    auto retireDhp = [&]() __aicore__ {
        if (pendingSequence == 0) return;
        WaitFlag<HardEvent::FIX_S>(6);
        DataSyncBarrier<MemDsbT::ALL>();
#ifdef DEEPEP_MEGAMOE_TIMER_DETAIL
        MegaMoeTrainTimerFlagScope publication(timer_, true, DB_SEQUENCE, pendingExpert, GetBlockIdx(), pendingSequence);
#endif
        auto dst = reinterpret_cast<__gm__ int32_t*>(FlagAddress(DB_SEQUENCE, pendingExpert, GetBlockIdx()));
        AscendC::DataSyncBarrier<AscendC::MemDsbT::ALL>();
        WriteGmByPassDCache(dst, int32_t(pendingSequence));
        DataSyncBarrier<MemDsbT::ALL>();
        pendingSequence = 0;
    };
    for (uint32_t e = 0; e < a.experts; ++e) {
        const uint32_t m = Rows(e);
        if (!m) continue;
        const auto params = MakeReceivedParams(
            Addr(DqData(e)), Addr(a.w2b + uint64_t(e) * a.ffn * a.hidden), Addr(DqScale(e)),
            Addr(a.s2b + uint64_t(e) * a.ffn * (a.hidden / 32)),
            Addr(a.db + uint64_t(Begin(e)) * a.ffn * 2), m, a.ffn, a.hidden, a.dyRowBytes);
        uint32_t sequence = 0;
        if (HasSavedGateUp(a.saveMode)) {
            const auto plan = LoadWavePlan(e, m, precedingTiles);
            const uint32_t cols = (a.ffn + 255) / 256;
            const uint32_t start = uint64_t(precedingTiles) * cols % workers;
            plan.ForEachDhpRowWithNext(
                GetBlockIdx(), cols, start,
                [&](uint32_t row, uint32_t rows, uint32_t firstCol, uint32_t, bool hasNext, uint32_t nextRow,
                    uint32_t nextCol) __aicore__ {
                    if (timer_) timer_->SetWave(plan.WaveId(row));
                    cubeGemm->PrefetchNext(params, 0, row / plan.tileM, firstCol, false, true);
                    // Never withhold a gradient dependency while waiting for dY or borrowing dW2.
                    auto input = reinterpret_cast<__gm__ int32_t*>(FlagAddress(DISPATCH_ROW_READY, e, row / WavePlan::tileM));
                    if (ReadGmByPassDCache(input) >= static_cast<int32_t>(rows)) {
                        AscendC::DataSyncBarrier<AscendC::MemDsbT::ALL>();
                    } else {
                        retireDhp();
                        WaitDhpInput(e, row, rows);
                    }
                    MegaMoeTrainTimerPassiveScope timer(timer_, MegaMoeTrainTimer::AIC_BW_DHP, e, row, rows,
                                                        firstCol * 256);
                    for (uint32_t n = firstCol; n < cols; n += workers) {
                        cubeGemm->Run(params, 0, row / plan.tileM, n, 0xffffffffU, false, false, true);
                        if (n + workers < cols) {
                            cubeGemm->PrefetchNext(params, 0, row / plan.tileM, n + workers, false, true, true);
                        } else if (hasNext) {
                            const uint32_t nextRows = m - nextRow < plan.tileM ? m - nextRow : plan.tileM;
                            const bool nextReady =
                                ReadGmByPassDCache(reinterpret_cast<__gm__ int32_t*>(
                                    FlagAddress(DISPATCH_ROW_READY, e, nextRow / WavePlan::tileM))) >=
                                static_cast<int32_t>(nextRows);
                            if (nextReady) AscendC::DataSyncBarrier<AscendC::MemDsbT::ALL>();
                            cubeGemm->PrefetchNext(params, 0, nextRow / plan.tileM, nextCol, false, true, nextReady);
                        }
                        ++sequence;
                        retireDhp();
                        if (firstTile) {
                            PublishFlag(DB_SEQUENCE, e, GetBlockIdx(), sequence);
                            firstTile = false;
                        } else {
                            SetFlag<HardEvent::FIX_S>(6);
                            pendingExpert = e;
                            pendingSequence = sequence;
                        }
                    }
                });
            // Retire any pending DB_SEQUENCE before crossing an expert boundary so
            // no prior-expert publication can remain deferred across LoadWavePlan
            // or zero-tile experts.
            retireDhp();
            if (timer_) timer_->SetWave(-1);
            precedingTiles += plan.tiles;
        } else {
            {
                MegaMoeTrainTimerPassiveScope wait(timer_, MegaMoeTrainTimer::AIC_BW_DHP_WAIT, e, 0, m);
                WaitWorkers(DISPATCH_EXPERT_DONE, e, workers);
            }
            Scheduler scheduler(params.problemShape, Catlass::MatrixCoord{256U, 256U});
            const uint32_t jobs = scheduler.GetCoreLoops();
            MegaMoeTrainTimerPassiveScope timer(timer_, MegaMoeTrainTimer::AIC_BW_DHP, e, 0,
                                                GetBlockIdx() < jobs ? m : 0);
            for (uint32_t job = GetBlockIdx(); job < jobs; job += workers) {
                cubeGemm->Run(params, job);
                PublishFlag(DB_SEQUENCE, e, GetBlockIdx(), ++sequence);
            }
        }
    }
    retireDhp();
}

__aicore__ inline void FusedTrain::ConsumeGradientTile(uint32_t e, uint32_t row, uint32_t rows, uint32_t col,
                                                       uint32_t columns)
{
    if (!rows) return;
    MegaMoeTrainTimerPassiveScope timer(timer_, MegaMoeTrainTimer::AIV_BW_SWIGLU_GRAD, e, row, rows, col, 128);
    // A full dZ tile has a fixed UB footprint, independent of hidden width and batch size.
    const bool streamQuant = rows == 128U && columns == 256U;
    GradientTile(e, row, col, rows, columns, streamQuant);
    // Feature stores read only the two quant slots. Both BF16 inputs in [0, 128 KiB)
    // and the transpose scratch above the slots remain available for token quantization.
    // Final MTE3_S below retires both feature and token stores before DzStripeReady/DZ_DONE.
    LocalTensor<bfloat16_t> dGate{TPosition::VECIN, 0, 32768};
    LocalTensor<bfloat16_t> dUp{TPosition::VECIN, 65536, 32768};
    if (streamQuant) {
        // Continue the feature-axis ping-pong. Each band waits for only its own
        // slot. Two bands per side leave both events set for the next side.
        TokenQuantUb<128>(dGate, 256U, a.zt, a.szt, 2 * a.ffn, e, row, col, 128U, 256U);
        TokenQuantUb<128>(dUp, 256U, a.zt, a.szt, 2 * a.ffn, e, row, col + a.ffn, 128U, 256U);
        WaitFlag<HardEvent::MTE3_V>(EVENT_ID4);
        WaitFlag<HardEvent::MTE3_V>(EVENT_ID5);
    } else {
        TokenQuantUb<64>(dGate, columns, a.zt, a.szt, 2 * a.ffn, e, row, col, rows, columns);
        TokenQuantUb<64>(dUp, columns, a.zt, a.szt, 2 * a.ffn, e, row, col + a.ffn, rows, columns);
    }
    SyncFunc<HardEvent::MTE3_S>();
    if (DzStripes()) {
        AscendC::DataSyncBarrier<AscendC::MemDsbT::ALL>();
        AscendC::AtomicAdd(DzStripeReady(e, col / 256), static_cast<int32_t>(rows));
        AscendC::DataSyncBarrier<AscendC::MemDsbT::ALL>();
    }
}

__aicore__ inline void FusedTrain::ConsumeGradientTiles(uint32_t& combineExpert, uint32_t& combineSequence,
                                                        bool replayPerExpert)
{
    const uint32_t worker = VCore() / 2, sub = VCore() % 2, workers = GetBlockNum();
    uint32_t precedingTiles = 0;
    // Replay owns the H-axis X rows until dW1. Quantize a short prefix
    // immediately for early dW1 tiles, then prioritize dZ and dY for dX/dW2.
    const bool perSourceX = replayPerExpert && PeerwiseSourceReady() && !a.tokenXProvided;
    // The hot dX path defers a part of its weight work. Prepare the
    // remaining experts' replayed X while this longer dependency is live.
    const uint32_t earlyX = perSourceX && hotExpert_ == UINT32_MAX ? 4U : a.experts;
    uint32_t nextX = 0U;
    ReplayWindow prefetched;
#ifdef DEEPEP_MEGAMOE_UDMA
    const bool primeExpert =
        sub && replayPerExpert && !a.dispatchBf16 && (a.udmaStages & MegaMoeTransport::BackwardRedispatch);
#endif
    for (uint32_t e = 0; e < a.experts; ++e) {
        const uint32_t m = Rows(e);
        uint32_t sequence = 0;
        ReplayWindow window = prefetched;
        prefetched = {};
#ifdef DEEPEP_MEGAMOE_UDMA
        const bool early = primeExpert && m;
#else
        constexpr bool early = false;
#endif
        const auto publishReplay = [&](uint32_t expert, uint32_t rows) __aicore__ {
            MegaMoeTrainTimerPassiveScope ready(early ? timer_ : nullptr, MegaMoeTrainTimer::AIV_BW_DISPATCH, expert, 0, rows,
                                                UINT32_MAX, 256, 256, 0, 0, 0x2052);
            PublishFlag(REPLAY_READY, 0, worker, expert + 1);
        };
#ifdef DEEPEP_MEGAMOE_UDMA
        const auto finishReplay = [&](uint32_t expert, ReplayWindow& read) __aicore__ {
            {
                MegaMoeTrainTimerPassiveScope retire(timer_, MegaMoeTrainTimer::AIV_BW_DISPATCH, expert, read.first,
                                                      read.end - read.first, UINT32_MAX, 256, 256, 0, 0, 0x2051,
                                                      read.source);
                aclshmemx_udma_qp_quiet(read.source, BackwardUdmaQueue());
            }
            read.pending = false;
            PublishReplayRows(expert, read.first, read.end - read.first);
            if (!read.more) publishReplay(expert, Rows(expert));
        };
        const auto finishWindow = [&]() __aicore__ {
            finishReplay(e, window);
            // Preserve sends normally checked after each replay batch, once its GET no longer owns the QP.
            for (uint32_t i = 0; i < window.deferredDxChecks && combineExpert < e; ++i) {
                if (!SendNextDxRowGroup(combineExpert, combineSequence, false)) break;
            }
        };
        if (early && !window.started) {
            ReplaySourceRows<true>(worker, workers, e, true, &combineExpert, &combineSequence, &window);
            if (!window.pending && !window.more) publishReplay(e, m);
        }
#endif
        // When each source supplies more than one route per token on average,
        // AIV1 can still be fetching dY when E0 starts. AIV0 can consume both
        // aligned halves, leaving AIV1 free to start X replay. Bound the extra
        // work on AIV0 to four tiles per worker before it prepares dY and X.
        const bool helpFirst = e == 0U && replayPerExpert && PeerwiseSourceReady() &&
                               MegaMoeTransport::IsSmallLocalW8A8Group(a.world, a.ranksPerNode) && a.topk > a.world;
        const auto consume = [&](uint32_t row, uint32_t extent, uint32_t col, uint32_t columns) __aicore__ {
            ++sequence;
#ifdef DEEPEP_MEGAMOE_UDMA
            const bool overlapNext = prefetched.pending;
            const bool ready = window.pending && ReadGmByPassDCache(reinterpret_cast<__gm__ int32_t*>(
                                   FlagAddress(DB_SEQUENCE, e, worker))) >= static_cast<int32_t>(sequence);
            if (window.pending && !ready) finishWindow();
#else
            constexpr bool ready = false;
#endif
            const bool paired = helpFirst && sequence <= 4U;
            const uint32_t first = paired ? sub * 2U : sub;
            const uint32_t end = paired ? 2U : sub + 1U;
            if (!ready) {
                WaitFlagValue(DB_SEQUENCE, e, worker, sequence);
            } else if (first < end && first * 128U < extent) {
                // The replay probe bypassed WaitFlagValue. Only a live half consumes dB.
                DataSyncBarrier<MemDsbT::ALL>();
            }
            for (uint32_t halfIdx = first; halfIdx < end; ++halfIdx) {
                const uint32_t offset = halfIdx * 128U;
                const uint32_t remaining = extent > offset ? extent - offset : 0U;
                ConsumeGradientTile(e, row + offset, remaining < 128U ? remaining : 128U, col, columns);
            }
#ifdef DEEPEP_MEGAMOE_UDMA
            if (window.pending) finishWindow();
            if (overlapNext) finishReplay(e + 1, prefetched);
            // X for the following expert has separate canonical GM rows. One
            // replay window can remain outstanding while this lane computes.
            if (early && !window.more && !prefetched.started && e + 1 < a.experts &&
                PeerwiseSourceReady() && Rows(e + 1)) {
                prefetched.started = true;
                ReplaySourceRows<true>(worker, workers, e + 1, true, nullptr, nullptr, &prefetched);
                if (!prefetched.pending && !prefetched.more) publishReplay(e + 1, Rows(e + 1));
            }
#endif
        };
        if (HasSavedGateUp(a.saveMode) && m) {
            const auto plan = LoadWavePlan(e, m, precedingTiles);
            const uint32_t cols = (a.ffn + 255) / 256;
            plan.ForEachDhpRow(worker, cols, uint64_t(precedingTiles) * cols % workers,
                               [&](uint32_t row, uint32_t extent, uint32_t firstCol, uint32_t) __aicore__ {
                                   if (timer_) timer_->SetWave(plan.WaveId(row));
                                   for (uint32_t n = firstCol; n < cols; n += workers) {
                                       const uint32_t width = a.ffn - n * 256;
                                       consume(row, extent, n * 256, width < 256 ? width : 256);
                                   }
                                   if (sub && combineExpert < e && OwnsDxCombine()) {
                                       if (timer_) timer_->SetWave(-1);
                                       SendNextDxRowGroup(combineExpert, combineSequence, false);
                                   }
                               });
            if (timer_) timer_->SetWave(-1);
            precedingTiles += plan.tiles;
        } else if (m) {
            Scheduler scheduler(Catlass::GemmCoord{m, a.ffn, a.hidden}, Catlass::MatrixCoord{256U, 256U});
            for (uint32_t job = worker; job < scheduler.GetCoreLoops(); job += workers) {
                const auto c = scheduler.GetBlockCoord(job), shape = scheduler.GetActualBlockShape(c);
                consume(c.m() * 256, shape.m(), c.n() * 256, shape.n());
            }
        }
        PublishFlag(DZ_DONE, e, VCore(), 1);
        // SwiGLUGrad reads the saved activation and p. Only token-axis X
        // quantization needs the incoming BF16 rows from every replay producer.
        // During per-expert replay AIV1 fetches X, so AIV0 prepares dY. Otherwise AIV1 prepares dY.
        if (replayPerExpert ? sub == 0U : sub == 1U) PrepareDExpert(e);
        if (sub == 0) {
            // Prioritize an expert prefix. X and its scales have independent
            // GM storage through dW1. Drain the rest in order before dP.
            if (e < earlyX || e + 1U == a.experts) {
                for (; nextX <= e; ++nextX) {
                    if (replayPerExpert && !UsesReplayRowReady(nextX))
                        WaitWorkers(REPLAY_READY, 0, workers, nextX + 1U);
                    PrepareXExpert(nextX);
                }
            }
        } else if (replayPerExpert) {
#ifdef DEEPEP_MEGAMOE_UDMA
            if (window.pending) finishWindow();  // No gradient tile on this lane.
#endif
            if (m && (!early || window.more)) {
                MegaMoeTrainTimerPassiveScope replay(timer_, MegaMoeTrainTimer::AIV_BW_DISPATCH, e, 0, m,
                                                     UINT32_MAX, 256, 256, 0, 0, 0x2000);
                ReplaySourceRows(worker, workers, e, true, &combineExpert, &combineSequence,
                                 early ? &window : nullptr);
            }
            if (!early || window.more) publishReplay(e, m);
        }
        // Try one ready unit between experts; the blocking tail resumes at the same cursor.
        if (OwnsDxCombine()) SendNextDxRowGroup(combineExpert, combineSequence, false);
    }
}

__aicore__ inline void FusedTrain::PrepareDPrefix()
{
    // AIV0 checks its paired Cube after each short batch. Stop at the first dHp tile.
    // Never block on a dY row or steal cycles from a lane without E0 work.
    const uint32_t worker = VCore() / 2, workers = GetBlockNum();
    if (!a.experts || worker >= ((Rows(0) + 255U) / 256U) * ((a.ffn + 255U) / 256U)) return;
    auto* dhp = reinterpret_cast<__gm__ int32_t*>(FlagAddress(DB_SEQUENCE, 0, worker));
    constexpr uint32_t batch = 4U;
    const uint32_t bands = (a.hidden + 127U) / 128U;
    for (uint32_t e = 0; e < kPrefixExperts && e < a.experts; ++e) {
        if (e == hotExpert_) return;
        const uint32_t m = Rows(e);
        const uint32_t tasks = ((m + 127U) / 128U) * bands;
        uint32_t group = UINT32_MAX;
        uint32_t next = worker;
        while (next < tasks) {
            if (ReadGmByPassDCache(dhp) >= 1) return;
            // Validate every group touched by a bounded batch, including
            // the next MTE2 prefetch. A partial batch is still useful.
            uint32_t count = 0;
            while (count < batch && next < tasks) {
                const uint32_t g = next / (2U * bands);
                if (g != group) {
                    auto* flag = reinterpret_cast<__gm__ int32_t*>(FlagAddress(DISPATCH_ROW_READY, e, g));
                    const uint32_t left = m - g * 256U;
                    if (ReadGmByPassDCache(flag) < int32_t(left < 256U ? left : 256U)) break;
                    group = g;
                }
                ++count;
                next += workers;
            }
            if (!count) return;
            AscendC::DataSyncBarrier<AscendC::MemDsbT::ALL>();
            RequantizeToken(0, 0, a.dt, a.sdt, a.hidden, worker, workers, e, true, false, dPrefix_[e], next);
            // RequantizeToken retires both load and store slots. No live UB
            // state is carried into GradientTile. Publish only in PrepareDExpert.
            dPrefix_[e] += count;
            if (count < batch && next < tasks) return;
        }
    }
}

__aicore__ inline void FusedTrain::PrepareDExpert(uint32_t e)
{
    const uint32_t worker = VCore() / 2, workers = GetBlockNum(), m = Rows(e);
    if (a.saveMode == kSaveNone) {
        WaitWorkers(DISPATCH_EXPERT_DONE, e, workers);
    } else {
        for (uint32_t row = 0; row < m; row += 256) {
            const uint32_t rows = m - row < 256 ? m - row : 256;
            WaitFlagValue(DISPATCH_ROW_READY, e, row / 256, rows);
        }
    }
    if (a.dispatchBf16)
        TokenQuantRange(a.deff, a.dt, a.sdt, a.hidden, worker, workers, e);
    else {
        const uint32_t skip = e < kPrefixExperts ? dPrefix_[e] : 0U;
        RequantizeToken(0, 0, a.dt, a.sdt, a.hidden, worker, workers, e, true, false, skip);
    }
    // The split path lets this lane continue while the Cube checks both producer sets.
    if (!WaitDzAtCube(e)) WaitWorkers(DZ_DONE, e, VCores());
    PublishFlag(D_WGRAD_READY, e, worker, 1);
}

// Cursor state is private to each Cube. Ready flags are immutable until the
// invocation drains; remember validated producers rather than rescanning them.
__aicore__ inline bool FusedTrain::CanRunReadyDw1Tile()
{
    while (dw1Expert_ < a.experts) {
        const uint32_t rows = Rows(dw1Expert_);
        if (rows) {
            Scheduler scheduler(Catlass::GemmCoord{2 * a.ffn, a.hidden, (rows + 63) / 64 * 64},
                                Catlass::MatrixCoord{256U, 256U});
            if (dw1Job_ < scheduler.GetCoreLoops()) {
                if (DzStripes()) {
                    const uint32_t stripe =
                        WeightBlockCoord(Catlass::GemmCoord{2 * a.ffn, a.hidden, (rows + 63) / 64 * 64}, dw1Job_).m() %
                        DzStripes();
                    if (ReadGmByPassDCache(DzStripeReady(dw1Expert_, stripe)) < static_cast<int32_t>(rows))
                        return false;
                    AscendC::DataSyncBarrier<AscendC::MemDsbT::ALL>();
                } else {
                    if (!dw1GradReady_) {
                        if (ReadGmByPassDCache(reinterpret_cast<__gm__ int32_t*>(
                                FlagAddress(DZ_DONE, dw1Expert_, 0))) < static_cast<int32_t>(VCores())) return false;
                        AscendC::DataSyncBarrier<AscendC::MemDsbT::ALL>();
                        dw1GradReady_ = VCores();
                    }
                }
                if (!dw1XReady_) {
                    if (ReadGmByPassDCache(reinterpret_cast<__gm__ int32_t*>(
                            FlagAddress(WGRAD_READY, dw1Expert_, 0))) < static_cast<int32_t>(GetBlockNum())) return false;
                    AscendC::DataSyncBarrier<AscendC::MemDsbT::ALL>();
                    dw1XReady_ = GetBlockNum();
                }
                return true;
            }
        }
        ++dw1Expert_;
        dw1Job_ = Dw1Start(dw1Expert_);
        dw1GradReady_ = 0;
        dw1XReady_ = 0;
    }
    return false;
}

__aicore__ inline Gemm::Params FusedTrain::MakeDw1Params(uint32_t expert, uint32_t k) const
{
    const uint32_t before = PadBegin(expert);
    return MakeParams(Addr(a.zt + uint64_t(before) * 2 * a.ffn), Addr(a.xt + uint64_t(before) * a.hidden),
                      Addr(a.szt + uint64_t(before / 32) * 2 * a.ffn), Addr(a.sxt + uint64_t(before / 32) * a.hidden),
                      Addr(a.dw1 + uint64_t(expert) * 2 * a.ffn * a.hidden * WeightGradBytes()), 2 * a.ffn, a.hidden, k,
                      TokenPitch(expert));
}

__aicore__ inline void FusedTrain::RunReadyDw1Tile()
{
#ifdef DEEPEP_MEGAMOE_TIMER_DETAIL
    MegaMoeTrainTimerRestoreTask restoreBorrower(timer_);
#endif
    const uint32_t e = dw1Expert_, k = (Rows(e) + 63) / 64 * 64;
    uint32_t row = 0, column = 0, rows = 0, columns = 0;
    if (timer_ != nullptr) {
        Scheduler scheduler(Catlass::GemmCoord{2 * a.ffn, a.hidden, k}, Catlass::MatrixCoord{256U, 256U});
        const auto coord = WeightBlockCoord(Catlass::GemmCoord{2 * a.ffn, a.hidden, k}, dw1Job_);
        const auto shape = scheduler.GetActualBlockShape(coord);
        row = coord.m() * 256;
        column = coord.n() * 256;
        rows = shape.m();
        columns = shape.n();
    }
    MegaMoeTrainTimerPassiveScope timer(timer_, MegaMoeTrainTimer::AIC_BW_DW1, e, row, rows, column, 256, 256, k,
                                        columns);

    const auto dw1Params = MakeDw1Params(e, k);
    cubeGemm->RunWeightTile(dw1Params, dw1Job_, a.transposeWeightGrad, a.fp32WeightGrad);
    const uint32_t nextDw1Job = dw1Job_ + GetBlockNum();
    const uint32_t dw1TotalJobs = ((2U * a.ffn + 255U) / 256U) * ((a.hidden + 255U) / 256U);
    if (!a.transposeWeightGrad && nextDw1Job < dw1TotalJobs) {
        bool nextReady = true;
        if (DzStripes()) {
            const uint32_t nextStripe = WeightBlockCoord(
                Catlass::GemmCoord{2U * a.ffn, a.hidden, k}, nextDw1Job).m() % DzStripes();
            nextReady = ReadGmByPassDCache(DzStripeReady(e, nextStripe)) >= static_cast<int32_t>(Rows(e));
            if (nextReady) AscendC::DataSyncBarrier<AscendC::MemDsbT::ALL>();
        }
        if (nextReady) {
            cubeGemm->PrefetchNext(dw1Params, nextDw1Job, 0xffffffffU, 0, true, true, true);
        }
    }

    dw1Job_ = nextDw1Job;
}

// True only when this Cube directly observed all dZ producers for this expert.
__aicore__ inline bool FusedTrain::WaitDw2InputsWithDw1(uint32_t e)
{
    const auto waitProducers = [&](uint32_t flag, uint32_t workers) __aicore__ {
        auto ptr = reinterpret_cast<__gm__ int32_t*>(FlagAddress(flag, e, 0));
        while (ReadGmByPassDCache(ptr) < static_cast<int32_t>(workers)) {
            if (CanRunReadyDw1Tile()) {
                RunReadyDw1Tile();
            } else {
                const uint64_t begin = GetSystemCycle();
                while (GetSystemCycle() - begin < 64) {
                }
            }
        }
        AscendC::DataSyncBarrier<AscendC::MemDsbT::ALL>();
    };
    if (e == hotExpert_) {
        // dX needs all dZ. Its prefix cannot alias the still-live dY.
        waitProducers(DZ_DONE, VCores());
        return true;
    }
    waitProducers(D_WGRAD_READY, GetBlockNum());
    if (!WaitDzAtCube(e)) return false;
    waitProducers(DZ_DONE, VCores());
    return true;
}

__aicore__ inline void FusedTrain::ComputeEarlyDw2()
{
    // All dZ producers retire dB reads. For a majority expert only the
    // overlapping suffix of dX must also wait for the token-axis dY copy.
    // dW2 reads separate dt/sdt: no extra all-Cube retirement fence is needed
    // when this expert's dq/sd band becomes BF16 packedY. Other bands persist.
    // Normal experts run dW2 then dX in one visit. For the selected hot
    // expert, visit dX first and retire its dW2 on the immediately following
    // visit. Keep a single call site for both large GEMM bodies.
    const uint32_t visits = a.experts + uint32_t(hotExpert_ < a.experts);
    for (uint32_t visit = 0; visit < visits; ++visit) {
        const uint32_t e = visit - uint32_t(visit > hotExpert_);
        const uint32_t rows = Rows(e);
        const bool finishDw2 = e == hotExpert_ && visit != e;
        const bool dzChecked = rows && !finishDw2 && WaitDw2InputsWithDw1(e);
        if (rows && visit != hotExpert_) {
            const uint32_t k = (rows + 63) / 64 * 64;
            const uint32_t jobs = ((a.hidden + 255) / 256) * ((a.ffn + 255) / 256);
            const uint32_t active = ActiveExpertsBefore(e);
            const uint32_t dw2Start = dwTailSpan_ ? WeightTailStart(e, false) : RotatedStart(active * jobs);
            const bool partial = e == dw2Donor_ && dw2Job_ != dw2Start;
            if (e >= dw2Donor_ && (!partial || dw2Job_ < jobs)) {
                const auto params = MakeDw2Params(e, k);
                MegaMoeTrainTimerPassiveScope timer(timer_, MegaMoeTrainTimer::AIC_BW_DW2, e, 0, a.hidden,
                                                    static_cast<uint32_t>(-1), 256, 256, k, a.ffn);
                if (partial) {
                    cubeGemm->RunWeightRange(params, dw2Job_, a.transposeWeightGrad, a.fp32WeightGrad);
                } else {
                    // The last physical expert cannot be borrowed during dHp (donor < current).
                    // Preserve the rotating start and only subdivide a partial global round.
                    uint32_t tail = 0U;
                    if (e + 1U == a.experts && hotExpert_ == UINT32_MAX && a.fp32WeightGrad &&
                        ((a.hidden | a.ffn) & 255U) == 0U) {
                        tail = Dw2SplitTail(jobs, GetBlockNum(), active + 1U, k, e,
                                            [&](uint32_t i) __aicore__ { return Rows(i); });
                    }
                    cubeGemm->RunWeight(params, a.transposeWeightGrad, a.fp32WeightGrad, dw2Start,
                                        jobs + tail, jobs - tail);
                }
            }
        }
        if (!finishDw2) ComputeOutputExpert(e, dzChecked);
    }
}

__aicore__ inline void FusedTrain::PrepareXExpert(uint32_t e)
{
    const uint32_t worker = VCore() / 2, workers = GetBlockNum();
    if (a.replayRows && a.dispatchBf16) {
        TokenQuantRange(a.replayRows, a.xt, a.sxt, a.hidden, worker, workers, e);
    } else if (!a.tokenXProvided) {
        // Original three-tensor callback supplies only H-axis X.
        RequantizeToken(a.xq, a.sx, a.xt, a.sxt, a.hidden, worker, workers, e, false,
                        UsesReplayRowReady(e));
    }
    // Includes MTE3 completion, including empty/idle workers. Existing flag
    // space is per expert; backward entry clears forward's control state.
    PublishFlag(WGRAD_READY, e, worker, 1);
}

__aicore__ inline bool FusedTrain::PaceDxReads(uint32_t routed) const
{
    if (!CanPaceDxReads() || (VCore() & 1U)) return false;
    // The per-core estimate is optional. Never wait for a late producer.
    const auto addr = FlagAddress(DW1_ESTIMATED_END, 0, VCore() / 2U);
    const uint64_t end = ReadGmByPassDCache(reinterpret_cast<__gm__ uint64_t*>(addr));
    // Allow 2.27 us per 56 KiB of routed BF16 data for the two paced reads.
    const uint64_t tokens = (uint64_t(a.tokens) + GetBlockNum() - 1U) / GetBlockNum();
    constexpr uint64_t kReferenceBytes = 56U * 1024U;
    const uint64_t bytes = routed * sizeof(bfloat16_t);
    // Smaller requests still pay two local completion waits.
    const uint64_t budgetNs = tokens * 2270U * (bytes < kReferenceBytes ? kReferenceBytes : bytes) / kReferenceBytes;
    return end > GetSystemCycle() + budgetNs;
}

__aicore__ inline void FusedTrain::ComputeWgrad()
{
    bool estimateEnd = CanPaceDxReads();
    // dX has already waited for every producer's dZ. Drain the remaining
    // disjoint output tiles in expert order, waiting once for X and once for FIX.
    for (; dw1Expert_ < a.experts; ++dw1Expert_, dw1Job_ = Dw1Start(dw1Expert_)) {
        const uint32_t rows = Rows(dw1Expert_);
        if (!rows) continue;
        const uint32_t k = (rows + 63U) / 64U * 64U;
        Scheduler scheduler(Catlass::GemmCoord{2U * a.ffn, a.hidden, k}, Catlass::MatrixCoord{256U, 256U});
        if (dw1Job_ >= scheduler.GetCoreLoops()) continue;
        WaitWorkers(WGRAD_READY, dw1Expert_, GetBlockNum());
        const auto params = MakeDw1Params(dw1Expert_, k);
        if (estimateEnd) {
            // Count only unissued tiles on this core. For later experts omit
            // tail rounds and K padding to keep the overlap estimate conservative.
            const uint32_t jobs = scheduler.GetCoreLoops();
            const uint32_t lanes = GetBlockNum();
            const uint32_t left = 1U + (jobs - 1U - dw1Job_) / lanes;
            const uint64_t remainingK = uint64_t(left) * k +
                uint64_t(jobs / lanes) * (Total() - Begin(dw1Expert_ + 1U));
            constexpr uint64_t kPeakFlopsPerNs = 27000U;  // MXFP8 per AIC
            const uint64_t end = GetSystemCycle() + remainingK * (2ULL * 256U * 256U) / kPeakFlopsPerNs;
            const auto addr = FlagAddress(DW1_ESTIMATED_END, 0, GetBlockIdx());
            AscendC::DataSyncBarrier<AscendC::MemDsbT::ALL>();
            WriteGmByPassDCache(reinterpret_cast<__gm__ uint64_t*>(addr), end);
            AscendC::DataSyncBarrier<AscendC::MemDsbT::ALL>();
            estimateEnd = false;
        }
        MegaMoeTrainTimerPassiveScope timer(timer_, MegaMoeTrainTimer::AIC_BW_DW1, dw1Expert_, 0U, 2U * a.ffn);
        cubeGemm->RunWeightRange(params, dw1Job_, a.transposeWeightGrad, a.fp32WeightGrad);
        dw1Job_ = scheduler.GetCoreLoops();
    }
    SetFlag<HardEvent::FIX_S>(7);
    WaitFlag<HardEvent::FIX_S>(7);
    PublishFlag(DW_DONE, 0, GetBlockIdx(), 1);
}

__aicore__ inline void FusedTrain::ComputeSharedDhp()
{
    const auto& s = a.shared;
    MegaMoeTrainTimerFixedScope timer(timer_, MegaMoeTrainTimer::AIC_BW_SHARED_INPUTS);
    if (s.recompute)
        MegaMoeSharedBF16::Projections<true>(s, *cubeResource_, s.useRoutedQuantizedX ? a.replayRowBytes : 0U);
    auto* ready = reinterpret_cast<__gm__ int32_t*>(s.waveFlags);
    if (!s.mxDy.data) {
        MegaMoeSharedBF16::Matmul<Row, Row, true, true>(*cubeResource_, s.dy, s.w2, s.dh, s.m, s.f, s.h, ready);
        return;
    }

    KernelGemm gemm(*cubeResource_);
    const auto params = MakeReceivedParams(Addr(s.mxDy.data), Addr(s.mxW2T.data), Addr(s.mxDy.scale),
                                            Addr(s.mxW2T.scale), Addr(s.dh), s.m, s.f, s.h,
                                            s.useRoutedQuantizedDy ? a.dyRowBytes : 0U);
    const uint32_t cols = (s.f + 255) / 256;
    const uint32_t groups = (s.m + 255) / 256;
    const uint32_t total = groups * cols;
    const bool streamDy = s.useRoutedQuantizedDy && !s.waitSharedFeatures;
    uint32_t readyGroup = UINT32_MAX;
    for (uint32_t job = GetBlockIdx(); job < total; job += GetBlockNum()) {
        const uint32_t row = job / cols;
        const uint32_t left = s.m - row * 256, rows = left < 256 ? left : 256;
        if (streamDy && row != readyGroup) {
            const uint32_t first = row * VCores() / groups;
            const uint32_t last = ((row + 1U) * VCores() - 1U) / groups;
            MegaMoeImpl::WaitUntilGmFlagAtLeast(SharedDyReady(row), last - first + 1U);
            readyGroup = row;
        }
        MegaMoeTrainTimerPassiveScope actual(timer_, MegaMoeTrainTimer::AIC_BW_DHP, 0, row * 256,
                                            rows, job % cols, 256, 256, 0, 0, 0x4120);
        gemm.Run(params, job, row, job % cols);
        SyncFunc<HardEvent::FIX_S>();
        AscendC::DataSyncBarrier<AscendC::MemDsbT::ALL>();
        AscendC::AtomicAdd(ready + row * MegaMoeImpl::INT_CACHELINE, 1);
        AscendC::DataSyncBarrier<AscendC::MemDsbT::ALL>();
    }
    PipeBarrier<PIPE_ALL>();
}

__aicore__ inline void FusedTrain::PrepareSharedGradientInputs(bool senderQuant)
{
    const auto& s = a.shared;
    const uint32_t worker = VCore() / 2, workers = GetBlockNum();
    const uint32_t groupRows = s.mxDy.data ? 256U : MegaMoeImpl::kBf16SharedDownRows;
    const uint32_t groups = (s.m + groupRows - 1) / groupRows, columns = (s.f + 255) / 256;
    auto* dhp = reinterpret_cast<__gm__ int32_t*>(s.waveFlags);
    auto* dz = dhp + groups * MegaMoeImpl::INT_CACHELINE;
    const uint64_t size = uint64_t(s.m) * s.f;
    MegaMoeTrainTimerFixedScope timer(timer_, MegaMoeTrainTimer::AIV_BW_SHARED_SWIGLU);
    for (uint32_t group = 0; group < groups; ++group) {
        MegaMoeImpl::WaitUntilGmFlagAtLeast(dhp + group * MegaMoeImpl::INT_CACHELINE, columns);
        const uint64_t begin = uint64_t(group) * groupRows * s.f;
        const uint64_t end = begin + uint64_t(groupRows) * s.f;
        const uint64_t groupEnd = end < size ? end : size;
        const uint32_t blocks = (groupEnd - begin + 1023) / 1024;
        const uint64_t ownBegin = begin + uint64_t(blocks * worker / workers) * 1024;
        const uint64_t roundedEnd = begin + uint64_t(blocks * (worker + 1) / workers) * 1024;
        const uint64_t ownEnd = roundedEnd < groupEnd ? roundedEnd : groupEnd;
        if (ownBegin < ownEnd) {
            const uint32_t rows = (groupEnd - begin) / s.f;
            MegaMoeTrainTimerPassiveScope activation(timer_, MegaMoeTrainTimer::AIV_BW_SWIGLU_GRAD, 0,
                                                    group * groupRows, rows, UINT32_MAX, groupRows, 256, 0, 0, 0x4100);
            if (s.mxDy.data) {
                if ((ownEnd - ownBegin) % 256U == 0U && s.f % 32U == 0U) {
                    MegaMoeSharedBF16::ActivationBackwardAndQuantize(s, ownBegin, ownEnd);
                } else {
                    MegaMoeSharedBF16::Activation<true, true>(s, 0, 1, ownEnd, ownBegin);
                }
            } else {
                MegaMoeSharedBF16::Activation<true>(s, ownBegin / 1024, 1, ownEnd);
            }
        }
        SyncFunc<HardEvent::MTE3_S>();
        AscendC::DataSyncBarrier<AscendC::MemDsbT::ALL>();
        AscendC::AtomicAdd(dz + group * MegaMoeImpl::INT_CACHELINE, 1);
        AscendC::DataSyncBarrier<AscendC::MemDsbT::ALL>();
    }
    if (s.mxDy.data) {
        // Token-axis scales can span producers. Feature-axis dX can already consume ready rows.
        MegaMoeImpl::WaitUntilGmFlagAtLeast(dz + (groups - 1) * MegaMoeImpl::INT_CACHELINE, workers);
        TokenQuantRows(s.activation, s.mxActivationToken.data, s.mxActivationToken.scale, s.f, worker, workers, s.m, 0, 0);
        // Release dW2 before converting dZ. Idle lanes also publish both stages.
        PublishFlag(SHARED_VECTOR, 0, worker, 1);
        // With no helper, release X alongside dZ after dW2 has its inputs.
        if (s.quantizeBackwardTokens && !senderQuant)
            TokenQuantRows(s.x, s.mxXToken.data, s.mxXToken.scale, s.h, worker, workers, s.m, 0, 0);
        const uint32_t pad = (s.m + 63) / 64 * 64;
        for (uint32_t i = 0; i < 2; ++i) {
            auto dst = MegaMoeSharedBF16::Offset(s.mxDzToken, uint64_t(i) * s.f * pad);
            TokenQuantRows(s.dz + uint64_t(i) * size * 2, dst.data, dst.scale, s.f, worker, workers, s.m, 0, 0);
        }
    }
    PublishFlag(SHARED_VECTOR, 0, worker, s.mxDy.data ? MegaMoeSharedBF16::kTokenDzReady : 1U);
}

__aicore__ inline void FusedTrain::ComputeStreamedSharedGradients(KernelGemm* sharedGemm, bool senderQuant)
{
    const auto& s = a.shared;
    const uint32_t workers = GetBlockNum(), core = GetBlockIdx();
    const uint32_t groupRows = s.mxDy.data ? 256U : MegaMoeImpl::kBf16SharedDownRows;
    const uint32_t groups = (s.m + groupRows - 1) / groupRows, columns = (s.h + 255) / 256;
    auto* ready = reinterpret_cast<__gm__ int32_t*>(s.waveFlags) + groups * MegaMoeImpl::INT_CACHELINE;
    MegaMoeTrainTimerFixedScope timer(timer_, MegaMoeTrainTimer::AIC_BW_SHARED_GRADS);
    if (s.mxDy.data) {
        const auto dz0 = s.mxDz;
        const auto wt0 = s.mxW1T;
        const auto p0 = MakeParams(Addr(dz0.data), Addr(wt0.data), Addr(dz0.scale), Addr(wt0.scale),
                                   Addr(s.dxGate), s.m, s.h, s.f);
        const auto dz1 = MegaMoeSharedBF16::Offset(s.mxDz, uint64_t(s.m) * s.f);
        const auto wt1 = MegaMoeSharedBF16::Offset(s.mxW1T, uint64_t(s.h) * s.f);
        const auto p1 = MakeParams(Addr(dz1.data), Addr(wt1.data), Addr(dz1.scale), Addr(wt1.scale),
                                   Addr(s.dxGate), s.m, s.h, s.f);
        // Ready covers both dZ planes and their scales. One core accumulates
        // the two K segments in a single L0C tile before writing dxGate.
        const uint32_t totalDxTiles = groups * columns;
        uint32_t waitedRow = 0U;
        for (uint32_t job = core; job < totalDxTiles; job += workers) {
            const uint32_t row = job / columns;
            const uint32_t col = job % columns;
            if (row + 1U > waitedRow) {
                sharedGemm->PrefetchNext(p0, job, row, col, false, true);
                for (uint32_t r = waitedRow; r <= row; ++r) {
                    MegaMoeImpl::WaitUntilGmFlagAtLeast(ready + r * MegaMoeImpl::INT_CACHELINE, workers);
                }
                waitedRow = row + 1U;
            }
            const uint32_t left = s.m - row * 256, rows = left < 256 ? left : 256;
            MegaMoeTrainTimerPassiveScope group(timer_, MegaMoeTrainTimer::AIC_BW_DX, 0, row * 256, rows, col,
                                                256, 256, 0, 0, 0x4110);
            // [2,M,F] and [2,H,F] are separate planes, not rows of width 2F.
            for (uint32_t plane = 0; plane < 2U; ++plane) {
                sharedGemm->Run(plane ? p1 : p0, job, row, col, 0xffffffffU, false, false, true,
                                plane ? MxKSegment::Last : MxKSegment::First);
            }
            const uint32_t next = job + workers;
            if (next < totalDxTiles) {
                const uint32_t nextRow = next / columns;
                sharedGemm->PrefetchNext(p0, next, nextRow, next % columns, false, true, nextRow + 1U <= waitedRow);
            }
        }
    } else {
        for (uint32_t side = 0; side < 2; ++side) {
            MegaMoeSharedBF16::Matmul<Row, Row, true, false, true>(
                *cubeResource_, s.dz + uint64_t(side) * s.m * s.f * 2,
                s.w1 + uint64_t(side) * s.f * s.h * 2, side ? s.dxUp : s.dxGate, s.m, s.h, s.f, ready, workers);
        }
    }
    // Slot 0 joins activation and, when delegated, both token inputs.
    // Slot 1 independently protects the two dZ planes consumed by dW1.
    WaitWorkers(SHARED_VECTOR, 0, senderQuant ? workers * 2U : workers);
    // Weight gradients still reduce the complete token axis.
    if (s.mxDy.data) {
        auto* vectorReady = reinterpret_cast<__gm__ int32_t*>(FlagAddress(SHARED_VECTOR, 0, 0));
        MegaMoeSharedBF16::BackwardGradientsWithGemm<true>(s, *sharedGemm, nullptr, vectorReady);
    } else {
        MegaMoeSharedBF16::BackwardGradients<true>(s, *cubeResource_, nullptr);
    }
}

__aicore__ inline void FusedTrain::BackwardPipeline()
{
#if defined(DEEPEP_W8A8_BWD_RECOMPUTE)
    constexpr bool recompute = DEEPEP_W8A8_BWD_RECOMPUTE;
#else
    const bool recompute = a.saveMode == kSaveNone;
#endif
    if (a.shared.useRoutedQuantizedDy) {
        const auto data = reinterpret_cast<uint64_t>(Peer(a.rank, peer.xq));
        a.shared.mxDy = {data, data + (a.dyRowBytes ? a.hidden : uint64_t(a.maxTokens) * a.hidden)};
    }
    if (a.shared.useRoutedQuantizedX) {
        const auto data = reinterpret_cast<uint64_t>(Peer(a.rank, peer.replayX));
        a.shared.mxX = {data, data + (a.replayRowBytes ? a.hidden : uint64_t(a.maxTokens) * a.hidden)};
    }
    const bool shared = a.shared.f != 0;
    const bool replayByExpert = shared && HasSavedGateUp(a.saveMode) && a.replaySourceX;
    // dHp can stream from routed dY. Let AIV0 start SwiGLUGrad immediately
    // while AIV1 prepares token inputs. Single-worker dZ aliases slot 0.
    const bool senderQuant = replayByExpert && a.shared.quantizeBackwardTokens &&
                             a.shared.useRoutedQuantizedDy && !a.shared.waitSharedFeatures && GetBlockNum() > 1U;
    const bool replayBeforeDispatch = recompute && a.replaySourceX;
    const bool startRecomputeEarly = recompute && !shared && (replayBeforeDispatch || !a.replayRows);
    if constexpr (g_coreType == AIV) {
        const uint64_t flags = RowFlagCount() + uint64_t(a.experts) * (11 * VCores() + DzStripes());
        Zero(a.pipeline, (flags + ((shared || replayBeforeDispatch) ? 3 * GetBlockNum() : 0)) * 64);
    }
    // Finish clearing pipeline flags before any AIC or AIV reads or updates them.
    // The !shared path (including startRecomputeEarly and PrepareWavePlans) also
    // relies on Zero(a.pipeline) retiring across all cores before flag traffic.
    MegaMoeSharedBF16::Fence();
    if constexpr (g_coreType == AIV) {
        if (startRecomputeEarly) VectorPublish();
        {
            MegaMoeTrainTimerFixedScope timer(timer_, MegaMoeTrainTimer::AIV_BW_GATHER);
            PublishDy();
            if (a.shared.waitSharedFeatures) PublishSharedFeatures();
        }
        if (replayByExpert) {
            SourceFenceForSharedReplay();
        } else {
            RankFence(0);
        }
        if (HasSavedGateUp(a.saveMode)) PrepareWavePlans();
        const uint32_t worker = VCore() / 2;
        const bool sender = VCore() % 2U != 0;
        const auto& s = a.shared;
        if (shared && s.quantizeBackwardTokens && sender == senderQuant) {
            TokenQuantRows(s.dy, s.mxDyToken.data, s.mxDyToken.scale, s.h, worker, GetBlockNum(), s.m, 0, 0);
            if (sender)
                TokenQuantRows(s.x, s.mxXToken.data, s.mxXToken.scale, s.h, worker, GetBlockNum(), s.m, 0, 0);
            // Drain the token UB before activation or dispatch reuses it.
            SyncFunc<HardEvent::MTE3_MTE2>();
            if (sender) PublishFlag(SHARED_VECTOR, 0, worker, 1);
        }
        if (sender) {
            if (replayBeforeDispatch) {
                ReplayBeforeDispatch();
            } else if (!shared) {
                if (a.replaySourceX) {
                    MegaMoeTrainTimerFixedScope timer(timer_, MegaMoeTrainTimer::AIV_BW_REDISPATCH_X);
                    ReplaySourceRows(worker, GetBlockNum(), UINT32_MAX);
                }
                QuantizeRawRows(worker, GetBlockNum());
            }
        } else if (shared) {
            PrepareSharedGradientInputs(senderQuant);
            if (replayByExpert && !a.dispatchBf16) PrepareDPrefix();
        }
        if (!shared && !startRecomputeEarly) VectorPublish();
        // All AIV1 lanes dispatch once. Only the non-shared late path needs the publish above.
        if (sender) {
            DispatchTiles();
            if (shared && !replayBeforeDispatch && !replayByExpert) {
                // Shared source replay is handled either before dispatch or per expert.
                QuantizeRawRows(worker, GetBlockNum());
                PublishFlag(REPLAY_READY, 0, worker, 1);
            }
        }
        if (shared && a.replayRows && !replayBeforeDispatch && !replayByExpert)
            WaitWorkers(REPLAY_READY, 0, GetBlockNum());
        // A lane with no gradient tile bypasses the dHp wait but still
        // requantizes X for dW1. In recompute mode all replay producers
        // finish before dY dispatch starts. Observe those same local cursors
        // once, including on lanes that will not consume a single dHp tile.
        if (replayBeforeDispatch && VCore() % 2U == 0U) {
            WaitWorkers(REPLAY_READY, 0, GetBlockNum(), a.experts);
        }
        uint32_t combineExpert = 0, combineSequence = 0;
        ConsumeGradientTiles(combineExpert, combineSequence, replayByExpert);
        const bool splitDxAndDp = HasSavedGateUp(a.saveMode);
        const bool dxLane = OwnsDxCombine();
        constexpr uint32_t batch = 8U;
        const uint32_t workers = GetBlockNum();
        const uint32_t stride = workers * batch;
        const bool fitsDpBatch = a.ffn % 256U == 0U && a.ffn <= (65536U - 4096U) / (batch * sizeof(float));
        // At larger EP the dX lane can carry more remote traffic during this interval.
        const bool canShareDp = a.world == 32U && splitDxAndDp && replayByExpert && a.hidden <= 4096U &&
                                !a.dispatchBf16 && fitsDpBatch;
        const uint32_t total = canShareDp ? Total() : 0U;
        const bool shareDp = canShareDp && total >= 10U * stride;
        DpDuringDxDrain dp{};
        uint32_t headBatches = 0U;
        if (shareDp) {
            const uint32_t firstRow = worker * batch;
            const uint32_t batches = CeilDiv(total - firstRow, stride);
            headBatches = batches - batches / 4U;
            dp.nextRow = firstRow + headBatches * stride;
            dp.rows = total;
            dp.lastExpert = a.experts - 1U;
            while (dp.lastExpert != 0U && !Rows(dp.lastExpert)) --dp.lastExpert;
        }
        if (dxLane) {
            while (SendNextDxRowGroup(combineExpert, combineSequence, true, shareDp ? &dp : nullptr)) {
            }
#ifdef DEEPEP_MEGAMOE_UDMA
            RetireDxPut();
#endif
        }
        // Keep the original striped, eight-row batches and their reduction order.
        if (shareDp && (!dxLane || dp.nextRow < dp.rows)) {
            WaitWorkers(DZ_DONE, a.experts - 1, VCores());
            MegaMoeTrainTimerFixedScope timer(timer_, MegaMoeTrainTimer::AIV_BW_DP_REDUCE);
            PipeBarrier<PIPE_ALL>();
            uint32_t row = dxLane ? dp.nextRow : worker * batch;
            ComputeDp(worker, workers, &row, total, dxLane ? UINT32_MAX : headBatches);
        } else if (!shareDp && (!splitDxAndDp || !dxLane)) {
            WaitWorkers(DZ_DONE, a.experts - 1, VCores());
            MegaMoeTrainTimerFixedScope timer(timer_, MegaMoeTrainTimer::AIV_BW_DP_REDUCE);
            ComputeDp(splitDxAndDp ? worker : VCore(), splitDxAndDp ? workers : VCores());
        }

        for (uint32_t e = 0; e < a.experts; ++e)
            if (!Rows(e)) {
                const uint64_t dw2Bytes = uint64_t(a.hidden) * a.ffn * WeightGradBytes();
                Zero(a.dw1 + 2 * e * dw2Bytes, 2 * dw2Bytes);
                Zero(a.dw2 + e * dw2Bytes, dw2Bytes);
            }

        RankFence(1);
        if (shared) {
            for (uint32_t i = 0; i < GetBlockNum(); ++i) WaitFlagValue(SHARED_CUBE, 0, i, 0x7fffffffu);
        }
        {
            MegaMoeTrainTimerFixedScope timer(timer_, MegaMoeTrainTimer::AIV_BW_UNPERMUTE);
            CombinePipelined();
        }
        RankFence(2);
        WaitWorkers(DW_DONE, 0, GetBlockNum());
        VectorPublish();
    } else {
        if (a.shared.waitSharedFeatures)
            MegaMoeImpl::WaitUntilGmFlagAtLeast(SharedDyReady(0), VCores());
        const bool sharedUsesPersistentGemm =
            shared && a.shared.mxDy.data && !a.shared.recompute && HasSavedGateUp(a.saveMode);
        if (shared && !sharedUsesPersistentGemm) {
            ComputeSharedDhp();
            if (a.shared.mxDy.data) {
                // The local dHp GEMM has released its hard events before these gradients use them.
                KernelGemm sharedGemm(*cubeResource_);
                ComputeStreamedSharedGradients(&sharedGemm, senderQuant);
            } else {
                ComputeStreamedSharedGradients(nullptr, senderQuant);
            }
            PublishFlag(SHARED_CUBE, 0, GetBlockIdx(), 0x7fffffffu);
        }
        if (!shared)
            CubeWait();
        else if (a.replayRows && recompute && !replayBeforeDispatch)
            WaitWorkers(REPLAY_READY, 0, GetBlockNum());
        // The row-major MMAD must release its hard events before the dB MMAD starts.
        // Both recompute layouts use the same tile ownership and sequence as dB.
        if (recompute && a.rowMajorRecomputeWeight) {
            KernelGemmFor<Row> rowGemm(*cubeResource_);
            RecomputeGateUp<Row>(rowGemm, replayBeforeDispatch);
        }
        KernelGemm persistentGemm(*cubeResource_);
        cubeGemm = &persistentGemm;
        if (sharedUsesPersistentGemm) {
            {
                const auto& s = a.shared;
                MegaMoeTrainTimerFixedScope timer(timer_, MegaMoeTrainTimer::AIC_BW_SHARED_INPUTS);
                auto* ready = reinterpret_cast<__gm__ int32_t*>(s.waveFlags);
                const auto params = MakeReceivedParams(Addr(s.mxDy.data), Addr(s.mxW2T.data), Addr(s.mxDy.scale),
                                                       Addr(s.mxW2T.scale), Addr(s.dh), s.m, s.f, s.h,
                                                       s.useRoutedQuantizedDy ? a.dyRowBytes : 0U);
                const uint32_t cols = (s.f + 255) / 256;
                const uint32_t groups = (s.m + 255) / 256;
                const uint32_t total = groups * cols;
                const bool streamDy = s.useRoutedQuantizedDy && !s.waitSharedFeatures;
                uint32_t readyGroup = UINT32_MAX;
                for (uint32_t job = GetBlockIdx(); job < total; job += GetBlockNum()) {
                    const uint32_t row = job / cols;
                    const uint32_t left = s.m - row * 256, rows = left < 256 ? left : 256;
                    const uint32_t next = job + GetBlockNum();
                    if (streamDy && row != readyGroup) {
                        const uint32_t first = row * VCores() / groups;
                        const uint32_t last = ((row + 1U) * VCores() - 1U) / groups;
                        MegaMoeImpl::WaitUntilGmFlagAtLeast(SharedDyReady(row), last - first + 1U);
                        readyGroup = row;
                    }
                    MegaMoeTrainTimerPassiveScope actual(timer_, MegaMoeTrainTimer::AIC_BW_DHP, 0, row * 256,
                                                        rows, job % cols, 256, 256, 0, 0, 0x4120);
                    cubeGemm->Run(params, job, row, job % cols, 0xffffffffU, false, false, true);
                    if (next < total) {
                        // W2 is immutable. Do not prefetch A from a dY group still being produced.
                        cubeGemm->PrefetchNext(params, next, next / cols, next % cols, false, true,
                                               !streamDy || next / cols == readyGroup);
                    }
                    // AIV0 waits for the full N width of the oldest M row.
                    // Release each completed tile after FIX so the first row
                    // need not wait for this core's remaining row tiles.
                    SyncFunc<HardEvent::FIX_S>();
                    AscendC::DataSyncBarrier<AscendC::MemDsbT::ALL>();
                    AscendC::AtomicAdd(ready + row * MegaMoeImpl::INT_CACHELINE, 1);
                    AscendC::DataSyncBarrier<AscendC::MemDsbT::ALL>();
                }
            }
            ComputeStreamedSharedGradients(&persistentGemm, senderQuant);
            PublishFlag(SHARED_CUBE, 0, GetBlockIdx(), 0x7fffffffu);
        }
        // Same scheduler/owner for recompute and dB; the dB sequence proves
        // the matching saved Gate/Up tile is already complete for save=none.
        if (recompute && !a.rowMajorRecomputeWeight)
            RecomputeGateUp<Col>(persistentGemm, replayBeforeDispatch);
        PlanWeightTails();
        dw1Phase_ = Dw1RotationPhase(Dw1Tiles(), ActiveExpertsBefore(a.experts), GetBlockNum());
        dw1Expert_ = 0;
        dw1Job_ = Dw1Start(0U);
        dw1GradReady_ = 0;
        dw1XReady_ = 0;
        ComputeDBTiles();
        ComputeEarlyDw2();
        ComputeWgrad();
        CubeWait();
    }
}
