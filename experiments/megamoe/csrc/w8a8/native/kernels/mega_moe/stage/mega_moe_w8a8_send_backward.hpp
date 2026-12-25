// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// Included inside MegaMoeTrainW8A8 after FusedTrain is declared. The producer has already published
// the completed GM output tile; no Cube acknowledgement is required because
// packedY retains all tiles until the invocation's communication drain.
#pragma once

#ifdef DEEPEP_MEGAMOE_UDMA
__aicore__ inline void FusedTrain::RetireDxWindow(DxPutWindow& window)
{
    if (window.peer < 0) return;
#ifdef DEEPEP_MEGAMOE_TIMER
    MegaMoeTrainTimerPassiveScope retire(timer_, MegaMoeTrainTimer::AIV_BW_COMBINE_WAIT, window.expert,
                                         window.row, window.rows, UINT32_MAX, 256, 256, 0, 0, 0x4231,
                                         window.peer);
#endif
    aclshmemx_udma_qp_quiet(window.peer, BackwardUdmaQueue());
    window.peer = -1;
    window.rows = 0;
}

__aicore__ inline void FusedTrain::RetireDxPut()
{
    const uint32_t peers = MegaMoeTransport::UseW8A8UdmaTuning(a.udmaStages) ? kDxWindowPeers : 1U;
    for (uint32_t i = 0; i < peers; ++i) RetireDxWindow(pendingDx_[i]);
}

__aicore__ inline void FusedTrain::RetireDxPutForPeer(uint32_t peer)
{
    if (!MegaMoeTransport::UseW8A8UdmaTuning(a.udmaStages)) {
        RetireDxPut();
        return;
    }
    for (auto& window : pendingDx_) {
        if (window.peer == static_cast<int32_t>(peer)) RetireDxWindow(window);
    }
}
#endif

__aicore__ inline void FusedTrain::SendDxRows(uint32_t expert, uint32_t row, uint32_t rows)
{
    const uint32_t start = Begin(expert) + row;
    const uint32_t rowBytes = a.hidden * sizeof(bfloat16_t);
    const auto src = Addr(a.packedY + uint64_t(start) * rowBytes);
    // Preload maps in 4 KiB chunks at UB 220 KiB (disjoint from [0,128K) data, 136K wqe, 228K records).
    constexpr uint32_t kMapElements = 4096U / sizeof(int32_t);
    static_assert(kMapElements >= kMaxMapStride);
    const uint32_t mapChunkCap = kMapElements / a.mapStride;
    LocalTensor<int32_t> dxMaps{TPosition::VECIN, 220U * 1024U, kMapElements};
    GlobalTensor<int32_t> gmMaps;
    gmMaps.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(a.maps));
    gmMaps.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
    // The host guarantees 1024 <= H <= 8192 in steps of 64, so every row fits either slot.
    const bool largeBatchPp = (uint64_t(Total()) * a.hidden <= 160ULL * 1024ULL * 1024ULL);
    const uint32_t slotBytes = largeBatchPp ? (64U * 1024U) : (32U * 1024U);
    for (uint32_t chunkBase = 0U; chunkBase < rows; chunkBase += mapChunkCap) {
        const uint32_t chunkRows = rows - chunkBase < mapChunkCap ? rows - chunkBase : mapChunkCap;
        SyncFunc<HardEvent::S_MTE2>();
        DataCopyPad(dxMaps, gmMaps[uint64_t(start + chunkBase) * a.mapStride],
                    DataCopyExtParams{1, chunkRows * a.mapStride * 4U, 0, 0, 0},
                    DataCopyPadExtParams<int32_t>{false, 0, 0, 0});
        SyncFunc<HardEvent::MTE2_S>();
        auto rec = [&](uint32_t idx, uint32_t field) __aicore__ -> uint32_t {
            return static_cast<uint32_t>(dxMaps.GetValue(idx * a.mapStride + field));
        };
        auto dstSlot = [&](uint32_t idx) __aicore__ -> uint64_t {
            return uint64_t(rec(idx, 1U)) * a.topk + rec(idx, 2U);
        };
        for (uint32_t first = 0U; first < chunkRows;) {
            const uint32_t target = rec(first, 0U);
            uint32_t end = first + 1U;
            while (end < chunkRows && rec(end, 0U) == target) ++end;
            const uint32_t gFirst = chunkBase + first;
            const uint32_t span = end - first;
#ifdef DEEPEP_MEGAMOE_UDMA
            if (target != a.rank && (a.udmaStages & MegaMoeTransport::BackwardCombine)) {
                const bool tuneWindow = MegaMoeTransport::UseW8A8UdmaTuning(a.udmaStages);
                const uint32_t peers = tuneWindow ? kDxWindowPeers : 1U;
                uint32_t slot = 0;
                if (tuneWindow) {
                    uint32_t free = peers;
                    while (slot < peers && pendingDx_[slot].peer != static_cast<int32_t>(target)) {
                        if (pendingDx_[slot].peer < 0 && free == peers) free = slot;
                        ++slot;
                    }
                    if (slot == peers) slot = free;
                    if (slot == peers) {
                        RetireDxPut();
                        slot = 0;
                    }
                }
                auto& window = pendingDx_[slot];
                if (!tuneWindow || window.rows + span > 32U) RetireDxWindow(window);
                // The 1 KiB page is disjoint from the 128 KiB local row buffer and the X GET scratch.
                const bool burst16 = tuneWindow && GetBlockNum() == 32U && rows == 16U;
                LocalTensor<uint8_t> wqe{TPosition::VECIN, 136 * 1024, 16 * 64};
                MegaMoeTrainTimerPassiveScope submit(timer_, MegaMoeTrainTimer::AIV_BW_COMBINE, expert, row + gFirst,
                                                     span, UINT32_MAX, 256, 256, 0, 0, 0x4230, target);
                MegaMoeUrma::PutIndexedRows<false>(Peer(a.rank, peer.result), src + uint64_t(gFirst) * rowBytes, span,
                                                   rowBytes, target, BackwardUdmaQueue(),
                                                   reinterpret_cast<__ubuf__ uint8_t*>(wqe.GetPhyAddr()), EVENT_ID3,
                                                   [&](uint32_t i) __aicore__ { return dstSlot(first + i); }, burst16);
#ifdef DEEPEP_MEGAMOE_TIMER
                if (window.rows == 0) {
                    window.expert = expert;
                    window.row = row + gFirst;
                }
#endif
                window.peer = static_cast<int32_t>(target);
                window.rows += span;
            } else
#endif
            {
                const auto dst = Peer(target, peer.result);
                MegaMoeTrainTimerPassiveScope local(timer_, MegaMoeTrainTimer::AIV_BW_COMBINE, expert, row + gFirst,
                                                    span, UINT32_MAX, 256, 256, 0, 0,
                                                    target == a.rank ? 0x4232 : 0x4233, target);
                GlobalTensor<uint8_t> gmSrc, gmDst;
                gmSrc.SetGlobalBuffer(src);
                gmDst.SetGlobalBuffer(dst);
                gmSrc.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
                gmDst.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
                MegaMoeImpl::SyncFuncStatic<HardEvent::S_MTE2, EVENT_ID4>();
                MegaMoeImpl::SyncFuncStatic<HardEvent::V_MTE2, EVENT_ID4>();
                SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID4);
                SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID5);
                const uint32_t maxBatch = slotBytes / rowBytes;
                uint32_t bufSlot = 0U;
                for (uint32_t off = 0U; off < span; bufSlot ^= 1U) {
                    const uint32_t batch = span - off < maxBatch ? span - off : maxBatch;
                    const auto ev = bufSlot ? EVENT_ID5 : EVENT_ID4;
                    LocalTensor<uint8_t> buf{TPosition::VECIN, bufSlot * slotBytes, slotBytes};
                    WaitFlag<HardEvent::MTE3_MTE2>(ev);
                    DataCopy(buf, gmSrc[uint64_t(gFirst + off) * rowBytes], batch * rowBytes);
                    SetFlag<HardEvent::MTE2_MTE3>(ev);
                    WaitFlag<HardEvent::MTE2_MTE3>(ev);
                    for (uint32_t j = 0U; j < batch; ++j) {
                        DataCopy(gmDst[dstSlot(first + off + j) * rowBytes], buf[j * rowBytes], rowBytes);
                    }
                    SetFlag<HardEvent::MTE3_MTE2>(ev);
                    off += batch;
                }
                WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID4);
                WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID5);
                MegaMoeImpl::SyncFuncStatic<HardEvent::MTE3_S, EVENT_ID4>();
            }
            first = end;
        }
    }
}

__aicore__ inline LocalTensor<int32_t> FusedTrain::DpMapSlot(uint32_t slot)
{
    static_assert(kDpMapBase + 3U * kDpMapSlotBytes <= 134144U);
    return LocalTensor<int32_t>{TPosition::VECIN, kDpMapBase + slot * kDpMapSlotBytes,
                                kDpMapSlotBytes / sizeof(int32_t)};
}

__aicore__ inline void FusedTrain::LoadDpMaps(uint32_t start, uint32_t rows, LocalTensor<int32_t> maps)
{
    GlobalTensor<int32_t> mapSource;
    mapSource.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(a.maps) + uint64_t(start) * a.mapStride);
    mapSource.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
    const uint32_t bytes = rows * a.mapStride * sizeof(int32_t);
    DataCopyPad(maps, mapSource, DataCopyExtParams{1, bytes, 0, 0, 0},
                DataCopyPadExtParams<int32_t>{false, 0, 0, 0});
}

__aicore__ inline void FusedTrain::SendDpRows(uint32_t start, uint32_t rows, LocalTensor<float> sums,
                                             uint32_t dpSlot, bool mapsReady, uint32_t castMap)
{
    const auto dpEv = dpSlot ? EVENT_ID3 : EVENT_ID2;
    const uint32_t paddedAddr = 135680U + dpSlot * 512U;
    const bool prepared = castMap != UINT32_MAX;
    auto maps = DpMapSlot(prepared ? castMap : (mapsReady ? dpSlot : 0U));
    LocalTensor<bfloat16_t> compact{TPosition::VECOUT, 135168U + dpSlot * 64U, 32};
    LocalTensor<uint16_t> padded{TPosition::VECOUT, paddedAddr, 128};
    if (!mapsReady) {
        SyncFunc<HardEvent::S_MTE2>();
        LoadDpMaps(start, rows, maps);
        SyncFunc<HardEvent::MTE2_S>();
    }

    if (a.topkWeightType) {
        LocalTensor<float> paddedFp32{TPosition::VECOUT, paddedAddr, 64};
        WaitFlag<HardEvent::MTE3_S>(dpEv);
        for (uint32_t row = 0; row < rows; ++row) paddedFp32.SetValue(row * 8U, sums.GetValue(row));
        SyncFunc<HardEvent::S_MTE3>();
        uint32_t lastRank = 0xffffffffU;
        uint64_t remoteBase = 0;
        for (uint32_t row = 0; row < rows; ++row) {
            const uint32_t rank = maps.GetValue(row * a.mapStride);
            if (rank != lastRank) {
                remoteBase = reinterpret_cast<uint64_t>(Peer(rank, 0));
                lastRank = rank;
            }
            const uint64_t route =
                uint64_t(maps.GetValue(row * a.mapStride + 1U)) * a.topk + maps.GetValue(row * a.mapStride + 2U);
            GlobalTensor<float> target;
            target.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(remoteBase + peer.dp + route * 4U));
            target.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
            DataCopyPad(target, paddedFp32[row * 8U], DataCopyExtParams{1, 4, 0, 0, 0});
        }
        SetFlag<HardEvent::MTE3_S>(dpEv);
        return;
    }
    if (!prepared) {
        SyncFunc<HardEvent::S_V>();
        Cast(compact, sums, RoundMode::CAST_RINT, rows);
        SyncFunc<HardEvent::V_S>();
    }
    auto raw = compact.ReinterpretCast<uint16_t>();
    WaitFlag<HardEvent::MTE3_S>(dpEv);
    for (uint32_t row = 0; row < rows; ++row) padded.SetValue(row * 16U, raw.GetValue(row));
    SyncFunc<HardEvent::S_MTE3>();

    uint32_t lastRank = 0xffffffffU;
    uint64_t remoteBase = 0;
    for (uint32_t row = 0; row < rows; ++row) {
        const uint32_t rank = maps.GetValue(row * a.mapStride);
        if (rank != lastRank) {
            remoteBase = reinterpret_cast<uint64_t>(Peer(rank, 0));
            lastRank = rank;
        }
        const uint32_t token = maps.GetValue(row * a.mapStride + 1U);
        const uint32_t slot = maps.GetValue(row * a.mapStride + 2U);
        const uint64_t route = uint64_t(token) * a.topk + slot;
        GlobalTensor<uint16_t> target;
        target.SetGlobalBuffer(reinterpret_cast<__gm__ uint16_t*>(remoteBase + peer.dp + route * 2U));
        target.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
        DataCopyPad(target, padded[row * 16U], DataCopyExtParams{1, 2, 0, 0, 0});
    }
    SetFlag<HardEvent::MTE3_S>(dpEv);
}
