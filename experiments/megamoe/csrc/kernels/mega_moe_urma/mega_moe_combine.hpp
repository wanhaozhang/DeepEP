#pragma once

#include "kernel_operator.h"
#include "shmem.h"
#include "../mega_moe/common/mega_moe_forward_combine_peers.hpp"

namespace MegaMoeUrma {

// One AIV owns this QP. Deferred sends retain their source until the peer is drained.
template <bool WaitForCompletion = true>
__aicore__ inline void PutSpan(__gm__ uint8_t* symmetricDst, __gm__ uint8_t* src, uint32_t bytes, int peer, uint32_t qp)
{
    aclshmemx_udma_qp_put_nbi<uint8_t, PIPE_S>(symmetricDst, src, nullptr, bytes, peer, qp);
    if constexpr (WaitForCompletion) aclshmemx_udma_qp_quiet(peer, qp);
}

template <bool Wide>
__aicore__ inline void DrainForwardPeers(MegaMoeImpl::ForwardCombinePendingPeers& pending, uint32_t qp)
{
    for (uint32_t word = 0; word < (Wide ? 2U : 1U); ++word) {
        uint64_t mask = pending.words[word];
        while (mask != 0ULL) {
            const uint32_t peer = word * MegaMoeImpl::ForwardCombinePendingPeers::kWordBits +
                                  static_cast<uint32_t>(__builtin_ctzll(mask));
            aclshmemx_udma_qp_quiet(static_cast<int>(peer), qp);
            mask &= mask - 1ULL;
        }
        pending.words[word] = 0ULL;
    }
}

// Dispatch and Combine share the AIV/QP. Submit any partial batch
// before returning to Dispatch, and drain before releasing the source rows.
template <bool WaitForCompletion = true, class DestinationRow>
__aicore__ inline void PutForwardRows(__gm__ uint8_t* dst, __gm__ uint8_t* src, uint32_t rows, uint32_t rowBytes,
                                      int peer, uint32_t qp, __ubuf__ uint8_t* wqeScratch, DestinationRow destinationRow,
                                      bool burst8 = false)
{
    // One 64-byte WQE per non-contiguous span. The caller validates the
    // larger UB reservation. Every batch ends within this peer/QP run.
    const uint32_t batchWqes = burst8 ? 8U : 4U;
    aclshmemx_submit_state_t pending{};
    for (uint32_t first = 0; first < rows;) {
        const uint64_t target = destinationRow(first);
        uint32_t end = first + 1;
        while (end < rows && destinationRow(end) == target + end - first) ++end;
        auto* destination = dst + target * rowBytes;
        auto* source = src + uint64_t(first) * rowBytes;
        const uint32_t bytes = (end - first) * rowBytes;
        if (!wqeScratch || (pending.pending_count == 0U && end == rows)) {
            aclshmemx_udma_qp_put_nbi<uint8_t, PIPE_S>(destination, source, nullptr, bytes, peer, qp);
        } else if (pending.pending_count + 1U == batchWqes || end == rows) {
            aclshmemx_udma_qp_put_nbi<uint8_t>(destination, source, wqeScratch, bytes, peer, qp, EVENT_ID7,
                                               aclshmemx_submit_t(pending));
        } else {
            aclshmemx_udma_qp_put_nbi<uint8_t>(destination, source, wqeScratch, bytes, peer, qp, EVENT_ID7,
                                               aclshmemx_defer_t(pending));
        }
        first = end;
    }
    if constexpr (WaitForCompletion) {
        aclshmemx_udma_qp_quiet(peer, qp);
    }
}

template <bool WaitForCompletion = true, class DestinationRow>
__aicore__ inline void PutIndexedRows(__gm__ uint8_t* symmetricDst, __gm__ uint8_t* src, uint32_t rows,
                                      uint32_t rowBytes, uint32_t sendBytes, int peer, uint32_t qp, __ubuf__ uint8_t* scratch,
                                      uint32_t eventId, DestinationRow destinationRow)
{
    constexpr uint32_t batchWqes = 8;
    const bool coalesce = (sendBytes == rowBytes);
    aclshmemx_submit_state_t state{};
    uint32_t queued = 0;
    for (uint32_t i = 0; i < rows;) {
        const uint64_t dstStart = destinationRow(i);
        uint32_t run = 1U;
        if (coalesce) {
            while (i + run < rows && destinationRow(i + run) == dstStart + run) ++run;
        }
        auto* dst = symmetricDst + dstStart * rowBytes;
        auto* source = src + uint64_t(i) * rowBytes;
        const uint32_t bytes = coalesce ? (run * rowBytes) : sendBytes;
        i += run;
        ++queued;
        if (i == rows || queued == batchWqes) {
            aclshmemx_udma_qp_put_nbi<uint8_t>(dst, source, scratch, bytes, peer, qp, eventId,
                                               aclshmemx_submit_t(state));
            state = {};
            queued = 0;
        } else {
            aclshmemx_udma_qp_put_nbi<uint8_t>(dst, source, scratch, bytes, peer, qp, eventId,
                                               aclshmemx_defer_t(state));
        }
    }
    if constexpr (WaitForCompletion) aclshmemx_udma_qp_quiet(peer, qp);
}

}  // namespace MegaMoeUrma
