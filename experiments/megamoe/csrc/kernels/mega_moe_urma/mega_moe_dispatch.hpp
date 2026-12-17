#pragma once

#include <cstdint>
#include "kernel_operator.h"
#include "shmem.h"

namespace MegaMoeUrma {

// Forward GET and deferred Combine PUT share a QP and use the scalar WQE writer.
// Coalesce contiguous source-row runs into single multi-row UDMA WQEs.
template <class SourceRow>
__aicore__ inline void GetForwardRows(__gm__ uint8_t* destination, __gm__ uint8_t* symmetricSource, uint32_t rows,
                                     uint32_t rowBytes, int peer, uint32_t qp, SourceRow sourceRow)
{
    for (uint32_t row = 0; row < rows;) {
        const uint64_t srcStart = sourceRow(row);
        uint32_t run = 1U;
        while (row + run < rows && sourceRow(row + run) == srcStart + run) ++run;
        aclshmemx_udma_qp_get_nbi<uint8_t, PIPE_S>(
            destination + uint64_t(row) * rowBytes, symmetricSource + srcStart * rowBytes,
            nullptr, run * rowBytes, peer, qp);
        row += run;
    }
    if (rows != 0U) aclshmemx_udma_qp_quiet(peer, qp);
}

// Pull one peer's rows into the caller's contiguous expert-row slice. sourceRow(i)
// returns a token index in that peer's symmetric payload. The caller owns the
// (peer, qp) queue and supplies 64 * RowsPerBatch bytes of WQE scratch and a
// free event ID. RowsPerBatch must be smaller than the configured SQ depth.
// When paired data and scale reads use the same peer/QP, the scale pass drains both.
template <uint32_t RowsPerBatch, bool WaitForCompletion = true, class SourceRow>
__aicore__ inline void GetIndexedRows(__gm__ uint8_t* destination, __gm__ uint8_t* symmetricSource, uint32_t rows,
                                      uint32_t rowBytes, int peer, uint32_t qp, __ubuf__ uint8_t* scratch,
                                      uint32_t eventId, SourceRow sourceRow)
{
    static_assert(RowsPerBatch > 0);
    aclshmemx_submit_state_t state{};
    uint32_t queued = 0;
    for (uint32_t row = 0; row < rows;) {
        const uint64_t srcStart = sourceRow(row);
        uint32_t run = 1U;
        while (row + run < rows && sourceRow(row + run) == srcStart + run) ++run;
        auto* dst = destination + uint64_t(row) * rowBytes;
        auto* src = symmetricSource + srcStart * rowBytes;
        const uint32_t bytes = run * rowBytes;
        row += run;
        ++queued;
        if (row == rows || queued == RowsPerBatch) {
            aclshmemx_udma_qp_get_nbi<uint8_t>(dst, src, scratch, bytes, peer, qp, eventId,
                                               aclshmemx_submit_t(state));
            state = {};
            queued = 0;
        } else {
            aclshmemx_udma_qp_get_nbi<uint8_t>(dst, src, scratch, bytes, peer, qp, eventId,
                                               aclshmemx_defer_t(state));
        }
    }
    // Local GET completion. The stage publishes its existing ready flag after
    // completing any local conversion (MXFP8 data and scale for W8A8 dHp).
    if constexpr (WaitForCompletion) {
        if (rows != 0) aclshmemx_udma_qp_quiet(peer, qp);
    }
}


// The two planes consume the same source index and share the peer/QP and completion.
// Scratch holds at most 32 WQEs, with no unsubmitted state crossing a call.
template <bool WaitForCompletion = true, class SourceRow>
__aicore__ inline void GetIndexedMxRows(__gm__ uint8_t* dataDst, __gm__ uint8_t* scaleDst,
                                       __gm__ uint8_t* dataSrc, __gm__ uint8_t* scaleSrc, uint32_t rows,
                                       uint32_t dataBytes, int peer, uint32_t qp, __ubuf__ uint8_t* scratch,
                                       uint32_t event, SourceRow sourceRow)
{
    constexpr uint32_t pairsPerSubmit = 16;
    const uint32_t scaleBytes = dataBytes / 32U;
    aclshmemx_submit_state_t state{};
    uint32_t queued = 0;
    for (uint32_t row = 0; row < rows;) {
        const uint64_t tokenStart = sourceRow(row);
        uint32_t run = 1U;
        while (row + run < rows && sourceRow(row + run) == tokenStart + run) ++run;
        const uint32_t dBytes = run * dataBytes;
        const uint32_t sBytes = run * scaleBytes;
        aclshmemx_udma_qp_get_nbi<uint8_t>(dataDst + uint64_t(row) * dataBytes,
            dataSrc + tokenStart * dataBytes, scratch, dBytes, peer, qp, event, aclshmemx_defer_t(state));
        auto* dst = scaleDst + uint64_t(row) * scaleBytes;
        auto* src = scaleSrc + tokenStart * scaleBytes;
        row += run;
        ++queued;
        if (row == rows || queued == pairsPerSubmit) {
            aclshmemx_udma_qp_get_nbi<uint8_t>(dst, src, scratch, sBytes, peer, qp, event,
                                               aclshmemx_submit_t(state));
            state = {};
            queued = 0;
        } else {
            aclshmemx_udma_qp_get_nbi<uint8_t>(dst, src, scratch, sBytes, peer, qp, event,
                                               aclshmemx_defer_t(state));
        }
    }
    if constexpr (WaitForCompletion) {
        if (rows) aclshmemx_udma_qp_quiet(peer, qp);
    }
}

}  // namespace MegaMoeUrma
