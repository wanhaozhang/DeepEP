// Copyright (c) 2026, FlexBal contributors
#pragma once

#include <cstdint>

#ifndef DEEPEP_MEGAMOE_W8A8_REPLICA_WINDOW
#define DEEPEP_MEGAMOE_W8A8_REPLICA_WINDOW 1
#endif

#ifndef DEEPEP_MEGAMOE_W8A8_REPLICA_COALESCE
#define DEEPEP_MEGAMOE_W8A8_REPLICA_COALESCE 1
#endif

#if defined(__NPU_DEVICE__) || defined(__ASC_NPU_HOST__)
#define MEGAMOE_REPLICA_WINDOW_HD __host_aicore__
#else
#define MEGAMOE_REPLICA_WINDOW_HD
#endif

namespace MegaMoeBalance {

MEGAMOE_REPLICA_WINDOW_HD constexpr bool UseForwardReplicaWindow(uint32_t workers, uint32_t hidden, uint32_t ffn)
{
    return DEEPEP_MEGAMOE_W8A8_REPLICA_WINDOW && workers != 0U && hidden == 3584U && ffn == 1792U;
}

// Merge only contiguous stripes of the same plane inside a single submit
// range. Limit each data GET to 112 KiB per worker. Neither the WQE scratch
// footprint nor the prefix retired by quiet changes.
MEGAMOE_REPLICA_WINDOW_HD constexpr uint32_t ForwardReplicaGetRows(uint32_t ep, uint32_t workers,
                                                                  uint32_t hidden, uint32_t ffn, uint32_t matrix)
{
    if (DEEPEP_MEGAMOE_W8A8_REPLICA_COALESCE && ep == 32U && workers >= 16U &&
        UseForwardReplicaWindow(workers, hidden, ffn)) {
        return matrix ? 1024U : 512U;
    }
    return 256U;
}

struct ForwardReplicaSegment {
    uint32_t offset;
    uint32_t bytes;
};

// All workers use the same submit range. Split data and scale independently
// on 32-byte boundaries, including when the worker count is not a power of two.
MEGAMOE_REPLICA_WINDOW_HD constexpr ForwardReplicaSegment ForwardReplicaSlice(uint32_t bytes, uint32_t worker,
                                                                             uint32_t workers)
{
    const uint32_t blocks = bytes / 32U;
    const uint32_t base = blocks / workers, extra = blocks % workers;
    return {(worker * base + (worker < extra ? worker : extra)) * 32U,
            (base + uint32_t(worker < extra)) * 32U};
}

// Private to one AIV1 weight QP. Only one (slot, projection) can be in
// flight. Its expert stays pinned until the last W2 stripe has retired.
struct ForwardReplicaWindow {
    uint32_t slot;
    int32_t expert = -1;
    uint32_t matrix = 0;
    uint32_t issued = 0;
    uint32_t published = 0;

    // Wait() checks all Cube lines. Cover the token-only lanes too when
    // there are fewer spare weight QPs than Cubes.
    template <class Publish>
    MEGAMOE_REPLICA_WINDOW_HD static inline void PublishLines(uint32_t worker, uint32_t workers,
                                                             uint32_t cubes, Publish publish)
    {
        for (uint32_t line = worker; line < cubes; line += workers) publish(line);
    }

    // Wave ranges are half-open. Ending at (slot, 0) does not consume slot.
    // Before Dispatch only append the currently needed projection's tail.
    // After Dispatch publish it, finish every other dependency of this wave,
    // then overlap one bounded lookahead with the next Dispatch. No weight
    // needed for Combine may still be outstanding at scratch slot reuse.
    template <class Lookup, class Submit, class Retire>
    MEGAMOE_REPLICA_WINDOW_HD inline void Advance(bool beforeDispatch, uint32_t endSlot, uint32_t endRow,
                                                  uint32_t slots, uint32_t ffn, uint32_t hidden,
                                                  Lookup lookup, Submit submit, Retire retire)
    {
        while (slot < slots) {
            if (expert < 0) {
                expert = lookup(slot);
                if (expert < 0) {
                    ++slot;
                    continue;
                }
            }
            const bool needed = slot < endSlot || (slot == endSlot && endRow != 0U);
            const uint32_t rows = matrix ? hidden : ffn;
            if (needed && issued < rows) {
                submit(slot, expert, matrix, issued, rows);
                issued = rows;
            }
            if (beforeDispatch) return;
            if (issued > published) {
                retire(slot, expert, matrix, published, issued);
                published = issued;
            }
            if (published == rows) {
                issued = published = 0;
                if (matrix) {
                    ++slot;
                    expert = -1;
                }
                matrix ^= 1U;
                continue;
            }

            // At H=2F, a W1 stripe includes Gate and Up, so two W1 stripes
            // and eight W2 stripes carry equal data and scale bytes.
            const uint32_t step = (matrix ? 8U : 2U) * 256U;
            const uint32_t end = rows - issued < step ? rows : issued + step;
            submit(slot, expert, matrix, issued, end);
            issued = end;
            return;
        }
    }
};

}  // namespace MegaMoeBalance

#undef MEGAMOE_REPLICA_WINDOW_HD
