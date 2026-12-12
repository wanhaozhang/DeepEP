// Copyright (c) 2026, FlexBal contributors
#pragma once

#include <cstdint>

#ifndef DEEPEP_MEGAMOE_W8A8_OVERLAP_DP
#define DEEPEP_MEGAMOE_W8A8_OVERLAP_DP 1
#endif
#ifndef DEEPEP_MEGAMOE_W8A8_GROUPED_DP
#define DEEPEP_MEGAMOE_W8A8_GROUPED_DP 1
#endif
#ifndef DEEPEP_MEGAMOE_W8A8_DZ_128
#define DEEPEP_MEGAMOE_W8A8_DZ_128 1
#endif

#if defined(__NPU_DEVICE__) || defined(__ASC_NPU_HOST__)
#define MEGAMOE_VECTOR_PIPE_HD __host_aicore__
#else
#define MEGAMOE_VECTOR_PIPE_HD
#endif

namespace MegaMoeTrainW8A8 {

struct DpUb {
    static constexpr uint32_t batch = 8;
    static constexpr uint32_t products = 4096;
    static constexpr uint32_t gate = 65536;
    static constexpr uint32_t alternate = 96 * 1024;
    static constexpr uint32_t maps = 128 * 1024;
    static constexpr uint32_t sums = 134144;
    static constexpr uint32_t compact = 135168;
    static constexpr uint32_t padded = 135680;
    static constexpr uint32_t slot = 512;
    static constexpr uint32_t sendShift = 64 * 1024;
    static constexpr uint32_t end = padded + 2 * slot + sendShift;
};
static_assert(DpUb::products + 1792 * DpUb::batch * sizeof(float) <= DpUb::gate);
static_assert(DpUb::alternate + (DpUb::alternate - DpUb::products) <= DpUb::maps + DpUb::sendShift);
static_assert(DpUb::maps + DpUb::batch * 8 * sizeof(int32_t) <= DpUb::sums);
static_assert(DpUb::sums + DpUb::batch * sizeof(float) <= DpUb::compact);
static_assert(DpUb::compact + 32 * sizeof(uint16_t) <= DpUb::padded);
static_assert(DpUb::batch * 32 <= DpUb::slot);

// Cached F1792 products leave the Gate bank free for the next batch.
// Keep all eight ReduceTopkGradGroupedRow results live until one V -> S
// handoff. Each row owns left, right, 33 sums blocks and one group block.
struct GroupedDpUb {
    static constexpr uint32_t alternate = DpUb::gate;
    static constexpr uint32_t scratch = alternate + (DpUb::gate - DpUb::products);
    static constexpr uint32_t rowBytes = 2U * 896U * sizeof(float) + (33U + 1U) * 32U;

    MEGAMOE_VECTOR_PIPE_HD static constexpr bool Supports(uint32_t width, uint32_t stripesPerGroup)
    {
        return DEEPEP_MEGAMOE_W8A8_GROUPED_DP &&
               (width == 128 || width == 256 || width == 448 || width == 896) && width * stripesPerGroup == 1792;
    }

    MEGAMOE_VECTOR_PIPE_HD static constexpr uint32_t Sums(uint32_t width)
    {
        // The four supported widths are already 32-byte aligned.
        return scratch + 2U * width * sizeof(float);
    }
};
static_assert(GroupedDpUb::scratch + DpUb::batch * GroupedDpUb::rowBytes <= DpUb::maps + DpUb::sendShift);

// At a dX poll boundary neither input bank may hold a prefetched dP batch.
// Full-row local dX and the UDMA WQE scratch reuse those two banks.
struct DpWindow {
    static constexpr uint32_t batches = 4;
    uint32_t remaining = batches;

    MEGAMOE_VECTOR_PIPE_HD constexpr bool PollAfterBatch(bool hasNext)
    {
        if (!hasNext || --remaining) return false;
        remaining = batches;
        return true;
    }
};

MEGAMOE_VECTOR_PIPE_HD constexpr bool FullDzTokenTile(uint32_t rows, uint32_t columns)
{
    return DEEPEP_MEGAMOE_W8A8_DZ_128 && rows == 128 && columns == 256;
}

}  // namespace MegaMoeTrainW8A8

#undef MEGAMOE_VECTOR_PIPE_HD
