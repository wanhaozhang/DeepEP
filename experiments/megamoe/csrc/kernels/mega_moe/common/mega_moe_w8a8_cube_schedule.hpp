// Copyright (c) 2026, FlexBal contributors
#pragma once

#include <cstdint>

#if defined(__NPU_DEVICE__) || defined(__ASC_NPU_HOST__)
#define MEGAMOE_CUBE_HD __host_aicore__
#else
#define MEGAMOE_CUBE_HD
#endif

#ifndef DEEPEP_MEGAMOE_W8A8_LOCAL_DW1
#define DEEPEP_MEGAMOE_W8A8_LOCAL_DW1 1
#endif
#ifndef DEEPEP_MEGAMOE_W8A8_OWNER_DX
#define DEEPEP_MEGAMOE_W8A8_OWNER_DX 1
#endif
#ifndef DEEPEP_MEGAMOE_W8A8_OWNER_DX_BATCH
#define DEEPEP_MEGAMOE_W8A8_OWNER_DX_BATCH 4
#endif
#ifndef DEEPEP_MEGAMOE_W8A8_ROTATE_200B
#define DEEPEP_MEGAMOE_W8A8_ROTATE_200B 1
#endif

namespace MegaMoeTrainW8A8 {

constexpr uint32_t kOwnerDxBatch = DEEPEP_MEGAMOE_W8A8_OWNER_DX_BATCH;
static_assert(kOwnerDxBatch == 2 || kOwnerDxBatch == 4 || kOwnerDxBatch == 8);
constexpr uint32_t kOwnerDxCols = 3584 / 256;
constexpr uint32_t kDw1Tiles200B = (2 * 1792 / 256) * kOwnerDxCols;

// A Cube owns at most seven dW1 tiles per physical expert on P2 Small.
// Keep one prefix per expert. Probing is side-effect free: a dispatch row
// can become ready between picking a donor and actually running its tile.
struct PriorityDw1Prefixes {
    static_assert((kDw1Tiles200B + 31U) / 32U <= 7U);
    uint64_t retired = 0;

    MEGAMOE_CUBE_HD constexpr uint32_t Resume(uint32_t e, uint32_t first) const
    {
        return e < 16U ? first + 32U * uint32_t((retired >> (3U * e)) & 7U) : first;
    }

    MEGAMOE_CUBE_HD constexpr void Retire(uint32_t e)
    {
        retired += uint64_t(1) << (3U * e);
    }
};

// Each Cube has a single monotonically increasing local prefix. When priority
// work drains, the regular dW1 queue takes over at this exact expert and tile.
struct LocalDw1Cursor {
    uint32_t expert = 0, job = UINT32_MAX, xReady = 0;

    MEGAMOE_CUBE_HD constexpr void NextExpert()
    {
        ++expert;
        job = UINT32_MAX;
        xReady = 0;
    }

    MEGAMOE_CUBE_HD constexpr void RetireTile()
    {
        job += 32U;
        if (job >= kDw1Tiles200B) NextExpert();
    }

    MEGAMOE_CUBE_HD constexpr uint32_t Resume(uint32_t slot, uint32_t first) const
    {
        return slot == expert && job != UINT32_MAX ? job : first;
    }
};

// dW2 and dW1 have respectively 2 and 4 extra 256x256 tiles on 32 Cubes.
// Give the five largest padded K values separate groups of six. Traverse
// backwards from Cube 31 for the next five, pairing smaller K with larger K.
MEGAMOE_CUBE_HD constexpr uint32_t WeightStart200B(uint32_t cube, uint32_t order, bool dw1)
{
    const uint32_t phase = order % 10U;
    const uint32_t offset = (phase < 5 ? 6U * phase : 56U - 6U * phase) + (dw1 ? 2U : 0U);
    return (cube + 32U - offset) % 32U;
}

}  // namespace MegaMoeTrainW8A8

#undef MEGAMOE_CUBE_HD
