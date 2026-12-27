// Copyright (c) 2026, Lu Lu
#pragma once

#include <cstdint>

namespace MegaMoeImpl {

constexpr uint32_t kSharedActivationRows = 512;
constexpr uint32_t kSharedDownRows = 128;
constexpr uint32_t kSharedDownColumns = 256;
constexpr uint32_t kBf16SharedDownRows = kSharedDownRows;
constexpr uint32_t kBf16SharedDownColumns = kSharedDownColumns;

#if defined(__NPU_DEVICE__) || defined(__ASC_NPU_HOST__)
__host_aicore__
#endif
inline constexpr uint32_t SharedActivationChunks(uint32_t rows)
{
    return 1 + (rows - 1) / kSharedActivationRows;
}

#if defined(__NPU_DEVICE__) || defined(__ASC_NPU_HOST__)
__host_aicore__
#endif
inline constexpr uint32_t SharedDownRowGroups(uint32_t rows)
{
    return 1 + (rows - 1) / kSharedDownRows;
}

// One dense local MLP. Gate and Up are separate [M,F] planes.
struct SharedBF16Args {
    uint64_t x, w1, w2, gateUp, activation, output;
    uint64_t dy, dh, dz, dx, dw1, dw2;
    uint64_t forwardFlags;
    uint32_t m, h, f, recompute;
    float limit;
    uint32_t megatron;
    uint32_t separateOutput;  // Shared Y and dX have independent destinations.
    uint32_t fp32WeightGrad;  // Shared dW1/dW2 only; activations and dX remain BF16.
};

}  // namespace MegaMoeImpl
