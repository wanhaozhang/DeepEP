// Copyright (c) 2026, FlexBal contributors
#pragma once

#include "mega_moe_w8a8_backward_params.hpp"
#include "mega_moe_w8a8_dz_ready.hpp"

#ifndef DEEPEP_MEGAMOE_W8A8_SPLIT_DW2_READY
#define DEEPEP_MEGAMOE_W8A8_SPLIT_DW2_READY 1
#endif

#if defined(__NPU_DEVICE__) || defined(__ASC_NPU_HOST__)
#define MEGAMOE_DW2_READY_HD __host_aicore__
#else
#define MEGAMOE_DW2_READY_HD
#endif

namespace MegaMoeTrainW8A8 {

// One policy for the dY producer and both dW2 consumers. Zero lines mean
// that D_WGRAD_READY must already imply DZ_DONE for this nonempty slot.
MEGAMOE_DW2_READY_HD constexpr ProducerReadyLines Dw2CubeDzLines(const TrainParams& a, uint32_t expert,
                                                                uint32_t vectors, bool ep32VectorPath, bool aggregate)
{
    // EP32 can check the one aggregated Hp/dZ completion line on Cube for
    // every slot, leaving replay lanes free to start the next expert.
    if (DEEPEP_MEGAMOE_W8A8_SPLIT_DW2_READY && ep32VectorPath && aggregate && vectors == 64 &&
        a.tokens == 4096 && a.topk == 8 && a.experts == 16 && a.shared.f == a.ffn && !a.fp32WeightGrad)
        return DzDoneLines(true, vectors);
    return Dw2DzDoneLines(expert, aggregate, vectors);
}

}  // namespace MegaMoeTrainW8A8

#undef MEGAMOE_DW2_READY_HD
