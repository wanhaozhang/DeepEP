#pragma once

#include <cstdlib>
#include <string_view>

#include <c10/util/Exception.h>

#include "kernels/mega_moe/common/mega_moe_transport.hpp"

namespace deepep::megamoe_native {

inline uint32_t W8A8TrainingTransport(uint32_t stages)
{
    stages &= ~(MegaMoeTransport::kW8A8UdmaTuning | MegaMoeTransport::kW8A8PhasedDispatch |
                MegaMoeTransport::kW8A8UdmaSchedule);
#ifdef DEEPEP_MEGAMOE_UDMA
    const auto enabled = [](const char* name) {
        const char* env = std::getenv(name);
        const std::string_view value = env ? env : "1";
        TORCH_CHECK(value == "0" || value == "1", name, " must be 0 or 1");
        return value == "1";
    };
    const bool tuning = enabled("DEEPEP_MEGAMOE_W8A8_UDMA_TUNING");
    const bool schedule = enabled("DEEPEP_MEGAMOE_W8A8_UDMA_SCHEDULE");
    if (tuning) {
        stages |= MegaMoeTransport::kW8A8UdmaTuning;
        if (schedule) stages |= MegaMoeTransport::kW8A8UdmaSchedule;
    }
#endif
    return stages;
}

// Both symmetric payloads and each expert's dY/dX scratch have 2*H bytes
// per row. Preserve the logical H and H/32 widths inside each aligned row.
inline uint32_t W8A8MxRowBytes(uint32_t stages, MegaMoeTransport::Stage stage, uint32_t hidden, bool bf16)
{
    if (!MegaMoeTransport::UseW8A8DirectRows(stages) || !(stages & stage) || bf16 ||
        hidden < 1024U || hidden > 8192U || hidden % 64U) return 0;
    return (hidden + hidden / 32U + 127U) & ~127U;
}

// A Gate/Up pair is one job. Grow a Wave only within its current GMM1
// round budget, looking for an exact divisor of the nominal expert load.
// A dense workspace may join two interior Waves if this saves an AIC round.
template <class T>
inline void ConfigureW8A8Dispatch(T& t)
{
    const uint32_t groups = t.mGroupsPerWave;
    if (groups < 2U || groups % 2U || !t.aicNum || !t.moeExpertPerRank || t.scratchWaveSlots ||
        !MegaMoeTransport::UseW8A8UdmaSchedule(t.udmaStages) || !MegaMoeTransport::UseTunedDispatchWindow(t)) return;
    const uint64_t jobs = (uint64_t(t.hiddenDim) / 2U + 255U) / 256U;
    const uint64_t down = (uint64_t(t.h) + 255U) / 256U;
    const uint64_t rows = uint64_t(t.bs) * t.topK;
    const uint64_t unit = uint64_t(t.moeExpertPerRank) * 256U;
    const auto rounds = [&](uint64_t n) { return (n + t.aicNum - 1U) / t.aicNum; };
    const uint64_t budget = rounds(groups * jobs) * t.aicNum;
    const uint32_t limit = MegaMoeTransport::kMaxDispatchRows * t.aicNum / 256U;
    if (!rows || !jobs || !down) return;
    for (uint32_t edge = groups; edge <= limit && edge * jobs <= budget; edge += 2U) {
        if (rows % (unit * edge)) continue;
        t.mGroupsPerWave = edge;
        const uint32_t steady = 2U * edge;
        if (steady <= limit && rows % (unit * steady) == 0U &&
            (rounds(steady * jobs) < 2U * rounds(edge * jobs) || rounds(steady * down) < 2U * rounds(edge * down))) {
            t.mGroupsPerWave = steady;
            t.udmaStages |= MegaMoeTransport::kW8A8PhasedDispatch;
        }
        return;
    }
}

}  // namespace deepep::megamoe_native
