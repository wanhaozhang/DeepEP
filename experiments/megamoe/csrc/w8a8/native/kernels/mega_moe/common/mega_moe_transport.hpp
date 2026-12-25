// Copyright (c) 2026, Lu Lu
#pragma once
#include <cstdint>

namespace MegaMoeTransport {
enum Stage : uint32_t {
    ForwardDispatch = 1U,
    ForwardCombine = 2U,
    BackwardRedispatch = 4U,
    BackwardDispatch = 8U,
    BackwardCombine = 16U
};
#ifdef DEEPEP_MEGAMOE_UDMA
constexpr uint32_t kTrainingDefault = ForwardDispatch | ForwardCombine | BackwardRedispatch |
                                     BackwardDispatch | BackwardCombine;
#else
constexpr uint32_t kTrainingDefault = 0;
#endif
constexpr uint32_t kBF16Default = kTrainingDefault;
constexpr uint32_t kW8A8Default = kTrainingDefault;
// Internal launch flags. Public transport masks use only the five stage bits.
constexpr uint32_t kW8A8UdmaTuning = 1U << 5;
constexpr uint32_t kW8A8PhasedDispatch = 1U << 6;
constexpr uint32_t kW8A8UdmaSchedule = 1U << 7;
constexpr uint32_t kLegacyDispatchWindowRows = 24U;
constexpr uint32_t kMaxDispatchRows = 128U;
inline __attribute__((always_inline))
#if defined(__NPU_DEVICE__)
__aicore__
#endif
bool UseW8A8UdmaTuning(uint32_t stages)
{
    return (stages & kW8A8UdmaTuning) != 0;
}

inline __attribute__((always_inline))
#if defined(__NPU_DEVICE__)
__aicore__
#endif
bool UseW8A8UdmaSchedule(uint32_t stages)
{
    return UseW8A8UdmaTuning(stages) && (stages & kW8A8UdmaSchedule);
}

// The producer and every receiver must derive the same wire format from
// launch-wide properties, never from local expert counts or available rows.
inline __attribute__((always_inline))
#if defined(__NPU_DEVICE__)
__aicore__
#endif
bool UseW8A8DirectRows(uint32_t stages)
{
    return UseW8A8UdmaSchedule(stages);
}

// Combine staggering and first-expert gradient sharing target small, node-local EP groups.
inline __attribute__((always_inline))
#if defined(__NPU_DEVICE__)
__aicore__
#endif
bool IsSmallLocalW8A8Group(uint32_t world, uint32_t ranksPerNode)
{
    return world > 1U && world <= 8U && world <= ranksPerNode;
}

// Permute logical GET work only. The physical worker still owns its QP, quiet
// and completion flags. A custom QP plan already defines the lane assignment.
template <class T>
inline __attribute__((always_inline))
#if defined(__NPU_DEVICE__)
__aicore__
#endif
uint32_t W8A8GetSourceWorker(const T& a, uint32_t worker, uint32_t workers, Stage stage)
{
    if (!UseW8A8UdmaSchedule(a.udmaStages) || !(a.udmaStages & stage) || a.dispatchQpPlan ||
        !a.ranksPerNode || a.world <= a.ranksPerNode || (a.ranksPerNode | a.world | workers) % 8U ||
        worker >= workers)
        return worker;
    // One or more sources per worker: every stride of 'workers' starts a
    // complete group of eight. This also permutes whole dY WavePlan lanes.
    if (a.world >= workers) return worker ^ 4U;
    // Multiple workers per source: swap source quartets, keeping the same
    // member within each band (e.g. EP16 with 32 workers swaps by eight).
    if (workers % a.world) return worker;
    const uint32_t quartet = 4U * (workers / a.world);
    return (worker / quartet) % 2U ? worker - quartet : worker + quartet;
}

template <class T>
inline __attribute__((always_inline))
#if defined(__NPU_DEVICE__)
__aicore__
#endif
bool UseTunedDispatchWindow(const T& t)
{
    return t.topkWeightsPrefetch && (t.udmaStages & ForwardDispatch) &&
           UseW8A8UdmaTuning(t.udmaStages);
}

// A naturally wide plan is still fixed-width. Only the training launch can opt in.
template <class T>
inline __attribute__((always_inline))
#if defined(__NPU_DEVICE__)
__aicore__
#endif
bool UsePhasedDispatch(const T& t)
{
    return UseW8A8UdmaSchedule(t.udmaStages) && (t.udmaStages & kW8A8PhasedDispatch) && t.mGroupsPerWave >= 4U &&
           t.scratchWaveSlots == 0U && UseTunedDispatchWindow(t);
}

// Host staging, receive ring and turn share one upper bound, including both edge Waves.
template <class T>
inline __attribute__((always_inline))
#if defined(__NPU_DEVICE__)
__aicore__
#endif
uint32_t TunedDispatchWindowRows(const T& t)
{
    if (!UseW8A8UdmaSchedule(t.udmaStages)) return kLegacyDispatchWindowRows;
    if (UsePhasedDispatch(t)) {
        return (t.mGroupsPerWave * 256U + t.aicNum - 1U) / t.aicNum;
    }
    return t.mGroupsPerWave == 8U ? 64U : 48U;
}
}  // namespace MegaMoeTransport
