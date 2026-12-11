#pragma once
#include "mega_moe_balance_layout.hpp"
namespace MegaMoeBalance {
// Per-rank histogram and its own arrival/counter lines. The pure-vector planner
// must not advance the epochs of the mixed-core weight/gradient kernels.
constexpr uint32_t kRankBlocks = 32;
// Per-lane device cycle stamps for opt-in Timer builds. Keep status as the final word per rank.
#define DEEPEP_RANK_MARKS(X) \
    X(ENTRY) \
    X(ENTRY_INIT) \
    X(VALIDATE_LOCAL) \
    X(VALIDATE_JOIN) \
    X(ADMIT_PUBLISH) \
    X(ADMIT1_LOCAL) \
    X(ADMIT1_SIGNAL) \
    X(ADMIT1_PEER) \
    X(ADMIT1_JOIN) \
    X(ADMIT_CHECK) \
    X(ADMIT2_LOCAL) \
    X(ADMIT2_SIGNAL) \
    X(ADMIT2_PEER) \
    X(ADMIT2_JOIN) \
    X(ADMIT_DONE) \
    X(HIST_BEGIN) \
    X(HIST_CORE) \
    X(HIST_JOIN) \
    X(HIST_PUBLISH) \
    X(PUBLISH_LOCAL) \
    X(PUBLISH_SIGNAL) \
    X(PUBLISH_PEER) \
    X(PUBLISH_JOIN) \
    X(GATHER_DMA) \
    X(INIT_TRANSFERS) \
    X(GATHER_JOIN) \
    X(OWNER_LOAD) \
    X(OWNER_JOIN) \
    X(DEST_QUOTA) \
    X(QUOTA_JOIN) \
    X(EXPERT_ALLOC) \
    X(ALLOC_JOIN) \
    X(REPLICA_MAP) \
    X(SOURCE_QUOTA) \
    X(SOURCE_PREFIX) \
    X(PREFIX_JOIN) \
    X(CURSOR_TOTAL) \
    X(TOTAL_JOIN) \
    X(CURSOR_PREFIX) \
    X(CURSOR_JOIN) \
    X(ROUTE_IDS) \
    X(RETIRE_LOCAL) \
    X(RETIRE_SIGNAL) \
    X(RETIRE_PEER) \
    X(RETIRE_JOIN)
enum RankMark {
#define DEEPEP_RANK_ENUM(name) name,
    DEEPEP_RANK_MARKS(DEEPEP_RANK_ENUM)
#undef DEEPEP_RANK_ENUM
    kRankMarkCount
};
constexpr int kRankTimerInts = 2 * kRankBlocks * kRankMarkCount;

struct RankWindow {
    uint32_t counters, counts, admission, bytes;
#if defined(__NPU_DEVICE__) || defined(__ASC_NPU_HOST__)
    __host_aicore__
#endif
    constexpr RankWindow(uint32_t ranks, uint32_t home)
        : counters(ranks * 64), counts(counters + kRankBlocks * 64),
          admission(Align(counts + ranks * home * sizeof(int32_t), 64)), bytes(admission + 64) {}
};
// The prior eight-peer ABI reserved a histogram for the maximum home count.
constexpr uint32_t kRankWindowBytes = RankWindow(8, kMaxHomeExperts).bytes;
struct RankWorkspace {
    int sources, prefix, balance, transfers, alloc, boundaries, slots, coreCounts, status, size;
#if defined(__NPU_DEVICE__) || defined(__ASC_NPU_HOST__)
    __host_aicore__
#endif
    constexpr explicit RankWorkspace(int e, int ranks = 8)
        : sources(0), prefix(ranks*e), balance(prefix+e), transfers(balance+ranks),
          alloc(transfers+ranks*ranks), boundaries(alloc+ranks*e), slots(boundaries+ranks*e),
          coreCounts(slots+ranks*e), status(coreCounts+56*(e+8)), size(status+ranks) {}
};
} // namespace MegaMoeBalance
