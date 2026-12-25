// Copyright (c) 2026, FlexBal contributors
#pragma once
#include "csrc/kernels/common/mega_moe_peer_rows.hpp"
#include "mega_moe_transport.hpp"

#if defined(__NPU_DEVICE__) || defined(__ASC_NPU_HOST__)
#define MEGAMOE_PEER_CUT_HD __host_aicore__
#else
#define MEGAMOE_PEER_CUT_HD
#endif

namespace MegaMoeImpl {

// Scan the complete peer prefix for this slot. Preserve the
// canonical cut, including the partial last round in interleaved peer order.
template <uint32_t Peers, class Counts>
MEGAMOE_PEER_CUT_HD inline PeerRowCut ForwardPeerCut(const Counts& counts, const PeerRowLimits& limits,
                                                       uint32_t rows)
{
    if (rows == 0U) return {0U, 0U};
    if (rows >= limits.total) return {limits.maximum, 0U};
    uint32_t round = rows / Peers;
    if (uint64_t(rows) <= uint64_t(limits.minimum) * Peers) return {round, rows % Peers};
    const uint32_t base = counts.expertRankBegin;
    const uint32_t before = base ? uint32_t(counts.prefix.GetValue(base - 1U)) : 0U;
    for (;;) {
        // A contiguous scan of the existing prefix needs one UB read
        // per peer. Do not reload the preceding boundary for each count.
        uint32_t used = 0U, active = 0U, previous = before;
        for (uint32_t peer = 0U; peer < Peers; ++peer) {
            const uint32_t next = uint32_t(counts.prefix.GetValue(base + peer));
            const uint32_t count = next - previous;
            previous = next;
            used += count < round ? count : round;
            active += uint32_t(count > round);
        }
        // F(q) = sum min(count, q). Initially F(q) <= rows, and the
        // next t rounds add at most active*t. Thus each jump is safe,
        // used fits in uint32, and active > 0 since rows < total.
        const uint32_t left = rows - used;
        if (left < active) return {round, left};
        round += left / active;
    }
}

// Scalar state local to one AIV1 and one count-table epoch. The two
// frontloaded bands can be nonadjacent. Reuse the consumed prefix only
// if the next range starts past the last fully traversed peer, otherwise
// replay from the immutable slice cuts (including on a reverse visit).
struct ForwardPeerCutCache {
    uint32_t expert = UINT32_MAX, begin = 0U, end = 0U;
    PeerTransferState initial{}, resume{};

    template <class Counts>
    MEGAMOE_PEER_CUT_HD inline const PeerTransferState* Prepare(
        const Counts& counts, const PeerRowLimits& limits, uint32_t slot, uint32_t first, uint32_t last,
        uint32_t ownedBegin, uint32_t peers)
    {
        if (expert != slot || begin != first || end != last) {
            const auto cut = [&](uint32_t rows) {
                return peers == 32U ? ForwardPeerCut<32U>(counts, limits, rows)
                                    : ForwardPeerCut<64U>(counts, limits, rows);
            };
            const PeerRowCut left = expert == slot && end == first ? initial.end
                                                                  : cut(first);
            initial = {left, cut(last), 0U, first};
            resume = initial;
            expert = slot;
            begin = first;
            end = last;
            return &initial;
        }
        return resume.destination <= ownedBegin ? &resume : &initial;
    }
};

MEGAMOE_PEER_CUT_HD inline bool UseForwardPeerCut(uint32_t mode, uint32_t peers, uint32_t ranksPerNode,
                                                  const PeerRowLimits& limits, uint32_t first, uint32_t last)
{
    constexpr uint32_t required = MegaMoeTransport::kFlexDirectRows | MegaMoeTransport::kFlexPeerCut;
    return (mode & required) == required && (peers == 32U || peers == 64U) && ranksPerNode == 8U &&
           !CanUseRegularPeerSlice(limits, peers, first, last);
}

}  // namespace MegaMoeImpl
#undef MEGAMOE_PEER_CUT_HD
