// Copyright (c) 2026, FlexBal contributors
// Host-only. Build with a C++17 compiler and -I experiments/megamoe/csrc.
#include <algorithm>
#include <cassert>
#include <cstdint>
#include <iostream>
#include <random>
#include <vector>

#include "kernels/mega_moe/common/mega_moe_gradient_tiles.hpp"
#include "kernels/mega_moe/common/mega_moe_w8a8_early_dx.hpp"
#include "kernels/mega_moe/common/mega_moe_w8a8_vector_pipeline.hpp"

namespace {
using namespace MegaMoeTrainW8A8;

// The shifted dY payload of a hot home includes both MX data and scales.
// A complete row of dX may be written early only outside both intervals.
void CheckDxAliasing()
{
    constexpr uint64_t h = 3584;
    for (uint32_t m = 1; m <= 78080; m += 13) {
        const auto groups = (m + 255U) / 256U;
        for (uint32_t shifted : {0U, m * 31U / (64U * 256U)}) {
            const uint64_t dy = shifted * 256U * h * 2U;
            const uint64_t end = dy + m * h + m * h / 32;
            assert(end <= m * h * 2U);
            for (uint32_t i = 0; i < groups; ++i) {
                const uint64_t first = i * 256U * h * 2U;
                const uint64_t last = std::min((i + 1U) * 256U, m) * h * 2U;
                // A shifted hot home deliberately leaves any disjoint
                // partial suffix to its normal post-dY row-first drain.
                const bool early = FlexDxAliasFree(m, h, i, shifted);
                assert(!early || last <= dy || first >= end);
                assert(early == (shifted ? last <= dy : first >= end));
            }
        }
    }
}

// Simulate a slow head, then progressively unblock it. Check both the
// hot-home order and the staggered peer order on odd and even group counts.
void CheckDxWindow()
{
    for (uint32_t groups = 1; groups <= 305; ++groups) {
        for (uint32_t rank = 0; rank < 32; ++rank) {
            for (bool hot : {false, true}) {
                FlexDxWindow cursor;
                std::vector<bool> sent(groups);
                uint32_t head = 0;
                for (uint32_t iter = 0; iter < groups; ++iter) {
                    const uint32_t start = (rank + iter) % FlexDxWindow::depth;
                    for (uint32_t j = 0; j < FlexDxWindow::depth; ++j) {
                        const uint32_t i = (start + j) % FlexDxWindow::depth;
                        if (head + i >= groups || cursor.Done(i)) continue;
                        const auto tile = FlexDxWindow::Tile(head + i, groups, rank, hot);
                        assert(tile < groups && !sent[tile]);
                        sent[tile] = true;
                        cursor.Retire(head, i);
                        break;
                    }
                    assert(head == groups || !cursor.Done(0));
                }
                assert(head == groups && !cursor.sent);
            }
        }
    }
}

void CheckDpPages()
{
    std::mt19937 rng(20261214);
    for (uint32_t i = 0; i < 1200; ++i) {
        const uint32_t total = i < 32 ? i : rng() % 78081U;
        const uint32_t home = i % 7 == 0 ? 0 : i % 5 == 0 ? total : rng() % (total + 1U);
        std::vector<bool> seen(total);
        uint32_t hits = 0;
        for (uint32_t worker = 0; worker < FlexDpPages::workers; ++worker) {
            FlexDpPages pages;
            pages.Init(home);
            const uint32_t offset = worker * DpUb::batch;
            const auto visit = [&](uint32_t row) {
                assert(row % 256U == offset);
                for (uint32_t r = row; r < std::min(row + DpUb::batch, total); ++r) {
                    assert(!seen[r]);
                    seen[r] = true;
                    ++hits;
                }
            };
            for (uint32_t count = rng() % 80U; count; --count) {
                const auto first = pages.Candidate(home, total);
                if (first == UINT32_MAX) break;
                const auto end = first + FlexDpPages::rows;
                assert(first % 1024U == 0 && end <= total && (end <= home || first >= home));
                for (uint32_t row = first + offset; row < end; row += 256U) visit(row);
                pages.Commit(first);
            }
            for (uint32_t row = pages.TailRow(0) + offset; row < total; row = pages.TailRow(row + 256U))
                visit(row);
        }
        assert(hits == total);
    }
}

void CheckHandoff()
{
    constexpr uint32_t workers = 32;
    for (uint32_t limit : {1U, 31U, 32U, 33U, 196U, 392U}) {
        for (uint32_t worker = 0; worker < workers; ++worker) {
            for (uint32_t head = worker; head <= limit + workers; head += workers) {
                // The head is the oldest hole. All other eight-bit completion
                // patterns must stay with the original lane after splitting.
                for (uint32_t mask = 0; mask < 256U; mask += 2U) {
                    const auto mid = MegaMoeBalance::OwnerAssistCut(head, limit, mask, workers);
                    assert(mid == limit || (mid > head && mid < limit && mid % workers == worker));
                    for (uint32_t bit = 1; bit < 8; ++bit) {
                        const auto tile = head + bit * workers;
                        if ((mask & (1U << bit)) && tile < limit) assert(tile < mid);
                    }
                    if (head == worker && limit == 196U && mask == 0) assert(mid < limit);
                }
            }
        }
    }
}
}  // namespace

static void CheckOwnerRotation()
{
    using namespace MegaMoeBalance;
    constexpr uint32_t dw1 = GradientTilesPerPlane(3584, 3584);
    constexpr uint32_t dw2 = GradientTilesPerPlane(3584, 1792);
    static_assert(dw1 == 392 && dw2 == 196);
    for (uint32_t active = 1; active <= 8; ++active) {
        for (uint32_t first : {dw1, dw2}) {
            uint32_t lanes[32], loads[32]{};
            for (uint32_t w = 0; w < 32; ++w) lanes[w] = w;
            for (uint32_t tiles : {first, dw1 + dw2 - first}) {
                for (uint32_t e = 0; e < active; ++e) {
                    unsigned hits[dw1]{};
                    for (uint32_t w = 0; w < 32; ++w) {
                        for (uint32_t j = lanes[w]; j < tiles; j += 32) {
                            ++hits[j];
                            ++loads[w];
                        }
                        lanes[w] = NextOwnerLane32(lanes[w], tiles);
                    }
                    for (uint32_t j = 0; j < tiles; ++j) assert(hits[j] == 1);
                }
            }
            const auto total = active * (dw1 + dw2);
            for (auto load : loads) assert(load == total / 32 || load == (total + 31) / 32);
        }
    }
}

int main()
{
    CheckOwnerRotation();
    CheckDxAliasing();
    CheckDxWindow();
    CheckDpPages();
    CheckHandoff();
    std::cout << "Flex backward alias, lookahead, page and handoff tests passed\n";
}
