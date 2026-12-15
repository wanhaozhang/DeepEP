// Copyright (c) 2026, FlexBal contributors
#include <algorithm>
#include <array>
#include <cassert>
#include <cstdint>
#include <iostream>
#include <vector>

#include "kernels/mega_moe/common/mega_moe_w8a8_cube_schedule.hpp"

namespace {
using namespace MegaMoeTrainW8A8;

// Speculative probes may lose to newly ready dY. Consume only issued tiles.
void CheckPriorityHandoff()
{
    for (uint32_t window : {1U, 2U, 4U, 8U}) {
        std::array<std::array<int, kDw1Tiles200B>, 16> hits{};
        for (uint32_t cube = 0; cube < 32; ++cube) {
            PriorityDw1Prefixes prefixes;
            for (uint32_t head = 0; head < 16; ++head) {
                for (uint32_t pass = 0; pass < 9; ++pass) {
                    for (uint32_t e = head + 1; e < std::min(16U, head + window); ++e) {
                        const auto first = WeightStart200B(cube, e, true);
                        const auto job = prefixes.Resume(e, first);
                        if (job >= kDw1Tiles200B || (pass + e + cube) % 3U == 0) continue;
                        assert(++hits[e][job] == 1);
                        prefixes.Retire(e);
                        break;
                    }
                }
                const auto start = prefixes.Resume(head, WeightStart200B(cube, head, true));
                for (uint32_t j = start; j < kDw1Tiles200B; j += 32) assert(++hits[head][j] == 1);
            }
            assert(prefixes.Resume(16, cube) == cube);
        }
        for (auto& plane : hits) for (int n : plane) assert(n == 1);
    }
}

void CheckWeightRotation()
{
    std::array<int, 32> heavyRemainders{};
    for (uint32_t order = 0; order < 16; ++order) {
        for (bool dw1 : {false, true}) {
            const uint32_t tiles = dw1 ? kDw1Tiles200B : 98U;
            std::vector<int> hits(tiles);
            for (uint32_t cube = 0; cube < 32; ++cube) {
                const uint32_t first = WeightStart200B(cube, order, dw1);
                if (order < 5 && first < tiles % 32) assert(++heavyRemainders[cube] == 1);
                for (uint32_t job = first; job < tiles; job += 32) ++hits[job];
            }
            for (auto n : hits) assert(n == 1);
        }
    }
    assert(std::count(heavyRemainders.begin(), heavyRemainders.end(), 1) == 30);
}

// Vary the number of borrowed tiles independently on every Cube. Empty and
// shared-home slots must be skipped in both the borrower and the final drain.
void CheckHandoff(uint32_t skip)
{
    for (uint32_t stop = 0; stop <= 56; ++stop) {
        std::array<std::array<int, kDw1Tiles200B>, 8> hits{};
        for (uint32_t cube = 0; cube < 32; ++cube) {
            LocalDw1Cursor local;
            uint32_t budget = (stop + cube) % 57;
            while (local.expert < hits.size() && budget) {
                if (skip & (1U << local.expert)) {
                    local.NextExpert();
                    continue;
                }
                if (local.job == UINT32_MAX) local.job = WeightStart200B(cube, local.expert, true);
                local.xReady = 32;
                ++hits[local.expert][local.job];
                local.RetireTile();
                if (local.job == UINT32_MAX) assert(local.xReady == 0);
                --budget;
            }
            for (uint32_t e = local.expert; e < hits.size(); ++e) {
                if (skip & (1U << e)) continue;
                const uint32_t first = local.Resume(e, WeightStart200B(cube, e, true));
                for (uint32_t job = first; job < kDw1Tiles200B; job += 32) ++hits[e][job];
            }
        }
        for (uint32_t e = 0; e < hits.size(); ++e)
            for (auto count : hits[e]) assert(count == ((skip & (1U << e)) ? 0 : 1));
    }
}

void CheckOwnerRows(uint32_t rows, uint32_t offset)
{
    const uint32_t jobs = ((rows + 255U) / 256U) * kOwnerDxCols;
    std::vector<int> hits(jobs);
    std::vector<int> ready(jobs / kOwnerDxCols);
    for (uint32_t base = 0; base < jobs; base += 32 * kOwnerDxBatch) {
        for (uint32_t cube = 0; cube < 32; ++cube) {
            const uint32_t first = base + (cube + 32U - offset) % 32U;
            const uint32_t end = std::min(first + 32 * kOwnerDxBatch, jobs);
            for (uint32_t j = first; j < end; j += 32) assert(++hits[j] == 1);
            for (uint32_t j = first; j < end; j += 32) ++ready[j / kOwnerDxCols];
        }
        const auto published = std::min(base + 32 * kOwnerDxBatch, jobs);
        for (uint32_t group = 0; group < ready.size(); ++group)
            assert((ready[group] == int(kOwnerDxCols)) == ((group + 1) * kOwnerDxCols <= published));
    }
    for (auto n : hits) assert(n == 1);
}
}  // namespace

int main()
{
    CheckPriorityHandoff();
    CheckWeightRotation();
    for (uint32_t skip = 0; skip < 256; ++skip) CheckHandoff(skip);
    for (uint32_t rows : {4096U, 4097U, 15477U, 32768U, 78080U})
        for (uint32_t offset = 0; offset < 32; ++offset) CheckOwnerRows(rows, offset);
    std::cout << "Cube weight rotation, local dW1 handoff and owner dX row prefixes passed\n";
}
