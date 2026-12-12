// Copyright (c) 2026, FlexBal contributors
#include <cassert>
#include <cstdint>
#include <cstdio>

#include "kernels/mega_moe/common/mega_moe_w8a8_replica_window.hpp"

namespace {
using MegaMoeBalance::ForwardReplicaWindow;
constexpr uint32_t home = 8, slots = 16, cubes = 32;

struct WaveEnd {
    uint32_t slot, row;
};

void CheckGetRanges(uint32_t workers)
{
    using MegaMoeBalance::ForwardReplicaGetRows;
    using MegaMoeBalance::ForwardReplicaSlice;
    constexpr uint32_t hidden = 3584, ffn = 1792;
    const bool merge = DEEPEP_MEGAMOE_W8A8_REPLICA_WINDOW && DEEPEP_MEGAMOE_W8A8_REPLICA_COALESCE &&
                       workers >= 16;
    for (uint32_t m = 0; m < 2; ++m) {
        const uint32_t rows = m ? hidden : ffn, depth = m ? ffn : hidden;
        const uint32_t step = ForwardReplicaGetRows(32, workers, hidden, ffn, m);
        assert(step == (merge ? (m ? 1024U : 512U) : 256U));
        // Include every possible prefix, short tail and forced catch-up range.
        for (uint32_t begin = 0; begin < rows; begin += 256) {
            for (uint32_t end = begin + 256; end <= rows; end += 256) {
                for (uint32_t scale = 0; scale < 2; ++scale) {
                    const uint32_t stride = scale ? depth / 32 : depth;
                    uint32_t next = begin * stride;
                    for (uint32_t row = begin; row < end; row += step) {
                        const uint32_t count = end - row < step ? end - row : step;
                        for (uint32_t w = 0; w < workers; ++w) {
                            const auto slice = ForwardReplicaSlice(count * stride, w, workers);
                            assert(row * stride + slice.offset == next);
                            assert(slice.bytes && slice.bytes % 32 == 0);
                            if (merge) assert(slice.bytes <= 112 * 1024);
                            next += slice.bytes;
                        }
                        assert(next == (row + count) * stride);
                    }
                    assert(next == end * stride);
                }
            }
        }
    }
}

// Replay PlanWave's 6 x 256-row groups, padding each physical slot separately.
void BuildWaves(const uint32_t (&rows)[slots], WaveEnd (&waves)[23])
{
    WaveEnd p{};
    for (auto& end : waves) {
        assert(p.slot < slots);
        uint32_t groups = 0;
        while (p.slot < slots && groups < 6) {
            if (p.row < rows[p.slot]) {
                p.row += 256;
                ++groups;
            }
            if (p.row >= rows[p.slot]) {
                ++p.slot;
                p.row = 0;
            }
        }
        end = p;
    }
    assert(p.slot == slots);
}

// The same QP cannot carry two owners or projections across quiet. Track
// submitted and visible prefixes independently to detect gaps and rewrites.
void Check(const int32_t (&experts)[slots - home], const WaveEnd* waves, uint32_t count,
           uint32_t ffn, uint32_t hidden, uint32_t workers, bool r22 = false)
{
    uint32_t lines[slots][2][cubes]{};
    for (uint32_t worker = 0; worker < workers; ++worker) {
        ForwardReplicaWindow window{home};
        uint32_t issued[slots][2]{}, visible[slots][2]{};
        uint32_t pending = UINT32_MAX;
        auto lookup = [&](uint32_t slot) {
            assert(home <= slot && slot < slots);
            return experts[slot - home];
        };
        for (uint32_t wave = 0; wave < count; ++wave) {
            const auto end = waves[wave];
            const uint32_t required = end.slot + (end.row != 0);
            for (int phase = 0; phase < 2; ++phase) {
                const bool before = phase == 0;
                const auto submit = [&](uint32_t s, int32_t e, uint32_t m, uint32_t a, uint32_t b) {
                    assert(e >= 0 && e == lookup(s) && m < 2);
                    assert(a == issued[s][m] && a < b && b <= (m ? hidden : ffn));
                    assert(a % 256 == 0 && b % 256 == 0);
                    assert(pending == UINT32_MAX || pending == 2 * s + m);
                    if (before) assert(s < required);
                    if (s >= required) assert(b - a <= (m ? 8U : 2U) * 256);
                    if (m) assert(visible[s][0] == ffn);
                    for (uint32_t i = home; i < s; ++i) {
                        if (lookup(i) >= 0) assert(visible[i][1] == hidden);
                    }
                    issued[s][m] = b;
                    pending = 2 * s + m;
                };
                const auto retire = [&](uint32_t s, int32_t e, uint32_t m, uint32_t a, uint32_t b) {
                    assert(!before && e == lookup(s) && pending == 2 * s + m);
                    assert(a == visible[s][m] && a < b && b == issued[s][m]);
                    pending = UINT32_MAX;
                    visible[s][m] = b;
                    ForwardReplicaWindow::PublishLines(worker, workers, cubes, [&](uint32_t line) {
                        assert(lines[s][m][line] == a / 256);
                        lines[s][m][line] = b / 256;
                    });
                };
                window.Advance(before, end.slot, end.row, slots, ffn, hidden, lookup, submit, retire);
                if (r22 && wave == 5 && before) {
                    assert(visible[8][0] == ffn && issued[8][1] == hidden);
                    assert(issued[9][0] == 0 && issued[9][1] == 0);
                }
            }
            if (r22 && wave == 1) assert(visible[8][0] == 512 && issued[8][0] == 1024);
            for (uint32_t s = home; s < required; ++s) {
                if (lookup(s) >= 0) assert(visible[s][0] == ffn && visible[s][1] == hidden);
            }
        }
        assert(pending == UINT32_MAX && window.slot == slots);
        // The last worker is deliberately late. No full-slot ready prefix
        // may be visible to a Cube while it has outstanding segments.
        for (uint32_t s = home; s < slots; ++s) {
            for (uint32_t m = 0; m < 2; ++m) {
                const uint32_t stripes = experts[s - home] < 0 ? 0 : (m ? hidden : ffn) / 256;
                for (uint32_t line = 0; line < cubes; ++line) {
                    assert(lines[s][m][line] == (line % workers <= worker ? stripes : 0));
                }
            }
        }
    }
}
}  // namespace

int main()
{
    using MegaMoeBalance::UseForwardReplicaWindow;
    using MegaMoeBalance::ForwardReplicaGetRows;
    static_assert(ForwardReplicaGetRows(8, 24, 3584, 1792, 0) == 256);
    static_assert(ForwardReplicaGetRows(32, 24, 7168, 2560, 1) == 256);
    static_assert(ForwardReplicaGetRows(32, 0, 3584, 1792, 1) == 256);
    static_assert(UseForwardReplicaWindow(24, 3584, 1792) == bool(DEEPEP_MEGAMOE_W8A8_REPLICA_WINDOW));
    static_assert(!UseForwardReplicaWindow(0, 3584, 1792));
    static_assert(!UseForwardReplicaWindow(32, 7168, 2560));
    static_assert(!UseForwardReplicaWindow(32, 3584, 1536));
    // EP32 P90, six M groups per wave. R22 first needs the replica partway
    // through wave 5. R6 finishes wave 8 exactly on the Home boundary.
    WaveEnd r22[23], r6[23];
    BuildWaves({1654, 2387, 452, 678, 64, 1993, 247, 284, 22867, 2142}, r22);
    BuildWaves({239, 288, 301, 29, 1046, 911, 9486, 6, 13051, 7411}, r6);
    assert(r22[5].slot == home && r22[5].row == 512);
    assert(r6[8].slot == home && r6[8].row == 0);
    constexpr WaveEnd shortPrefix[] = {{8, 0}, {8, 1}, {12, 0}, {16, 0}};
    constexpr WaveEnd oneWave[] = {{16, 0}};
    constexpr int32_t holes[] = {1, -1, 522, 1016, -1, -1, -1, 9};
    for (uint32_t workers = 1; workers <= cubes; ++workers) {
        CheckGetRanges(workers);
        Check({155, 156, -1, -1, -1, -1, -1, -1}, r22, 23, 1792, 3584, workers, true);
        Check({39, 35, -1, -1, -1, -1, -1, -1}, r6, 23, 1792, 3584, workers);
        Check({-1, -1, -1, -1, -1, -1, -1, -1}, oneWave, 1, 1792, 3584, workers);
        Check(holes, oneWave, 1, 256, 256, workers);
        Check(holes, shortPrefix, 4, 2560, 7168, workers);
    }
    std::puts("PASS forward replica windows, per-slot quiet and all-worker prefix coverage");
}
