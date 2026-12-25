#include <algorithm>
#include <array>
#include <cassert>
#include <cstdint>
#include <random>
#include <vector>
#include "kernels/mega_moe/common/mega_moe_transport.hpp"
#include "kernels/mega_moe/stage/mega_moe_staged_wave_backward.hpp"

using Plan = MegaMoeImpl::StagedBackwardWavePlan<256>;
using namespace MegaMoeTransport;

struct Dispatch {
    unsigned world;
    unsigned ranksPerNode = 8;
    unsigned udmaStages = kW8A8UdmaTuning | kW8A8UdmaSchedule | BackwardDispatch;
    uint64_t dispatchQpPlan = 0;
};

struct PeerEnds {
    std::array<unsigned, 32> ends{};
    unsigned Get(unsigned i) const { return ends[i]; }
};

void CheckMapping(const Dispatch& a, unsigned workers, unsigned mask)
{
    for (unsigned w = 0; w < workers; ++w)
        assert(W8A8GetSourceWorker(a, w, workers, BackwardDispatch) == (w ^ mask));
}

int main()
{
    // Single-node, explicit QP assignments and disabled scheduling keep physical workers.
    CheckMapping(Dispatch{8}, 32, 0);
    Dispatch custom{32};
    custom.dispatchQpPlan = 1;
    CheckMapping(custom, 32, 0);
    for (unsigned flag : {kW8A8UdmaTuning, kW8A8UdmaSchedule, unsigned(BackwardDispatch)}) {
        Dispatch disabled{32};
        disabled.udmaStages &= ~flag;
        CheckMapping(disabled, 32, 0);
    }

    std::mt19937 rng(1224);
    struct Case { unsigned world, workers, mask; };
    constexpr Case cases[] = {
        {16, 16, 4}, {16, 32, 8}, {24, 32, 0}, {32, 32, 4}, {16, 36, 0}, {32, 36, 0},
    };
    for (const auto& config : cases) {
        const unsigned world = config.world, workers = config.workers, mask = config.mask;
        const Dispatch a{world};
        CheckMapping(a, workers, mask);
        for (unsigned test = 0; test < 2048; ++test) {
            const unsigned total = test == 0 ? 65536 : test == 1 ? 32768 : 1 + rng() % 100000;
            const unsigned ffn = test % 2 ? 1792 : 2560;
            const unsigned rank = rng() % world;
            std::vector<unsigned> load(workers);
            std::vector<unsigned char> seen(total);
            unsigned base = 0, tiles = 0;
            for (unsigned e = 0; e < 16; ++e) {
                unsigned m = e == 15 ? total - base : rng() % (total - base + 1);
                if (test < 2) m = total / 16;
                if (!m) continue;
                PeerEnds peers;
                for (unsigned p = 0; p + 1 < world; ++p) peers.ends[p] = rng() % (m + 1);
                peers.ends[world - 1] = m;
                std::sort(peers.ends.begin(), peers.ends.begin() + world);
                const Plan geometry(m, ffn, workers, 0, 0);
                const unsigned chunk = geometry.SelectChunkTiles(peers, world, 1, 0, a.ranksPerNode);
                const unsigned selfBegin = rank ? peers.Get(rank - 1) : 0;
                const Plan plan(m, ffn, workers, selfBegin, tiles, chunk);

                // Walk visits serially to recover the packed offset, excluding tail padding.
                std::vector<unsigned> packed(plan.tiles), ready(plan.tiles);
                unsigned next = base;
                for (unsigned i = 0; i < plan.tiles; ++i) {
                    const unsigned tile = (plan.pivot + plan.TileOffset(i)) % plan.tiles;
                    assert(plan.VisitOrdinal(tile) == i);
                    packed[tile] = next;
                    next += std::min(256U, m - tile * 256);
                }
                assert(next == base + m);
                for (unsigned w = 0; w < workers; ++w) {
                    const unsigned lane = W8A8GetSourceWorker(a, w, workers, BackwardDispatch);
                    unsigned prev = 0;
                    plan.ForEachDyStripe(base, lane, workers, [&](unsigned row, unsigned first, unsigned count) {
                        assert(count && count <= 128 && first + count <= m && first >= row && first + count <= row + 256);
                        const unsigned ordinal = plan.VisitOrdinal(row / 256);
                        assert(ordinal >= prev);
                        prev = ordinal;
                        const unsigned pos = packed[row / 256] + first - row;
                        assert(pos / 128 % workers == (w ^ mask) && pos % 128 + count <= 128);
                        for (unsigned i = 0; i < count; ++i) assert(!seen[base + first + i]++);
                        ready[row / 256] += count;
                        load[w] += count;
                    });
                }
                for (unsigned t = 0; t < plan.tiles; ++t) assert(ready[t] == std::min(256U, m - t * 256));
                base += m;
                tiles += plan.tiles;
            }
            assert(std::count(seen.begin(), seen.end(), 1) == total);
            const auto bounds = std::minmax_element(load.begin(), load.end());
            assert(*bounds.second - *bounds.first <= 128);
            if (total % (workers * 128U) == 0U)
                assert(*bounds.first == total / workers && *bounds.second == total / workers);
        }
    }
}
