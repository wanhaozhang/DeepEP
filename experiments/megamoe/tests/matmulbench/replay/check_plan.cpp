// Host-only differential test. No NPU runtime or training binary is linked.
#include <cassert>
#include <iostream>
#include <vector>

#include "common/mega_moe_transport.hpp"
#include "stage/mega_moe_staged_wave_backward.hpp"
#include "dispatch.hpp"
#define __aicore__
#include "slices.hpp"
#undef __aicore__

namespace R = ReplayShape;
using namespace MegaMoeTransport;
struct Dense {
    uint32_t aicNum = 32, h = R::hidden, hiddenDim = 2 * R::ffn, bs = R::tokens, topK = R::topk;
    uint32_t moeExpertPerRank = R::experts, scratchWaveSlots = 0, topkWeightsPrefetch = 1;
    uint32_t udmaStages = ForwardDispatch | kW8A8UdmaTuning | kW8A8UdmaSchedule;
    uint32_t mGroupsPerWave = (MegaMoeImpl::WaveGroups(32, R::cols, R::hidden / 256, 1) + 1) / 2 * 2;
};
struct Prefix {
    uint32_t Get(uint32_t rank) const
    {
        return (rank + 1) * (R::rows / R::world);
    }
};

int main()
{
    Dense t;
    ConfigureW8A8Dispatch(t);
    assert(t.mGroupsPerWave * 256 == R::steadyRows);
    assert((UsePhasedDispatch(t) ? R::steadyRows / 2 : R::steadyRows) == R::edgeRows);
    using Plan = MegaMoeImpl::StagedBackwardWavePlan<256>;
    Plan geometry(R::rows, R::ffn, 32, 0, 0);
    auto chunk = geometry.SelectChunkTiles(Prefix{}, R::world, 1, 0, R::ranksPerNode);
    assert(chunk == R::chunk);
    std::cout << geometry.groups << " " << chunk;
    uint32_t row = 0;
    for (uint32_t i = 0; i < R::waves; ++i) {
        R::Wave wave(i);
        assert(wave.begin == row && wave.end > wave.begin);
        std::cout << " " << (wave.end - wave.begin) / 256;
        while (row < wave.end) {
            R::Slice slice(row, wave.end);
            assert(slice.first == row && slice.count > 0 && slice.count % 256 == 0);
            assert(slice.expert == row / R::rows && (row + slice.count - 1) / R::rows == slice.expert);
            row += slice.count;
        }
    }
    assert(row == R::total);
    for (uint32_t rank = 0; rank < R::world; ++rank) {
        for (uint32_t e = 0; e < R::experts; ++e) {
            Plan plan(R::rows, R::ffn, 32, rank * (R::rows / R::world), e * R::groups, chunk);
            std::vector<int> seen(R::groups * R::cols);
            for (uint32_t lane = 0; lane < 32; ++lane) {
                plan.ForEachDhpRowWithNext(
                    lane, R::cols, e * R::groups * R::cols % 32,
                    [&](uint32_t m, uint32_t rows, uint32_t col, uint32_t, bool, uint32_t, uint32_t) {
                        assert(rows == 256 && m % 256 == 0 && m < R::rows && col < R::cols);
                        auto& owner = seen.at(m / 256 * R::cols + col);
                        assert(!owner);
                        owner = 1;
                    });
            }
            for (int owner : seen) assert(owner);
        }
    }
}
