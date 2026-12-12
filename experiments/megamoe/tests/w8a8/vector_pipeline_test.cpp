// Copyright (c) 2026, FlexBal contributors
#include <algorithm>
#include <array>
#include <cassert>
#include <cstdint>
#include <iostream>
#include <vector>

#include "kernels/mega_moe/common/mega_moe_bf16_layout.hpp"
#include "kernels/mega_moe/common/mega_moe_w8a8_saved_layout.hpp"
#include "kernels/mega_moe/common/mega_moe_w8a8_vector_pipeline.hpp"

namespace {
using namespace MegaMoeTrainW8A8;

void CheckDpWindows(uint32_t rows, uint32_t workers, uint32_t dxPolls)
{
    const uint32_t stride = workers * DpUb::batch;
    std::vector<unsigned> hits(rows);
    for (uint32_t worker = 0; worker < workers; ++worker) {
        const auto first = worker * DpUb::batch;
        DpWindow window;
        uint32_t pending = dxPolls, polls = 0, batches = 0;
        uint32_t bank = 0;
        std::array<uint32_t, 2> loaded{first < rows ? first : UINT32_MAX, UINT32_MAX};
        for (uint32_t row = first; row < rows; row += stride) {
            const auto next = row + stride;
            const bool poll = pending && window.PollAfterBatch(next < rows);
            assert(loaded[bank] == row);
            loaded[bank] = UINT32_MAX;
            bank ^= 1;
            if (!poll && next < rows) loaded[bank] = next;
            for (uint32_t i = 0; i < std::min(DpUb::batch, rows - row); ++i) ++hits[row + i];
            ++batches;
            if (poll) {
                // Both banks can be clobbered by a dX poll. Resume without a
                // duplicate prefetch or a partial batch crossing the end.
                assert(loaded[0] == UINT32_MAX && loaded[1] == UINT32_MAX);
                assert(next < rows && batches % DpWindow::batches == 0);
                loaded[bank] = next;
                ++polls;
                --pending;
            }
        }
        assert(polls == std::min(dxPolls, batches ? (batches - 1) / DpWindow::batches : 0));
        assert(loaded[0] == UINT32_MAX && loaded[1] == UINT32_MAX);
    }
    for (auto count : hits) assert(count == 1);
}

void CheckDpProducts()
{
    constexpr uint32_t f = 1792;
    static_assert(MegaMoeBF16Impl::MakeTopkGradReductionPlan(32768, f, 64).width == f);
    static_assert(DpUb::end <= 248U * 1024U);
    for (uint32_t take = 1; take <= DpUb::batch; ++take) {
        // SaveDpProducts stores the low and high 128 columns of each stripe
        // in different planes. Preserve both row and stripe order in UB.
        std::vector<uint32_t> lo(take * f / 2), hi(take * f / 2);
        for (uint32_t row = 0; row < take; ++row) {
            for (uint32_t col = 0; col < f; ++col) {
                const uint32_t off = row * (f / 2) + (col / 256) * 128 + col % 128;
                (col % 256 < 128 ? lo : hi)[off] = row * f + col;
            }
        }
        std::vector<uint32_t> ub(take * f);
        for (uint32_t block = 0; block < take * f / 256; ++block) {
            std::copy_n(lo.begin() + block * 128, 128, ub.begin() + block * 256);
            std::copy_n(hi.begin() + block * 128, 128, ub.begin() + block * 256 + 128);
        }
        for (uint32_t i = 0; i < take * f; ++i) assert(ub[i] == i);
    }
}

// Model the 16x16 transposes with one repeat per 16 features, then scatter
// whole token groups into a padded expert. Compare every element and scale
// group's membership, including the 64-token tail and untouched neighbors.
std::vector<uint32_t> TokenGroups(uint32_t valid, uint32_t depth)
{
    constexpr uint32_t pad = 320, row = 128, features = 256;
    std::vector<uint32_t> result(features * pad, UINT32_MAX);
    for (uint32_t token = 0; token < valid; token += depth) {
        for (uint32_t band = 0; band < features; band += 128) {
            std::vector<uint32_t> ub(128 * depth);
            for (uint32_t block = 0; block < depth / 16; ++block) {
                for (uint32_t repeat = 0; repeat < 8; ++repeat) {
                    for (uint32_t i = 0; i < 16; ++i) {
                        for (uint32_t j = 0; j < 16; ++j) {
                            const auto r = token + block * 16 + j;
                            const auto c = band + repeat * 16 + i;
                            const auto dst = (repeat * 16 + i) * depth + block * 16 + j;
                            ub[dst] = r < valid ? 1 + r * features + c : 0;
                        }
                    }
                }
            }
            for (uint32_t c = 0; c < 128; ++c) {
                for (uint32_t group = 0; group < depth; group += 32) {
                    const auto dst = (band + c) * pad + row + token + group;
                    assert(dst % 32 == 0);
                    std::copy_n(ub.begin() + c * depth + group, 32, result.begin() + dst);
                }
            }
        }
    }
    return result;
}
}  // namespace

int main()
{
    static_assert(SavedGateUpQuantUbLayout::totalBytes + 128 * 128 * 2 <= 248U * 1024U);
    static_assert(!FullDzTokenTile(128, 128) && !FullDzTokenTile(64, 256));
    static_assert(FullDzTokenTile(128, 256) == bool(DEEPEP_MEGAMOE_W8A8_DZ_128));
    for (uint32_t rows : {0U, 1U, 3U, 63U, 64U, 65U, 127U, 128U}) {
        assert(TokenGroups(rows, 64) == TokenGroups(rows, FullDzTokenTile(rows, 256) ? 128 : 64));
    }
    CheckDpProducts();
    for (uint32_t rows : {0U, 3U, 8U, 9U, 128U, 1024U, 1025U, 15477U, 32768U, 78080U}) {
        for (uint32_t workers : {1U, 28U, 32U, 36U}) {
            for (uint32_t polls : {0U, 1U, 3U, UINT32_MAX}) CheckDpWindows(rows, workers, polls);
        }
    }
    std::cout << "dP windows, FP32 column order, dZ transpose and group membership passed\n";
}
