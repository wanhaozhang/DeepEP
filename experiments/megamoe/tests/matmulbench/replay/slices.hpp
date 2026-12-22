// All addresses are in canonical expert order. A Wave may cross experts.
// Keep the two AIC cursors alive across both Wave and expert boundaries.
#pragma once
#include "shape.hpp"
namespace ReplayShape {
struct Wave {
    uint32_t begin, end;
    __aicore__ inline explicit Wave(uint32_t w, bool phased = true)
    {
        if (!phased) {
            begin = w * rows;
            end = begin + rows;
            return;
        }
        const uint32_t lead = w < 2U ? w : 2U;
        const uint32_t middle = waves > 4U ? waves - 4U : 0U;
        const uint32_t body = w - lead < middle ? w - lead : middle;
        begin = (w - body) * edgeRows + body * steadyRows;
        const uint32_t stop = begin + ((w >= 2U && w < 2U + middle) ? steadyRows : edgeRows);
        end = stop < total ? stop : total;
    }
};
struct Slice {
    uint32_t expert, first, count;
    __aicore__ inline Slice(uint32_t start, uint32_t stop)
    {
        first = start;
        expert = start / rows;
        const uint32_t next = (expert + 1U) * rows;
        count = (next < stop ? next : stop) - start;
    }
};
}  // namespace ReplayShape
