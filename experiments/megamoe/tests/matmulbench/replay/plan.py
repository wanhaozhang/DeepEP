"""Dense balanced local load. EP controls work per expert, never the device count."""

from dataclasses import asdict, dataclass
from math import isfinite

PRESETS = {"p2small": (4096, 3584, 1792, 8, 256, 32), "p1": (4096, 7168, 2304, 6, 384, 64)}
STAGES = ("gmm1", "gmm2", "dhp", "dx", "dw1", "dw2")
CORES = 32
TILE = 256


def ceil(n, d):
    return (n + d - 1) // d


@dataclass(frozen=True)
class Plan:
    tokens: int
    hidden: int
    ffn: int
    topk: int
    global_experts: int
    ep: int
    clamp: float = 10.0
    ranks_per_node: int = 8

    def __post_init__(self):
        if (
            min(
                self.tokens, self.hidden, self.ffn, self.topk, self.global_experts, self.ep, self.ranks_per_node
            )
            <= 0
        ):
            raise ValueError("dimensions must be positive")
        if self.global_experts % self.ep or self.tokens * self.topk % self.global_experts:
            raise ValueError("balanced replay requires integral local experts and rows per source/expert")
        if self.topk > min(8, self.global_experts) or self.ep > self.global_experts:
            raise ValueError("the route descriptor holds at most eight slots")
        if any(x % TILE for x in (self.tokens, self.rows, self.hidden, self.ffn)):
            raise ValueError("dense replay requires whole M256, H256 and F256 tiles")
        if self.ffn // TILE > CORES:
            raise ValueError("dHp emits one column per owner, requires ffn <= 8192")
        if self.hidden < 1024 or self.hidden > 8192:
            raise ValueError("packed dY requires 1024 <= hidden <= 8192")
        if not isfinite(self.clamp) or not 0 <= self.clamp <= 3.4e38:
            raise ValueError("clamp must be a finite nonnegative float32")
        if (
            max(
                self.total * self.hidden * 2,
                self.total * self.ffn * 4,
                self.experts * self.hidden * self.ffn * 2,
            )
            >= 2**32
        ):
            raise ValueError("matrix exceeds the replay's 32-bit row/tile addressing")

    @property
    def experts(self):
        return self.global_experts // self.ep

    @property
    def total(self):
        return self.tokens * self.topk

    @property
    def rows(self):
        return self.total // self.experts

    @property
    def x_pitch(self):
        h = self.hidden
        return ceil(h + ceil(h // 32, 32) * 32 + 32, 128) * 128

    @property
    def dy_pitch(self):
        return ceil(self.hidden + self.hidden // 32, 128) * 128

    @property
    def widths(self):
        # Dense-workspace case of plan_quantized.cpp and ConfigureW8A8Dispatch.
        jobs, down = self.ffn // TILE, self.hidden // TILE
        base = 2 * ceil(max(ceil(CORES, jobs), ceil(CORES, down)), 2)
        limit = 128 * CORES // TILE
        groups = self.rows // TILE
        for edge in range(base, limit + 1, 2):
            if ceil(edge * jobs, CORES) > ceil(base * jobs, CORES):
                break
            if groups % edge:
                continue
            steady = 2 * edge
            if (
                steady <= limit
                and groups % steady == 0
                and any(ceil(steady * n, CORES) < 2 * ceil(edge * n, CORES) for n in (jobs, down))
            ):
                return edge, steady
            return edge, edge
        return base, base

    @property
    def waves(self):
        edge, steady = self.widths
        total = self.total // TILE
        tail = 2 + max(0, total - 4 * edge) // steady
        result = []
        while total:
            width = min(total, steady if 2 <= len(result) < tail else edge)
            result.append(width)
            total -= width
        return result

    @property
    def pivots(self):
        # StagedBackwardWavePlan takes the tile containing this source's first row.
        return sorted({rank * (self.rows // self.ep) // TILE for rank in range(self.ep)})

    @property
    def chunk(self):
        # SelectChunkTiles for identical per-peer counts.
        width = self.ranks_per_node
        stride = width if self.ep > width and self.ep % width == 0 else 1
        chunk = ceil(self.rows // self.ep * stride, TILE)
        return chunk if self.rows // TILE > self.dhp_groups and chunk < self.rows // TILE else 1

    @property
    def dhp_groups(self):
        return ceil(2 * CORES, self.ffn // TILE)

    def matrices(self, shared=False):
        m, h, f = self.tokens if shared else self.rows, self.hidden, self.ffn
        return dict(
            gmm1=(m, 2 * f, h, self.x_pitch if not shared else 0),
            gmm2=(m, h, f, 0),
            dhp=(m, f, h, self.dy_pitch if not shared else 0),
            dx=(m, h, 2 * f, 0),
            dw1=(2 * f, h, m, 0),
            dw2=(h, f, m, 0),
        )

    def describe(self):
        return dict(
            shape=asdict(self),
            local_experts=self.experts,
            rows_per_expert=self.rows,
            shared_rows=self.tokens,
            wave_groups=self.waves,
            dhp_groups=self.dhp_groups,
            pivots=self.pivots,
            chunk_tiles=self.chunk,
            x_pitch=self.x_pitch,
            dy_pitch=self.dy_pitch,
            aic=CORES,
            shared=1,
            save_gate_up="bf16",
            dw="fp32",
            communication=False,
        )

    def header(self):
        edge, steady = self.widths
        values = dict(
            tokens=self.tokens,
            hidden=self.hidden,
            ffn=self.ffn,
            topk=self.topk,
            world=self.ep,
            ranksPerNode=self.ranks_per_node,
            experts=self.experts,
            rows=self.rows,
            total=self.total,
            xPitch=self.x_pitch,
            dyPitch=self.dy_pitch,
            chunk=self.chunk,
            waves=len(self.waves),
            edgeRows=edge * TILE,
            steadyRows=steady * TILE,
            groups=self.rows // TILE,
            cols=self.ffn // TILE,
        )
        fields = "".join(f"constexpr uint32_t {k} = {v}U;\n" for k, v in values.items())
        return (
            "#pragma once\n#include <cstdint>\nnamespace ReplayShape {\n"
            + fields
            + f"constexpr float limit = {self.clamp:.9e}f;\n}}\n"
        )
