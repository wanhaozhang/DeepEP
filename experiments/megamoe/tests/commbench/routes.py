"""Portable route layout. Keys are (source rank, token, TopK slot), in source order."""

from dataclasses import dataclass
from hashlib import sha256
from itertools import groupby
from pathlib import Path

import numpy as np

MODELS = {"p1": (7168, 2304, 6, 384), "p2small": (3584, 1792, 8, 256)}
EPS = (16, 32, 64, 128)
AIV = 32
RPN = 8
TILE = 256


@dataclass(frozen=True)
class Shape:
    name: str
    ep: int
    tokens: int = 4096
    expert_per_rank: int | None = None
    hidden: int | None = None

    def __post_init__(self):
        if self.name not in MODELS or self.ep not in EPS or self.tokens not in (4096, 8192):
            raise ValueError("expected p1/p2small, EP 16/32/64/128, M 4096/8192")
        h = self.hidden
        if h is not None and (type(h) is not int or not 1024 <= h <= 8192 or h % TILE):
            raise ValueError("hidden must be a multiple of 256 in [1024,8192]")
        local = self.expert_per_rank
        # Quantized host plan accepts 1..128 local experts. All global IDs then fit uint16.
        if local is not None and (type(local) is not int or not 1 <= local <= 128):
            raise ValueError("expert-per-rank must be an integer in [1,128]")

    @property
    def dims(self):
        h, f, k, _ = MODELS[self.name]
        return self.hidden or h, f, k, self.ep * self.experts

    @property
    def experts(self):
        return MODELS[self.name][3] // self.ep if self.expert_per_rank is None else self.expert_per_rank

    @property
    def slots(self):
        return self.tokens * self.dims[2]

    @property
    def forward_budget(self):
        """Host-side (maximum width, edge width), for tuned full-workspace training."""
        h, f, _, _ = self.dims
        jobs, down = (f + TILE - 1) // TILE, (h + TILE - 1) // TILE
        base = max((AIV - 1) // n + 1 for n in (jobs, down))
        groups = base + base % 2

        def rounds(tasks):
            return (tasks + AIV - 1) // AIV

        # ConfigureW8A8Dispatch sizes the receive buffers before actual counts are known.
        unit = self.experts * TILE
        limit = 128 * AIV // TILE
        upper = min(limit, rounds(groups * jobs) * AIV // jobs)
        for edge in range(groups, upper + 1, 2):
            if self.slots % (unit * edge):
                continue
            steady = 2 * edge
            saves_round = any(rounds(steady * n) < 2 * rounds(edge * n) for n in (jobs, down))
            if steady <= limit and self.slots % (unit * steady) == 0 and saves_round:
                return steady, edge
            return edge, 0
        return groups, 0

    @property
    def groups(self):
        return self.forward_budget[0]

    def widths(self, stage):
        h = self.dims[0]
        if stage in ("x", "dy"):
            return h, h // 32  # two WQEs: data and scale planes
        if stage in ("combine", "dx"):
            return 2 * h, 0
        if stage == "dispatch":
            # GM transfer bytes, not the 128-byte local staging stride.
            # MX E8M0 groups of 32 plus one aligned FP32 TopK vector.
            def aligned(n):
                return (n + 31) // 32 * 32

            return h + aligned(h // 32) + aligned(4 * self.dims[2]), 0
        raise ValueError(f"unknown stage {stage}")


def make_ids(shape, routing, seed, path=None):
    _, _, k, total = shape.dims
    size = (shape.ep, shape.tokens, k)
    if path:
        if routing != "trace":
            raise ValueError("use routing=trace for a real route file")
        ids = np.load(Path(path), allow_pickle=False)
        if (
            ids.shape != size
            or ids.dtype.kind not in "iu"
            or ids.min() < 0
            or ids.max() >= total
            or np.any(np.diff(np.sort(ids, axis=-1), axis=-1) == 0)
        ):
            raise ValueError("need distinct, in-range expert IDs for every [rank,token,slot]")
    elif routing in ("balanced", "fixed"):
        step = k if routing == "balanced" else 1
        row = (np.arange(shape.tokens)[:, None] * step + np.arange(k)) % total
        ids = np.broadcast_to(row, size)
    elif routing in ("random", "expert_hot", "rank_hot", "node_hot"):
        # Synthetic, independent of framework RNG. Replace collisions by resampling.
        rng = np.random.default_rng(seed)
        ids = np.empty(size, np.int32)
        for rows in ids:
            rows[:, 0] = rng.integers(total, size=shape.tokens)
            if routing != "random":
                limit = {"expert_hot": 1, "rank_hot": shape.experts, "node_hot": RPN * shape.experts}[routing]
                hot = rng.random(shape.tokens) < 0.25
                rows[hot, 0] = rng.integers(limit, size=hot.sum())
            for j in range(1, k):
                due = np.arange(shape.tokens)
                while due.size:
                    rows[due, j] = rng.integers(total, size=due.size)
                    due = due[(rows[due, :j] == rows[due, j : j + 1]).any(axis=1)]
    else:
        raise ValueError("unknown routing or missing --routes")
    return np.ascontiguousarray(ids, dtype="<u2").reshape(shape.ep, shape.slots)


def peer_order(rank, ep):
    nodes = ep // RPN
    order = (1, 0, *range(2, nodes))
    return [((rank // RPN + d) % nodes) * RPN + (rank + i) % RPN for i in range(RPN) for d in order]


def cut(counts, rows):
    """Match the training PeerRowCut water fill, including empty peers and ties."""
    if not 0 <= rows <= sum(counts):
        raise ValueError("cut outside expert")
    lo, hi = 0, max(counts) + 1
    while lo + 1 < hi:
        mid = (lo + hi) // 2
        if sum(min(c, mid) for c in counts) <= rows:
            lo = mid
        else:
            hi = mid
    used = [min(c, lo) for c in counts]
    remain = rows - sum(used)
    for i, n in enumerate(counts):
        if remain and used[i] < n:
            used[i] += 1
            remain -= 1
    return used


def slices(counts, groups, head=0, tail=0, edge_groups=0, edge_waves=2, policy=None, jobs=0):
    """A short expert tail consumes a group. A wave can continue in the next expert."""
    tiles = []
    for e, count in enumerate(counts):
        for start in range(0, count, TILE):
            tiles.append((e, start, min(TILE, count - start)))
    i = 0
    if edge_groups:
        # Explicit experiments retain their original threshold. Automatic plans
        # reserve two full edge Waves even when a fragmented rank narrows the middle.
        threshold = groups * edge_waves
        if policy:
            if any(count % (edge_groups * TILE) for count in counts):
                if policy == "edge":
                    groups = edge_groups
                else:
                    rounds = (edge_groups * jobs + AIV - 1) // AIV
                    groups = min(groups, 2 * ((rounds + 1) * AIV // (2 * jobs)))
            threshold = groups + 2 * edge_groups
        while i < len(tiles):
            edge = i < edge_groups * edge_waves or len(tiles) - i < threshold
            width = edge_groups if edge else groups
            yield tiles[i : i + width]
            i += width
        return
    # Reserve an explicit last wave when requested. Never emit empty work.
    if head and tiles:
        yield tiles[:head]
        i = min(head, len(tiles))
    end = max(i, len(tiles) - tail)
    while i < end:
        j = min(end, i + groups)
        yield tiles[i:j]
        i = j
    if end < len(tiles):
        yield tiles[end:]


def owned(n, owner, offset):
    lane = (owner - offset) % AIV
    whole, extra = divmod(n, AIV)
    return lane * whole + min(extra, lane), whole + (lane < extra)


def queue(rank, ep, owner):
    """W8A8UdmaQueueForOwner for 32 AIVs and eight ranks per node."""
    if RPN != 8 or ep < 16 or ep % RPN:
        return owner
    return (owner & ~3) | ((owner + 3 - rank) % 4)


class Routes:
    def __init__(self, shape, routing="balanced", seed=20260825, path=None):
        self.shape, self.routing = shape, routing
        self.ids = make_ids(shape, routing, seed, path)
        self.digest = sha256(self.ids).hexdigest()
        self.counts = np.array([np.bincount(row, minlength=shape.dims[3]) for row in self.ids])
        self.totals = self.counts.sum(axis=0)
        self.maximum = int(self.totals.reshape(shape.ep, shape.experts).sum(axis=1).max())
        # Global route addresses fit within 32 bits on all four EP sizes.
        self.keys = np.argsort(self.ids.ravel(), kind="stable").astype(np.uint32)
        self.offsets = np.r_[0, self.totals.cumsum()]

    def layout(self, rank, groups, backward=False, head=0, tail=0, edge_groups=0, edge_waves=2, policy=None):
        """Yield all local rows, including local-node holes, before worker slicing."""
        s = self.shape
        first = rank * s.experts
        peers = peer_order(rank, s.ep)
        local_counts = self.totals[first : first + s.experts].tolist()
        ordered = []
        waves = []
        jobs = (s.dims[1] + TILE - 1) // TILE
        for wave in slices(local_counts, groups, head, tail, edge_groups, edge_waves, policy, jobs):
            waves.append(wave)
            for e, tiles in groupby(wave, key=lambda t: t[0]):
                part = list(tiles)
                expert = first + e
                pos = self.offsets[expert]
                begin, end = part[0][1], part[-1][1] + part[-1][2]
                if backward:
                    # Source-sorted communication baseline, not a dHp scheduler simulation.
                    ordered.append(self.keys[pos + begin : pos + end])
                    continue
                counts = self.counts[:, expert].tolist()
                q = [counts[p] for p in peers]
                start, stop = cut(q, begin), cut(q, end)
                bases = np.r_[pos, pos + np.cumsum(counts)]
                for p, a, b in zip(peers, start, stop):
                    if b > a:
                        ordered.append(self.keys[bases[p] + a : bases[p] + b])
        keys = np.concatenate(ordered) if ordered else np.empty(0, np.uint32)
        if len(keys) != sum(local_counts):
            raise ValueError("incomplete expert layout")
        return keys, waves

    def x_bands(self, rank):
        """VisitReplayPeerRanges for one source per worker (EP16/32), in expert order."""
        s = self.shape
        parts = AIV // s.ep
        origin = rank * s.experts
        base = 0
        for expert in range(s.experts):
            for peer, rows in enumerate(self.counts[:, origin + expert].tolist()):
                if rows and peer // RPN != rank // RPN:
                    share = (rows + parts - 1) // parts
                    for member in range(parts):
                        left = rows - member * share
                        if left > 0:
                            yield peer * parts + member, peer, base + member * share, min(share, left), expert
                base += rows

    def dy_bands(self, rank, groups):
        """DispatchTiles single-source lanes, in dHp visit order, without capacity clipping."""
        s = self.shape
        parts = AIV // s.ep
        base = previous_tiles = 0
        for expert in range(rank * s.experts, (rank + 1) * s.experts):
            counts = self.counts[:, expert]
            ends = [0, *counts.cumsum().tolist()]
            rows = ends[-1]
            if not rows:
                continue
            # StagedBackwardWavePlan rotates at the local source and interleaves
            # equal offsets in node-sized chunks. Addresses stay source-sorted.
            tiles = (rows + TILE - 1) // TILE
            pivot = ends[rank] // TILE if ends[rank] < rows else 0
            longest = int(counts.reshape(-1, RPN).sum(axis=1).max())
            chunk = (longest + TILE - 1) // TILE
            if tiles <= groups or chunk >= tiles:
                chunk = 1
            order = [(pivot + t) % tiles for i in range(chunk) for t in range(i, tiles, chunk)]
            for owner in range(AIV):
                peer, member = divmod(owner, parts)
                if peer // RPN == rank // RPN:
                    continue
                whole, extra = divmod(ends[peer + 1] - ends[peer], parts)
                begin = ends[peer] + member * whole + min(member, extra)
                end = begin + whole + (member < extra)
                for visit, tile in enumerate(order):
                    lo, hi = max(begin, tile * TILE), min(end, (tile + 1) * TILE)
                    if lo < hi:
                        yield owner, peer, base + lo, hi - lo, (previous_tiles + visit) // groups
            previous_tiles += tiles
            base += rows
