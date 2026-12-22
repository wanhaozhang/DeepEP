"""Build one immutable command stream per owner. No SHMEM calls in this module."""

from collections import Counter
from dataclasses import dataclass
from hashlib import sha256
from itertools import groupby, zip_longest
import json
import math

import numpy as np

from .routes import AIV, RPN, TILE, Shape, owned, queue

STAGES = ("dispatch", "combine", "x", "dy", "dx")
# submit in WQEs, GET window and turn in rows. Zero PUT window means wave fence.
DEFAULTS = {"dispatch": (6, 48, 48), "combine": (4, 0, 0), "x": (32, 64, 0), "dy": (32, 64, 0), "dx": (8, 0, 0)}


@dataclass(frozen=True)
class Case:
    shape: Shape
    stages: tuple = ("dispatch",)
    groups: int = 0
    submit: int = 0
    window: int | None = None
    turn: int = 0
    gap_us: float = 0
    raw_bytes: int = 0
    pack: int = 1
    rows: int = 4096
    hop: int = 1
    plane: str = "both"
    head: int = 0
    tail: int = 0
    edge_groups: int = 0
    edge_waves: int = 2
    dy_source_bands: bool = False
    dy_map_rows: int | None = None
    rotate_partial_waves: bool = False
    wave_policy: str = "extra-round"
    x_source_bands: bool = False
    mx_packed: bool = False
    mx_unpack: bool = False
    pipe_layout: str = "off"
    owner_xor4: bool = False

    def __post_init__(self):
        if not self.stages or len(set(self.stages)) != len(self.stages) or not set(self.stages) <= set(STAGES):
            raise ValueError("invalid or duplicate stage")
        bands = self.x_source_bands or self.dy_source_bands
        if self.pipe_layout not in ("off", "pure", "unpack"):
            raise ValueError("unknown packet pipeline")
        if self.pipe_layout != "off" and self.shape.dims[0] != 3584:
            raise ValueError("six-slot probe requires the H3584 packet layout")
        if self.pipe_layout != "off" or self.owner_xor4:
            if (self.shape.name != "p2small" or self.shape.ep != 32 or self.shape.experts != 8
                    or self.raw_bytes or (not bands and self.stages != ("dispatch",))):
                raise ValueError("packet replay requires EP32 P2 Small dispatch or standalone X/dY source bands")
            if self.owner_xor4 and not bands:
                raise ValueError("owner XOR4 requires X or dY source bands")
            if self.pipe_layout != "off" and (self.mx_packed or self.mx_unpack):
                raise ValueError("use either the 3696-byte MX replay or the aligned packet pipeline")
        paired = bands and not self.mx_packed and self.pipe_layout == "off"
        if not 0 <= self.groups <= 32 or not 0 <= self.submit <= (64 if paired else 32) or not 0 <= self.turn <= 256:
            raise ValueError("check wave groups, batch and turn")
        if self.window is not None and not 0 <= self.window <= 256:
            raise ValueError("invalid window")
        if not math.isfinite(self.gap_us) or self.gap_us < 0:
            raise ValueError("invalid release gap")
        if self.rotate_partial_waves and (self.raw_bytes or "dispatch" not in self.stages):
            raise ValueError("rotate-partial-waves requires routed forward Dispatch")
        if self.wave_policy not in ("edge", "extra-round"):
            raise ValueError("unknown forward Wave policy")
        if self.dy_source_bands:
            if self.stages != ("dy",) or self.shape.ep not in (16, 32) or self.raw_bytes or self.groups or self.gap_us:
                raise ValueError("source bands require standalone, unpaced EP16/32 dY with its native wave budget")
            if self.dy_map_rows is None:
                object.__setattr__(self, "dy_map_rows", 128)
            if self.dy_map_rows not in (96, 128) or (self.window or 0) > 128:
                raise ValueError("dY source bands require a 96/128 row map and a window up to 128 rows")
        elif self.dy_map_rows is not None:
            raise ValueError("dy-map-rows requires dy-source-bands")
        if self.x_source_bands:
            if self.stages != ("x",) or self.shape.ep not in (16, 32) or self.raw_bytes or self.groups or self.gap_us:
                raise ValueError("X source bands require standalone, unpaced routed EP16/32 X")
        if self.mx_packed and not (self.x_source_bands or self.dy_source_bands):
            raise ValueError("packed MX rows require X or dY source bands")
        if self.mx_unpack:
            # unpackRows stages 8 data rows and 8 independently padded scale rows in 64 KiB.
            h = self.shape.dims[0]
            if 8 * (h + (h // 32 + 31) // 32 * 32) > 65536:
                raise ValueError("eight unpacked MX rows exceed 64 KiB")
        if self.mx_unpack and not self.mx_packed:
            raise ValueError("MX unpack requires packed MX rows")
        if self.edge_groups or self.edge_waves != 2:
            if (
                self.raw_bytes or self.head or self.tail
                or set(self.stages) - {"dispatch", "combine"}
                or not 0 < self.edge_groups < (self.groups or self.shape.groups)
                or self.edge_waves < 1
            ):
                raise ValueError("need smaller positive edge groups and positive edge waves on routed forward only")
        if self.head or self.tail:
            if (
                self.raw_bytes
                or not 0 <= self.head <= 32
                or not 0 <= self.tail <= 32
                or set(self.stages) - {"dispatch", "combine"}
            ):
                raise ValueError("head/tail are forward wave group counts in [0,32]")
        if self.gap_us and "dispatch" in self.stages:
            raise ValueError("a release gap applies to produced tiles; dispatch uses per-owner turns")
        if self.raw_bytes:
            if self.shape.hidden is not None:
                raise ValueError("raw bytes have no hidden dimension")
            if self.shape.expert_per_rank is not None:
                raise ValueError("raw bytes have no expert routing")
            if (
                self.raw_bytes < 32
                or self.raw_bytes % 32
                or self.pack not in (1, 2, 4, 8)
                or self.raw_bytes * self.pack > 65536
                or not 0 < self.rows <= 65536
                or self.rows % self.pack
                or self.rows * self.raw_bytes > 2**30
                or not 1 <= self.hop < self.shape.ep // RPN
                or self.plane not in ("both", "six", "two")
                or self.groups
                or self.gap_us
                or self.turn
                or self.window == 0
                or not set(self.stages) <= {"dispatch", "combine"}
            ):
                raise ValueError("raw GET/PUT requires valid byte count, pack, rows, plane and remote node hop")
        elif (self.pack, self.hop, self.plane, self.rows) != (1, 1, "both", 4096):
            raise ValueError("pack, hop, plane and rows options require raw bandwidth mode")
        if self.turn and "dispatch" not in self.stages:
            raise ValueError("turn applies to forward dispatch")
        if not self.raw_bytes and self.window == 0 and set(self.stages) - {"combine", "dx"}:
            raise ValueError("GET needs a positive completion window")
        if self.submit % 2 and not self.mx_packed and self.pipe_layout == "off" and set(self.stages) & {"x", "dy"}:
            raise ValueError("MXFP8 data + scale use pairs of WQEs, choose an even batch")

    def params(self, stage):
        batch, win, turn = DEFAULTS[stage]
        if self.raw_bytes:
            win = 48
        elif (stage == "dy" and self.dy_source_bands) or (stage == "x" and self.x_source_bands):
            win = 128
        # A manual group override is a scheduling-only experiment. Sweeps
        # that also tune the window set both limits explicitly.
        elif stage == "dispatch":
            steady, edge = self.shape.forward_budget
            if edge:
                win = turn = (steady * TILE + AIV - 1) // AIV
            elif steady == 8:
                win = turn = 64
        return self.submit or batch, win if self.window is None else self.window, self.turn or turn


@dataclass
class Channel:
    stage: str
    put: bool
    width: int
    scale: int
    batch: int
    local_rows: int
    sym_rows: int
    # For GET: which remote rank and token to read. For PUT: receiver rank and flat return slot.
    peers: np.ndarray
    indices: np.ndarray
    # Independent PUT receiver oracle: origin rank of every returned row.
    expected: np.ndarray | None
    groups: list
    source_map_batches: int | None = None
    topk: np.ndarray | None = None
    unpack_bytes: int = 0


@dataclass(frozen=True, slots=True)
class Op:
    channel: int
    peer: int
    first: int
    count: int  # zero is quiet on that peer and the same QP
    wave: int
    ns: int = 0


def timestamp(ns):
    if not 0 <= ns < 2**32:
        raise ValueError("release time outside [0, 4.29s)")
    return ns


def releases(case, rank, waves, timing):
    if timing is None:
        out, index = [], 0
        for wave in waves:
            out.append([timestamp(round((index + i) * case.gap_us * 1000)) for i in range(len(wave))])
            index += len(wave)
        return out
    if case.stages != ("combine",) or case.gap_us or case.raw_bytes:
        raise ValueError("trace replay requires a standalone routed forward Combine")
    s = case.shape
    r = timing[str(rank)]
    meta = r["meta"]
    actual = meta["shape"]
    h, f, k, _ = s.dims
    if (meta["world_size"], *(actual[x] for x in ("M", "H", "F", "topk", "experts_per_rank"))) != (
        s.ep,
        s.tokens,
        h,
        f,
        k,
        s.experts,
    ):
        raise ValueError("trace shape mismatch")
    if len(r["waves"]) != len(waves):
        raise ValueError("trace wave count mismatch")
    if "layout_sha256" in r:
        layout = []
        for wave in waves:
            spans = []
            for expert, items in groupby(wave, key=lambda t: t[0]):
                part = list(items)
                spans.append((expert, part[0][1], sum(t[2] for t in part)))
            layout.append(spans)
        if sha256(json.dumps(layout).encode()).hexdigest() != r["layout_sha256"]:
            raise ValueError(f"rank {rank} expert segment layout hash mismatch")
    out = []
    for w, (record, wave) in enumerate(zip(r["waves"], waves)):
        if (record["wave"], record["groups"], record["rows"]) != (w, len(wave), sum(t[2] for t in wave)):
            raise ValueError(f"trace rank {rank}, wave {w}: layout mismatch")
        # Never silently substitute a GMM2 end timestamp for an unobserved ready flag.
        values = record["ready_us"] if "ready_us" in record else [record["combine_start"]] * len(wave)
        if len(values) != len(wave) or any(t is None or t < 0 or not math.isfinite(t) for t in values):
            raise ValueError("invalid or missing release times")
        out.append([timestamp(round(t * 1000)) for t in values])
    return out


def spans(peers, begin, count):
    i, stop = begin, begin + count
    while i < stop:
        p = int(peers[i])
        j = i + 1
        while j < stop and peers[j] == p:
            j += 1
        yield p, i, j - i
        i = j


def dispatch_cuts(first, count, step, expert_ends):
    """One owner turn can span experts, but a GET completion cannot."""
    stop = first + count
    for start in range(first, stop, step):
        end = min(start + step, stop)
        for boundary in expert_ends:
            if start < boundary < end:
                yield start, boundary - start, 0
                start = boundary
        yield start, end - start, 0


def routed(case, routes, rank, idx, timing):
    s = case.shape
    stage = case.stages[idx]
    put = stage in ("combine", "dx")
    back = stage in ("x", "dy", "dx")
    policy = None
    if back:
        groups, edge = case.groups or (2 * AIV - 1) // (s.dims[1] // TILE) + 1, 0
    elif case.groups or case.head or case.tail or case.edge_groups:
        groups, edge = case.groups or s.groups, case.edge_groups
    else:
        groups, edge = s.forward_budget
        policy = case.wave_policy
    keys, waves = routes.layout(
        rank, groups, backward=back, head=case.head, tail=case.tail,
        edge_groups=edge, edge_waves=case.edge_waves, policy=policy,
    )
    times = releases(case, rank, waves, timing)
    batch, win, turn = case.params(stage)
    peer, slot = np.divmod(keys, s.slots)
    channel = Channel(
        stage,
        put,
        *s.widths(stage),
        batch,
        routes.maximum,
        s.slots if put else s.tokens,
        peer,
        slot if put else slot // s.dims[2],
        routes.ids[rank] // s.experts if put else None,
        [len(w) for w in waves],
    )
    lanes = [[] for _ in range(AIV)]
    if case.mx_packed:
        channel.width, channel.scale = channel.width + channel.scale, 0
    if case.mx_unpack:
        channel.unpack_bytes = channel.width
    if case.pipe_layout != "off":
        forward = stage == "dispatch"
        channel.width, channel.scale = (3744 if forward else 3712), 0
        if case.pipe_layout == "unpack":
            channel.unpack_bytes = 3696 + (256 if forward else 0)
            if forward:
                channel.topk = slot
    owner_mask = 4 if case.owner_xor4 else 0
    if case.x_source_bands:
        # ReplaySourceRows visits a whole peer range rather than splitting at dHp tile boundaries.
        # Its asynchronous first read is followed by synchronous reads capped at 256 rows.
        channel.source_map_batches = 0
        for owner, p, start, rows, expert in routes.x_bands(rank):
            owner ^= owner_mask
            stop = start + rows
            limit = win
            while start < stop:
                n = min(stop - start, limit)
                lanes[owner].append(Op(idx, p, start, n, expert))
                lanes[owner].append(Op(idx, p, 0, 0, expert))
                channel.source_map_batches += 1
                start += n
                limit = 256
        return channel, lanes
    if case.dy_source_bands:
        # Each map copy restarts the completion window. GetIndexedMxRows
        # submits multiple 32-WQE batches before one quiet on the owner's QP.
        channel.source_map_batches = 0
        for owner, p, start, rows, w in routes.dy_bands(rank, groups):
            owner ^= owner_mask
            for first in range(start, start + rows, case.dy_map_rows):
                channel.source_map_batches += 1
                stop = min(first + case.dy_map_rows, start + rows)
                for pos in range(first, stop, win):
                    lanes[owner].append(Op(idx, p, pos, min(stop - pos, win), w))
                    lanes[owner].append(Op(idx, p, 0, 0, w))
        return channel, lanes
    begin = 0
    for w, wave in enumerate(waves):
        n = sum(t[2] for t in wave)
        if stage == "dispatch":
            expert_ends = []
            pos = begin
            for i, (expert, _, rows) in enumerate(wave):
                if i and expert != wave[i - 1][0]:
                    expert_ends.append(pos)
                pos += rows
        for owner, ops in enumerate(lanes):
            dirty = Counter()
            if stage == "dispatch":
                # W0 runs without a turn limit. Steady waves assume Combine is outstanding.
                # Permute the logical job before the existing global-prefix rotation.
                # The physical owner and its QP never change.
                rotate = n % TILE == 0 or case.rotate_partial_waves
                lane = ((owner & ~3) | ((owner + (owner >> 2) + w) & 3)) if rotate else owner
                off, size = owned(n, lane, begin)
                step = turn if w else max(1, size)
                cuts = dispatch_cuts(begin + off, size, step, expert_ends)
            else:
                cuts = []
                base = begin
                for i, (_, _, rows) in enumerate(wave):
                    off, size = owned(rows, owner, base)
                    cuts.append((base + off, size, times[w][i]))
                    base += rows
            for start, size, ns in cuts:
                for p, pos, length in spans(peer, start, size):
                    if p // RPN == rank // RPN:
                        continue
                    while length:
                        take = min(win - dirty[p], length) if win else length
                        ops.append(Op(idx, p, pos, take, w, ns))
                        dirty[p] += take
                        if not put or dirty[p] == win:
                            ops.append(Op(idx, p, 0, 0, w))
                            del dirty[p]
                        length -= take
                        pos += take
            ops.extend(Op(idx, p, 0, 0, w) for p in sorted(dirty))
        begin += n
    return channel, lanes


def raw(case, rank, idx):
    s, stage = case.shape, case.stages[idx]
    put = stage == "combine"
    batch, win, _ = case.params(stage)
    hop = case.hop * RPN
    peer = (rank + hop) % s.ep
    n = case.rows // case.pack
    channel = Channel(
        stage,
        put,
        case.raw_bytes * case.pack,
        0,
        batch,
        n,
        n,
        np.full(n, peer),
        np.arange(n, dtype=np.uint32),
        np.full(n, (rank - hop) % s.ep) if put else None,
        [],
    )
    lanes = [[] for _ in range(AIV)]
    active = [i for i in range(AIV) if case.plane == "both" or (queue(rank, s.ep, i) % 4 == 3) == (case.plane == "two")]
    for lane, owner in enumerate(active):
        first, stop = lane * n // len(active), (lane + 1) * n // len(active)
        for off in range(first, stop, win):
            lanes[owner].extend((Op(idx, peer, off, min(win, stop - off), 0), Op(idx, peer, 0, 0, 0)))
    return channel, lanes


class Program:
    def __init__(self, case, rank, routes=None, timing=None):
        if not 0 <= rank < case.shape.ep:
            raise ValueError("invalid rank")
        if case.raw_bytes:
            if timing is not None or routes is not None:
                raise ValueError("raw mode has no routed rows")
        elif routes is None or routes.shape != case.shape:
            raise ValueError("missing or incompatible routing")
        self.case, self.rank = case, rank
        self.channels, streams = [], []
        for idx in range(len(case.stages)):
            ch, lanes = raw(case, rank, idx) if case.raw_bytes else routed(case, routes, rank, idx, timing)
            self.channels.append(ch)
            streams.append(lanes)
        # Round-robin whole submissions, never sharing deferred state between stages.
        self.lanes = [[op for step in zip_longest(*parts) for op in step if op is not None] for parts in zip(*streams)]
        self.qps = [queue(rank, case.shape.ep, i) for i in range(AIV)]
        local = sum(c.local_rows * (c.width + c.scale + c.unpack_bytes) for c in self.channels)
        sym = sum(c.sym_rows * (c.width + c.scale) for c in self.channels)
        if max(local, sym) >= 2**32:
            raise ValueError("benchmark buffers exceed 32-bit offset ABI; reduce simultaneous stages or skew")

    def summary(self):
        counts = [Counter() for _ in self.channels]
        owners = [[Counter() for _ in range(AIV)] for _ in self.channels]
        by_peer, by_lane = Counter(), Counter()
        windows = [Counter() for _ in self.channels]
        for owner, ops in enumerate(self.lanes):
            pending = Counter()
            for op in ops:
                c = self.channels[op.channel]
                acc = counts[op.channel]
                lane = owners[op.channel][owner]
                key = (op.channel, op.peer)
                if op.count:
                    wqe = op.count * (1 + bool(c.scale))
                    size = op.count * (c.width + c.scale)
                    acc["bytes"] += size
                    acc["wqe"] += wqe
                    acc["rows"] += op.count
                    submits = (wqe + c.batch - 1) // c.batch
                    acc["submits"] += submits
                    lane["rows"] += op.count
                    lane["submits"] += submits
                    acc["two_bytes" if self.qps[owner] % 4 == 3 else "six_bytes"] += size
                    pending[key] += op.count
                    by_peer[op.peer] += size
                    by_lane[owner] += size
                else:
                    n = pending.pop(key)
                    windows[op.channel][n] += 1
                    acc["quiet"] += 1
                    lane["quiet"] += 1
            if pending:
                raise ValueError("unterminated queue")
        by_stage = {}
        for ch, acc, hist, lanes in zip(self.channels, counts, windows, owners):
            # Each peak is independent; the most fragmented lane may not move the most rows.
            peak_rows = max(x["rows"] for x in lanes)
            by_stage[ch.stage] = dict(
                acc,
                window_histogram=dict(hist),
                groups=ch.groups,
                max_owner_rows=peak_rows,
                max_owner_quiet=max(x["quiet"] for x in lanes),
                max_owner_submits=max(x["submits"] for x in lanes),
                max_owner_rows_over_mean=peak_rows * AIV / acc["rows"] if acc["rows"] else None,
                rows_per_quiet=acc["rows"] / acc["quiet"] if acc["quiet"] else None,
            )
            if ch.source_map_batches is not None:
                by_stage[ch.stage]["source_map_batches"] = ch.source_map_batches
            if ch.unpack_bytes:
                by_stage[ch.stage]["local_unpack_bytes"] = acc["bytes"] + ch.unpack_bytes * acc["rows"]
            if self.case.pipe_layout != "off":
                by_stage[ch.stage]["wire_bytes_per_row"] = ch.width
                by_stage[ch.stage]["unpack_bytes_per_row"] = ch.unpack_bytes
        return dict(
            rank=self.rank,
            stages=by_stage,
            payload_bytes=sum(by_peer.values()),
            bytes_by_peer=dict(by_peer),
            bytes_by_owner=dict(by_lane),
        )

    def encode(self):
        """Flat uint32 ABI: one descriptor per contiguous segment, with arbitrary remote row indices."""
        local = sym = offset = 0
        offsets, indices = [], []
        for c in self.channels:
            offsets.append((local, sym, offset))
            indices.append(c.indices)
            local += c.local_rows * (c.width + c.scale + c.unpack_bytes)
            sym += c.sym_rows * (c.width + c.scale)
            offset += len(c.indices)
            if c.topk is not None:
                indices.append(c.topk)
                offset += len(c.topk)
        table, bounds = [], [0]
        for owner, ops in enumerate(self.lanes):
            previous = None
            for op in ops:
                c = self.channels[op.channel]
                # Standalone packed GET has exactly one transfer preceding each quiet.
                unpack = bool(c.unpack_bytes) and op.count == 0
                if unpack and (previous is None or previous.peer != op.peer or not previous.count
                               or previous.channel != op.channel or previous.first + previous.count > len(c.indices)):
                    raise ValueError("packed completion does not follow its GET")
                local_base, sym_base, ids = offsets[op.channel]
                if unpack and c.topk is not None:
                    ids += len(c.indices)
                table.append(
                    (
                        local_base, sym_base, ids,
                        c.local_rows,
                        c.sym_rows,
                        c.width,
                        c.scale,
                        (2 if self.case.mx_unpack else 3) if unpack else int(c.put),
                        c.batch,
                        self.qps[owner],
                        op.peer,
                        previous.first if unpack else op.first,
                        op.count,
                        previous.count if unpack else op.ns,
                    )
                )
                previous = op
            bounds.append(len(table))
        return (
            np.asarray(bounds, "<u4"),
            np.asarray(table, "<u4").reshape(-1, 14),
            np.concatenate(indices).astype("<u4"),
            local,
            sym,
        )
