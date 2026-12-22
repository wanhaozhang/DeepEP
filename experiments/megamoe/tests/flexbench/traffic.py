"""Analyze replica traffic without putting counters into the training kernel."""
from collections import Counter, defaultdict
from functools import lru_cache
import gzip
import importlib.util
from pathlib import Path
import shutil
import sys
import tempfile
from types import ModuleType
from unittest.mock import patch


def require(cond, message):
    if not cond:
        raise ValueError(message)


@lru_cache(maxsize=1)
def decoder():
    """Use the repository's Timer reader without importing torch or a wheel."""
    root = Path(__file__).resolve().parents[4]
    src = root / "experiments/megamoe/python/deep_ep_experimental/megamoe/timer/bf16"

    def load(name, path):
        spec = importlib.util.spec_from_file_location(name, path)
        mod = importlib.util.module_from_spec(spec)
        sys.modules[name] = mod
        spec.loader.exec_module(mod)
        return mod

    # Isolate these imports, including any existing deep_ep modules.
    with patch.dict(sys.modules):
        for package in ("deep_ep", "_flexbench_timer"):
            sys.modules[package] = ModuleType(package)
            sys.modules[package].__path__ = []
        load("deep_ep._timer", root / "deep_ep/_timer.py")
        load("_flexbench_timer.protocol", src / "protocol.py")
        parser = load("_flexbench_timer.trace_parser", src / "trace_parser.py")
        # Keep the DW1/DW2 family for early/assist SUMs, not just the display alias.
        parser._TASKS = {k: v for k, v in parser._TASKS.items() if k not in (0x4502, 0x4504)}
        return parser


def read_timer(folder, phase, rank):
    name = f"rank_{rank}_{phase}_time.bin"
    paths = [base / (name + ext) for base in (folder, folder / "timer") for ext in ("", ".gz")]
    found = [path for path in paths if path.is_file()]
    require(len(found) == 1, f"expected exactly one capture for {name}")
    path = found[0]
    if path.suffix != ".gz":
        return decoder().decode(path, rank)
    with tempfile.TemporaryDirectory() as tmp:
        raw = Path(tmp) / name
        with gzip.open(path, "rb") as src, raw.open("wb") as dst:
            shutil.copyfileobj(src, dst, 1024 * 1024)
        return decoder().decode(raw, rank)


def placement(ranks, home):
    """One dW contribution per nonempty guest, even for a multi-source home."""
    copies = ranks[0]["replica_copies"]
    world = len(ranks)
    require(len(copies) == world, "invalid replica table")
    owners = [defaultdict(list) for _ in ranks]
    for rank, record in enumerate(ranks):
        counts = record["physical_slot_counts"]
        require(record["replica_copies"] == copies and len(copies[rank]) == home, "inconsistent placement")
        require(len(counts) == 2 * home and min(counts) >= 0, "invalid physical counts")
        for slot, expert in enumerate(copies[rank], home):
            if expert < 0:
                require(not counts[slot], "active guest has no mapping")
                continue
            owner, local = divmod(expert, home)
            require(owner < world and owner != rank, "invalid replica owner")
            peers = owners[owner][local]
            if counts[slot]:
                peers.append(rank)
    return owners


def overlap(left, right):
    """Intersection of two sorted interval unions. Never sum concurrent lanes."""
    i = j = total = 0
    while i < len(left) and j < len(right):
        a, b = left[i]
        c, d = right[j]
        total += max(0, min(b, d) - max(a, c))
        if b < d:
            i += 1
        else:
            j += 1
    return total


def prefetch(events, phase, h, f, home, guests, spans):
    forward = phase == "forward"
    submit, retire = (0x4711, 0x4712) if forward else (0x4721, 0x4722)
    layout = {"w1": (f, h, 2), "w2": (h, f, 1)} if forward else {"w1": (h, 2*f, 1), "w2": (f, h, 1)}
    pending = defaultdict(list)
    stripes = {}
    workers = defaultdict(set)
    traffic = Counter()
    active = {slot: expert for slot, expert in enumerate(guests, home) if expert >= 0}
    for e in events:
        name, task = e["name"], e["task"]
        tag = task.get("task_flags")
        if name not in ("AIV_REPLICA_W1", "AIV_REPLICA_W2", "AIV_REPLICA_UDMA_RETIRE"):
            continue
        start, end = e["start_cycle"], e["end_cycle"]
        queue = e["core_id"], task["n_start"]
        if tag == retire:
            submitted = pending.pop(queue, [])
            require(submitted and submitted[-1][1] <= start, "unpaired weight quiet")
            spans["weight_inflight"].append((submitted[0][0], end))
            continue
        require(tag in (submit, 0, 0x4278), f"unknown replica transfer {tag}")
        kind = "get" if tag == submit else "mte"
        matrix = name[-2:].lower()
        rows, cols, planes = layout[matrix]
        slot, first, size = task["expert_id"], task["row_start"], task["row_count"]
        require(slot in active and 0 <= first < first + size <= rows and first % 256 == size % 256 == 0
                and task["n_count"] == task["k_count"] == cols, "invalid weight stripe")
        if kind == "get":
            require(task["peer_rank"] == active[slot] // home, "wrong weight source")
            pending[queue].append((start, end))
        spans[matrix + "_" + kind].append((start, end))
        # Workers slice the same logical stripe. Charge data + MX scales once.
        for row in range(first, first + size, 256):
            key = matrix, slot, row
            require(stripes.setdefault(key, kind) == kind, "mixed transports on one stripe")
            require(e["group_id"] not in workers[key], "duplicate weight lane")
            workers[key].add(e["group_id"])
    require(not pending, "weight GET without quiet")
    for matrix, (rows, cols, planes) in layout.items():
        for slot in active:
            for row in range(0, rows, 256):
                key = matrix, slot, row
                require(key in stripes, f"missing weight stripe {key}")
                traffic[f"{matrix}_{stripes[key]}"] += 256 * cols * planes * 33 // 32
    return traffic


def owner(events, owners, counts, h, f, spans):
    """Classify source bytes for each final tile, not each poll/issue."""
    shapes = {1: (2*f, h), 2: (h, f)}
    traffic, outstanding, x = Counter(), {}, {}
    active = {i for i, peers in owners.items() if peers or not counts[i]}
    seen = set()
    for e in events:
        name, t, core = e["name"], e["task"], e["core_id"]
        start, end = e["start_cycle"], e["end_cycle"]
        tag = t.get("task_flags", 0)
        if name in ("AIV_BW_REDISPATCH_X_SUBMIT", "AIV_BW_REDISPATCH_X_WAIT"):
            key = core, t["peer_rank"], t["expert_id"], t["row_start"], t["row_count"]
            if name.endswith("SUBMIT"):
                require(key not in x, "duplicate X submit")
                x[key] = start
            else:
                require(key in x and x[key] <= start, "unpaired X wait")
                spans["x_inflight"].append((x.pop(key), end))
        if 0x4270 <= tag <= 0x4274 or (name == "AIV_BW_COMBINE_WAIT" and tag == 0x4231):
            spans["dx_quiet"].append((start, end))
        if name == "AIV_BW_COMBINE_PUT":
            spans["dx_put"].append((start, end))
        if name in ("AIV_BW_UNPERMUTE", "AIV_BW_UNPERMUTE_FALLBACK"):
            spans["unpermute"].append((start, end))
        if name == "AIV_BW_DP_REDUCE":
            spans["dp_reduce"].append((start, end))
        issue = 0x47F1 <= tag <= 0x47F3
        if not issue and name not in ("AIV_BW_OWNER_DW1_SUM", "AIV_BW_OWNER_DW2_SUM"):
            continue
        m = 1 if "_DW1_" in name else 2
        slot, row, col = t["expert_id"], t["row_start"], t["n_start"]
        key = m, slot, row, col
        rows, cols = shapes[m]
        require(slot in active and 0 <= row < rows and 0 <= col < cols and not row % 128 and not col % 256
                and (t["row_count"], t["n_count"]) == (128, 256), f"invalid owner coordinates {key}")
        peers = owners[slot]
        if issue or 0x47E1 <= tag <= 0x47E3 or 0x47C1 <= tag <= 0x47C3:
            mask = tag & 3
        elif tag in (0x47D1, 0x47D2, 0x47D3):
            mask = 1
        else:
            require(tag in (0, 0x4502, 0x4504), f"unrecognized owner tag {tag:#x}")
            mask = 0
        require(mask < 1 << len(peers), f"GET exceeds live sources {key}")
        if mask:
            require(t["peer_rank"] in peers, "invalid dW contributor")
        if issue:
            require(core not in outstanding, "unretired owner request")
            outstanding[core] = key, mask, end
            continue
        if 0x47E1 <= tag <= 0x47E3:
            pending = outstanding.pop(core, None)
            require(pending and pending[:2] == (key, mask) and pending[2] <= start, "unpaired owner GET")
            spans["owner_pending"].append((pending[2], start))
        require(key not in seen, f"duplicate dW tile {key}")
        seen.add(key)
        if mask:
            spans["owner_get_service"].append((start, end))
        spans["owner_sum"].append((start, end))
        # FlexBal partial tiles are FP32. Empty mapped owners may write
        # a zero tile, which has no network payload.
        gets = mask.bit_count()
        traffic[f"dw{m}_get"] += gets * 128 * 256 * 4
        traffic[f"dw{m}_mte"] += (len(peers) - gets) * 128 * 256 * 4
    require(not outstanding and not x, "incomplete owner or X transfer")
    require(len(seen) == len(active) * 3*h*f // (128*256), "incomplete owner coverage")
    return traffic


def audit(events, meta, record, cfg, owners, phase):
    h, f, home = cfg["hidden"], cfg["ffn"], cfg["expert_per_rank"]
    require(meta["phase"] == phase and (meta["H"], meta["F"], meta["M"], meta["topk"],
            meta["experts_per_rank"]) == (h, f, cfg["seq"], cfg["topk"], 2*home), "capture shape mismatch")
    require(h % 256 == f % 256 == 0, "requires whole 256-row weight stripes")
    require(record.get("timer_exact") is True, "missing or inexact Timer check")
    events.sort(key=lambda e: e["start_cycle"])
    origin = min(e["start_cycle"] for e in events if e["name"] == "KERNEL_TIMING")
    spans = defaultdict(list)
    traffic = prefetch(events, phase, h, f, home, record["replica_copies"][record["rank"]], spans)
    if phase == "backward":
        owner_bytes = owner(events, owners, record["physical_slot_counts"], h, f, spans)
        traffic.update(owner_bytes)
    parser = decoder()
    units = parser.p.CYCLE_TO_US
    merged = {k: parser.merge_intervals(values) for k, values in spans.items()}
    duration = {k: sum(b-a for a, b in intervals) / units for k, intervals in merged.items()}
    last = {k: (intervals[-1][1] - origin) / units for k, intervals in merged.items() if intervals}
    overlaps = {}
    for a in ("weight_inflight", "owner_pending", "owner_get_service"):
        for b in ("x_inflight", "dx_quiet", "dx_put"):
            if a in merged and b in merged:
                overlaps[a + "_with_" + b] = overlap(merged[a], merged[b]) / units
    return dict(rank=record["rank"], bytes=dict(traffic), union_us=duration, end_us=last, overlap_us=overlaps)
