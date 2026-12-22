"""Entry point for the independent, source-tree communication benchmark."""

import argparse
from collections import Counter
from dataclasses import asdict, replace
from hashlib import sha256
import json
import os
from pathlib import Path

from .plan import Case, Program
from .routes import EPS, MODELS, Routes, Shape
from .verify import check_plan


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=["plan", "run", "matrix"])
    p.add_argument("--model", choices=MODELS, default="p2small")
    p.add_argument("--ep", type=int, choices=EPS, default=32)
    p.add_argument("--tokens", type=int, choices=(4096, 8192), default=4096)
    p.add_argument("--expert-per-rank", type=int, help="override routed experts per rank (1..128), routed plan/run only")
    p.add_argument("--hidden", type=int, help="override H for a routed plan/run, multiple of 256")
    p.add_argument("--node-id", choices=("hostname", "hccl-ip"), default="hostname")
    p.add_argument("--gloo-store", help="optional new shared FileStore path for this run")
    p.add_argument("--rank", type=int, help="plan a single destination; default covers every rank")
    p.add_argument(
        "--routing",
        default="balanced",
        choices=["balanced", "fixed", "random", "expert_hot", "rank_hot", "node_hot", "trace"],
    )
    p.add_argument("--routes", help="ordered TopK expert IDs, [EP,M,K] .npy")
    p.add_argument("--seed", type=int, default=20260825)
    p.add_argument("--stages", default="dispatch", help="comma-separated dispatch,combine,x,dy,dx")
    p.add_argument("--groups", type=int, default=0)
    p.add_argument("--wave-policy", choices=("edge", "extra-round"), default="extra-round", help="automatic forward schedule for uneven ranks")
    p.add_argument("--head", type=int, default=0, help="optional first wave group budget")
    p.add_argument("--tail", type=int, default=0, help="optional last wave group reservation")
    p.add_argument("--edge-groups", type=int, default=0, help="smaller wave budget at both edges, excludes head/tail")
    p.add_argument("--edge-waves", type=int, default=2, help="opening waves and tail threshold in steady waves")
    p.add_argument("--submit", type=int, default=0, help="WQEs per submission")
    p.add_argument("--window", type=int, help="rows per completion window, packed requests for raw mode")
    p.add_argument(
        "--dy-source-bands", action="store_true",
        help="EP16/32 dY only: assign source ranks to AIV1 lanes, default window 128 rows",
    )
    p.add_argument("--dy-map-rows", type=int, choices=(96, 128), help="dY route map capacity per copy, default 128")
    p.add_argument("--x-source-bands", action="store_true", help="replay X per expert/source with a 128-row first window")
    p.add_argument("--mx-packed", action="store_true", help="read a prepacked data + scale row in one GET")
    p.add_argument("--mx-unpack", action="store_true", help="include unpacking --mx-packed rows into separate local planes")
    p.add_argument("--pipe-layout", choices=("off", "pure", "unpack"), default="off",
                   help="EP32 P2 Small aligned packet: pure GET or GET + six-slot unpack")
    p.add_argument("--owner-xor4", action="store_true", help="swap X/dY source assignments, keep owner QPs unchanged")
    p.add_argument("--rotate-partial-waves", action="store_true", help="rotate Dispatch jobs even on partial M256 waves")
    p.add_argument("--turn", type=int, default=0, help="forward dispatch rows per steady turn")
    p.add_argument("--gap-us", type=float, default=0)
    p.add_argument("--timing", help="timing.json from training, or group-ready trace")
    p.add_argument("--arm", default="base")
    p.add_argument("--raw-bytes", type=int, default=0, help="synthetic unpaced row size")
    p.add_argument("--pack", type=int, default=1)
    p.add_argument("--rows", type=int, default=4096, help="synthetic rows per rank")
    p.add_argument("--hop", type=int, default=1, help="raw remote node distance in rank order")
    p.add_argument("--plane", choices=("both", "six", "two"), default="both")
    p.add_argument("--sweep", choices=("window", "wave", "edges", "joint", "plane", "hop", "submit", "dy", "mx", "pipe"))
    p.add_argument("--reverse", action="store_true", help="append reverse-order repeat")
    p.add_argument("--out", help="new JSON output, required for run")
    p.add_argument("--lib", help="locally built libcommbench.so for run")
    p.add_argument("--cycles-per-us", type=int, default=1000)
    p.add_argument("--warmup", type=int, default=3)
    p.add_argument("--loops", type=int, default=23)
    return p


def cases(args):
    if args.action == "matrix" and args.expert_per_rank is not None:
        raise ValueError("matrix uses the preset global expert counts")
    if args.action == "matrix" and args.hidden is not None:
        raise ValueError("matrix uses preset hidden dimensions")
    s = Shape(args.model, args.ep, args.tokens, args.expert_per_rank, args.hidden)
    c = Case(
        s,
        tuple(args.stages.split(",")),
        args.groups,
        args.submit,
        args.window,
        args.turn,
        args.gap_us,
        args.raw_bytes,
        args.pack,
        args.rows,
        args.hop,
        args.plane,
        args.head,
        args.tail,
        args.edge_groups,
        args.edge_waves,
        args.dy_source_bands,
        args.dy_map_rows,
        args.rotate_partial_waves,
        args.wave_policy,
        args.x_source_bands,
        args.mx_packed,
        args.mx_unpack,
        args.pipe_layout,
        args.owner_xor4,
    )
    if (c.dy_source_bands or c.x_source_bands) and args.timing:
        raise ValueError("source bands accept route IDs, not forward Combine release times")
    if c.raw_bytes and (args.routes or args.routing != "balanced" or args.timing):
        raise ValueError("no routed inputs for synthetic bandwidth")
    if args.sweep in ("plane", "hop") and not c.raw_bytes:
        raise ValueError("plane/hop sweeps require raw bytes")
    if args.sweep in ("window", "wave", "joint") and (c.stages != ("dispatch",) or c.raw_bytes):
        raise ValueError("window/wave/joint sweep is for forward routed dispatch")
    if args.sweep == "joint" and (c.groups or c.head or c.tail or c.edge_groups or c.turn or c.window):
        raise ValueError("joint sweep defines its own wave budgets, turn and window")
    if args.sweep == "pipe":
        if c.pipe_layout != "off" or c.mx_packed:
            raise ValueError("pipe sweep sets its own packing")
        out = ([] if c.stages == ("dispatch",) else [c]) + [
            replace(c, pipe_layout=mode) for mode in ("pure", "unpack")
        ]
    elif args.sweep == "mx":
        if not (c.x_source_bands or c.dy_source_bands) or c.submit or c.mx_packed:
            raise ValueError("mx sweep requires source bands and sets its own submission and packing")
        out = [replace(c, submit=32), replace(c, submit=64),
               replace(c, submit=32, mx_packed=True), replace(c, submit=32, mx_packed=True, mx_unpack=True)]
    elif args.sweep == "dy":
        if not c.dy_source_bands or args.dy_map_rows is not None or c.window is not None:
            raise ValueError("dy sweep requires --dy-source-bands and sets its own map and window")
        out = [replace(c, dy_map_rows=m, window=w) for m in (96, 128) for w in (64, 128)]
    elif args.sweep == "window":
        out = [replace(c, turn=t, window=w) for t, w in [(24, 24), (24, 48), (48, 24), (48, 48), (64, 64)]]
        cap = Case(s).params("dispatch")[1]
        if cap > 64:
            out.append(replace(c, turn=cap, window=cap))
    elif args.sweep == "wave":
        out = [replace(c, groups=g, turn=8 * g, window=8 * g) for g in (4, 6, 8, 12)]
    elif args.sweep == "joint":
        out = [replace(c, groups=g, turn=8 * g, window=8 * g) for g in (6, 8, 12, 16)]
        out.append(replace(out[-1], edge_groups=8))
    elif args.sweep == "edges":
        if c.raw_bytes or args.timing or set(c.stages) - {"dispatch", "combine"}:
            raise ValueError("edge sweeps need untimed forward routes or synthetic group gaps")
        out = [replace(c, head=h, groups=g, tail=t) for h, g, t in ((0, 0, 0), (4, 6, 4), (4, 8, 4), (6, 8, 4))]
    elif args.sweep == "plane":
        out = [replace(c, plane=p) for p in ("both", "six", "two")]
    elif args.sweep == "hop":
        out = [replace(c, hop=h) for h in range(1, s.ep // 8)]
    elif args.sweep == "submit":
        out = [replace(c, submit=b) for b in (2, 4, 6, 8, 12, 16, 24, 32)]
    else:
        out = [c]
    return out + out[::-1] if args.reverse else out


def inputs(args, configs):
    c = configs[0]
    routes = None if c.raw_bytes else Routes(c.shape, args.routing, args.seed, args.routes)
    timing = None
    meta = dict(
        schema="commbench/1",
        configs=[dict(asdict(v), resolved={st: v.params(st) for st in v.stages}) for v in configs],
        release="fixed_group_gap" if c.gap_us else "unpaced",
        traffic="synthetic" if c.raw_bytes else args.routing,
        route_sha256=routes.digest if routes else None,
        seed=args.seed,
        execution="interleaved" if len(c.stages) > 1 else "single",
        peer_scope="cross_node",
        workers=32,
        ranks_per_node=8,
        source_sha256={f.name: sha256(f.read_bytes()).hexdigest() for f in sorted(Path(__file__).parent.glob("*.py"))},
    )
    if c.shape.hidden is None:
        for cfg in meta["configs"]:
            del cfg["shape"]["hidden"]
    if c.shape.expert_per_rank is None:
        for cfg in meta["configs"]:
            del cfg["shape"]["expert_per_rank"]  # Preserve the original commbench/1 preset shape.
    else:
        meta["routed_experts"] = c.shape.dims[3]
    for cfg in meta["configs"]:
        if args.sweep != "pipe" and cfg["pipe_layout"] == "off" and not cfg["owner_xor4"]:
            del cfg["pipe_layout"], cfg["owner_xor4"]
        if not cfg["x_source_bands"] and not cfg["mx_packed"] and cfg["submit"] <= 32 and args.sweep != "mx":
            for key in ("x_source_bands", "mx_packed", "mx_unpack"):
                del cfg[key]
    if args.timing:
        blob = Path(args.timing).read_bytes()
        doc = json.loads(blob)
        timing = doc["per_rank"][args.arm]
        if set(timing) != {str(r) for r in range(c.shape.ep)}:
            raise ValueError("incomplete trace")
        if doc.get("route_sha256") not in (None, routes.digest):
            raise ValueError("trace route hash mismatch")
        modes = {
            "group_ready" if "ready_us" in wave else "wave_combine_start_proxy"
            for rank in timing.values()
            for wave in rank["waves"]
        }
        if len(modes) != 1:
            raise ValueError("empty/mixed trace release modes")
        if (modes == {"group_ready"} or args.routing != "balanced") and not doc.get("route_sha256"):
            raise ValueError("exact timing or non-balanced routing requires route_sha256")
        meta.update(
            release=modes.pop(),
            trace_sha256=sha256(blob).hexdigest(),
            arm=args.arm,
            trace_route_hash_checked=bool(doc.get("route_sha256")),
        )
    return routes, timing, meta


def describe(c, routes, timing, rank):
    ranks = range(c.shape.ep) if rank is None else [rank]
    results = []
    for r in ranks:
        p = Program(c, r, routes, timing)
        check_plan(p)
        results.append(p.summary())
    mean = {}
    for st in c.stages:
        counts = Counter()
        for row in results:
            counts.update({k: v for k, v in row["stages"][st].items() if isinstance(v, int)})
        mean[st] = {k: n / len(results) for k, n in counts.items()}
        for key in ("max_owner_rows_over_mean", "rows_per_quiet"):
            values = [r["stages"][st][key] for r in results if r["stages"][st][key] is not None]
            mean[st][key] = sum(values) / len(values) if values else None
    return dict(rank_mean=mean, ranks=results)


def main():
    p = parser()
    args = p.parse_args()
    if args.action != "run" and (args.node_id != "hostname" or args.gloo_store is not None):
        p.error("--node-id and --gloo-store are for run only")
    if args.action == "matrix":
        if args.routes or args.timing or args.rank is not None:
            p.error("matrix uses generated routes at rank 0 for every shape")
        # Cheap structural screening, never presented as measured bandwidth.
        doc = dict(status="cpu_plan", scope="rank0", matrix=[])
        # Apply the same scope as Case before creating shapes. In particular
        # a packet sweep includes a normal dual-GET arm but all arms share EP32.
        packet = args.sweep == "pipe" or args.pipe_layout != "off" or args.owner_xor4
        models = ("p2small",) if packet else MODELS
        eps = (16, 32) if args.dy_source_bands or args.x_source_bands else EPS
        for model in models:
            for ep in ((32,) if packet else eps):
                a = argparse.Namespace(**vars(args))
                a.model, a.ep = model, ep
                configs = cases(a)
                routes, _, meta = inputs(a, configs)
                results = [describe(c, routes, None, 0)["rank_mean"] for c in configs]
                doc["matrix"].append(dict(meta, results=results))
    else:
        configs = cases(args)
        routes, timing, meta = inputs(args, configs)
        if args.action == "run":
            if (
                not args.out
                or not args.lib
                or args.rank is not None
                or args.warmup < 1
                or args.loops < 1
                or Path(args.out).exists()
                or not Path(args.out).parent.is_dir()
            ):
                p.error("run needs --lib, new --out, warmups and samples, and all ranks")
            from .npu import run

            run(args, (Program(c, int(os.environ["RANK"]), routes, timing) for c in configs), meta)
            return
        doc = dict(meta, status="cpu_plan", results=[describe(c, routes, timing, args.rank) for c in configs])
    if args.out:
        with Path(args.out).open("x", encoding="utf8") as out:
            json.dump(doc, out, ensure_ascii=False)
    elif args.action == "matrix":
        for row in doc["matrix"]:
            print(json.dumps([row["configs"][0]["shape"], row["results"]]))
    else:
        print(
            json.dumps(
                dict(
                    meta, status="cpu_plan", selected_rank=args.rank, results=[r["rank_mean"] for r in doc["results"]]
                ),
                indent=2,
            )
        )


if __name__ == "__main__":
    main()
