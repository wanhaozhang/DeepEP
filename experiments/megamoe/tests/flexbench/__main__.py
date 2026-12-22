"""Read FlexBal training reports and, optionally, rank-local Timer captures."""
import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
from statistics import median

from .traffic import audit, placement, read_timer, require


def summarize(ranks, cfg, peak):
    """Forward/backward P50 and same-round, same-rank paired P50."""
    samples = [r["kernel_ms"] for r in ranks]
    n = len(samples[0]["forward"])
    require(n and all(len(r[k]) == n for r in samples for k in ("forward", "backward")), "sample counts")
    pairs = [[(x, y, x+y) for x, y in zip(r["forward"], r["backward"])] for r in samples]
    require(all(math.isfinite(t) and t > 0 for r in pairs for p in r for t in p), "bad kernel timing")
    results = {}
    ideal = 6 * cfg["seq"] * cfg["hidden"] * cfg["ffn"] * (cfg["topk"] + 1) / (peak * 1e9)
    for j, key in enumerate(("forward", "backward", "paired")):
        times = [max(rank[i][j] for rank in pairs) for i in range(n)]
        mid = median(times)
        results[key] = dict(p50_ms=mid, p95_ms=sorted(times)[math.ceil(.95*n)-1],
                            mfu_pct=100 * (j+1) * ideal / mid)
    return dict(rounds=n, peak_tflops=peak, **results)


def load(folder):
    report = json.loads((folder / "report.json").read_bytes())
    cfg = report["config"]
    require(report["passed"] and cfg["flexbal"] and cfg["fuse_shared_and_redispatch"],
            "requires a passed fused FlexBal run")
    ranks = sorted(report["ranks"], key=lambda r: r["rank"])
    require(ranks and [r["rank"] for r in ranks] == list(range(report["ep"])), "incomplete ranks")
    outputs = {"y", "dx", "dtopk_weights", "counts", "dw1", "dw2", "shared_dw1", "shared_dw2"}
    for record in ranks:
        bits = record["bitwise_equal"]
        require(outputs <= bits.keys() and all(bits.values()), "missing or failed output check")
        require(all(record["weight_grad_dtypes"].get(k) == "torch.float32" for k in outputs if "dw" in k),
                "requires native FP32 dW")
        require(record.get("entry_exact", True) and record.get("timer_exact", True), "entry/Timer mismatch")
        require(record["plan_digest"] == ranks[0]["plan_digest"]
                and record.get("perf_plan_digest", record["plan_digest"]) == record["plan_digest"],
                "placement changed between ranks or captures")
    return cfg, ranks


def run(folder, phases, subset, peak):
    cfg, ranks = load(folder)
    chosen = sorted(subset) if subset else list(range(len(ranks)))
    require(len(set(chosen)) == len(chosen) and 0 <= min(chosen) <= max(chosen) < len(ranks), "rank selection")
    owners = placement(ranks, cfg["expert_per_rank"])
    summary = dict(ep=len(ranks), plan=ranks[0]["plan_digest"], checked_outputs=len(ranks)*8,
                   report_sha256=hashlib.sha256((folder/"report.json").read_bytes()).hexdigest(),
                   shape={k: cfg[k] for k in ("seq", "hidden", "ffn", "topk", "expert_per_rank")})
    summary["config"] = {key: cfg[key] for key in (
        "weight_quant", "weight_grad_dtype", "swiglu_limit", "save_gmm1_output",
        "shared_gmm1_save_type", "timer", "flexbal_planner", "flexbal_proportional",
    ) if key in cfg}
    if all(r.get("output_sha256") for r in ranks):
        hashes = json.dumps([r["output_sha256"] for r in ranks], sort_keys=True)
        summary["outputs_sha256"] = hashlib.sha256(hashes.encode()).hexdigest()
    if any("kernel_ms" in r for r in ranks):
        require(all(r.get("kernel_alignment") == "device" for r in ranks), "use --kernel-benchmark device")
        summary["kernel"] = summarize(ranks, cfg, peak)
    for phase in phases:
        rows = []
        for rank in chosen:
            events, meta = read_timer(folder, phase, rank)
            rows.append(audit(events, meta, ranks[rank], cfg, owners[rank], phase))
            del events
        volumes = Counter()
        for row in rows:
            volumes.update(row["bytes"])
        coverage = {}
        for key in ("w1", "w2", "dw1", "dw2"):
            get = volumes[key + "_get"]
            total = get + volumes[key + "_mte"]
            if total:
                coverage[key] = 100 * get / total
        summary[phase] = dict(partial=len(rows) != len(ranks), ranks=rows,
                              payload_bytes=dict(volumes), udma_pct=coverage)
    return summary


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path, help="existing run_flexbal_training.py output directory")
    p.add_argument("--phase", choices=("forward", "backward", "both", "off"), default="backward")
    p.add_argument("--ranks", type=int, nargs="+", help="limit Timer decoding only; kernel metrics use all ranks")
    p.add_argument("--peak", type=float, default=864)
    p.add_argument("--out", type=Path, help="new JSON file (default stdout)")
    args = p.parse_args()
    if not 0 < args.peak < float("inf") or (args.phase == "off" and args.ranks):
        p.error("check --peak and --ranks")
    phases = ["forward", "backward"] if args.phase == "both" else [] if args.phase == "off" else [args.phase]
    doc = json.dumps(run(args.directory, phases, args.ranks, args.peak), indent=2, allow_nan=False)
    if args.out:
        with args.out.open("x", encoding="utf8") as f:
            print(doc, file=f)
    else:
        print(doc)


if __name__ == "__main__":
    main()
