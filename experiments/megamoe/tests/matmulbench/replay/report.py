"""Offline independent-card statistics. No torch, CANN or device access."""

import argparse
import hashlib
import json
import math
from pathlib import Path
from statistics import median

from .matrix import arms
from .plan import PRESETS, STAGES, Plan


def require(test, message):
    if not test:
        raise ValueError(message)


def legacy(data, layer):
    """Convert the archived 48c38da9 six-GMM schema; reverse was a two-stage subset."""
    if layer != "gemm":
        return
    result = {}
    for row in data["results"]:
        require(row["bitwise"] and row["name"] == "p2" and row["experts"] == 8, "invalid legacy GMM")
        stage = row["stage"]
        ref = {stage: row["reference_sha256"]}
        item = result.setdefault(stage, dict(reference=ref, passed=True, samples_ms={}))
        require(
            item["reference"] == ref and row["tile"] not in item["samples_ms"], "inconsistent matrix reference"
        )
        item["samples_ms"][row["tile"]] = row["samples_ms"]
    data["results"] = result
    data["lib"] = data["lib_sha256"]


def check_pipeline(data):
    require(len(data["references"]) == 11, "incomplete output hashes")
    require(set(data["ready"]) == {"fwd2", "fwd3", "bwd2", "bwd3"}, "missing readiness checks")
    for flags in data["ready"].values():
        require(flags and all(v[-1] == 0 for v in flags.values()), "ready counter mismatch")
    expected = [
        (op, i, count)
        for op, counts in [("fwd", [2, 4, 4, 2, 1, 1]), ("bwd", [4, 7, 7, 4, 1, 1, 1, 1])]
        for i, count in enumerate(counts)
    ]
    checks = [(op, i, n) for op, i, _, n in data["checks"]]
    require(
        len(checks) == 2 * len(expected)
        and all(
            sorted(part) == sorted(expected) for part in (checks[: len(expected)], checks[len(expected) :])
        ),
        "missing before/after comparisons",
    )
    if data["rank"] == 0:
        require(
            data.get("independent")
            == dict(
                fwd=dict(sh_gate_up=0, sh_down=0),
                bwd=dict(shared_dhp=0, shared_dx=0, shared_dw1=0, shared_dw2=0),
            ),
            "shared GMM mismatch",
        )
    for scope in ("full", "shared", "individual"):
        rows = data["timings"][scope]
        require([x["sample"] for x in rows] == list(range(data["loops"])), "missing sample")


def summarize(layer, folders, peak=864, legacy_p2=False):
    require(
        0 < peak < float("inf") and len(set(d.resolve() for d in folders)) == len(folders),
        "bad peak or duplicate run",
    )
    refs = {}
    metadata = None
    samples = {}
    runs = []
    for directory in folders:
        files = sorted(directory.glob("rank_*.json"))
        require(files, "missing rank JSONs")
        if legacy_p2:
            manifest = (
                directory.parent
                / {"gemm": "reports.sha256", "wave": "results.sha256", "pipeline": "act_results.sha256"}[layer]
            )
            hashes = {name: h for h, name in (line.split() for line in manifest.read_text().splitlines())}
        for i in range(len(files)):
            path = directory / f"rank_{i}.json"
            raw = path.read_bytes()
            data = json.loads(raw)
            require(data["rank"] == i and data.get("complete") and "error" not in data, f"incomplete {path}")
            if legacy_p2:
                require(
                    hashes.get(f"{directory.name}/{path.name}") == hashlib.sha256(raw).hexdigest(),
                    f"archived SHA-256 mismatch {path}",
                )
                require("plan" not in data and len(files) == 4, "legacy expects the four original cards")
                legacy(data, layer)
                plan = Plan(*PRESETS["p2small"])
            else:
                plan = Plan(**data["plan"]["shape"])
                require(data["plan"] == plan.describe(), "inconsistent shape or scheduling metadata")
            config = data if layer == "pipeline" else data["config"]
            loops = config["loops"]
            require(
                config.get("devices", 4 if legacy_p2 else None) == len(files) and loops > 0,
                "missing card or samples",
            )
            meta = dict(
                plan=plan.describe(),
                lib=data["lib"],
                seed=config["seed"],
                devices=len(files),
                warmup=config["warmup"],
                batch=config.get("batch", 1),
            )
            if metadata is None:
                metadata = meta
            require(meta == metadata, "cannot pool different plans, binaries, devices, seeds or warmups")
            run = dict(loops=loops, reverse=config["reverse"], directory=directory.name)
            if i == 0:
                runs.append(run)
            require(runs[-1] == run, "different loop count or ordering within a run")

            def collect(scope, key, values):
                require(
                    len(values) == loops and all(math.isfinite(v) and v > 0 for v in values),
                    f"invalid sample in {path}: {scope} {key}",
                )
                samples.setdefault((scope, key), {}).setdefault(i, []).extend(values)

            if layer == "pipeline":
                check_pipeline(data)
                if refs:
                    require(refs == data["references"], "output mismatch across cards or runs")
                refs = data["references"]
                for scope, modes in [("full", [1, 2]), ("shared", [0, 3]), ("individual", [4, 5, 6, 7])]:
                    rows = data["timings"][scope]
                    for mode in modes:
                        for side in ("fwd", "bwd", "sum"):
                            if scope == "individual" and (side == "sum" or (side == "fwd" and mode >= 6)):
                                continue
                            vals = [
                                x["fwd" + str(mode)] + x["bwd" + str(mode)]
                                if side == "sum"
                                else x[side + str(mode)]
                                for x in rows
                            ]
                            collect(scope, side + str(mode), vals)
            else:
                results = data["results"]
                stages = set(STAGES)
                if layer == "wave":
                    stages.add("joint")
                if legacy_p2 and layer == "gemm" and config["reverse"]:
                    stages = {"gmm1", "dw2"}
                require(set(results) == stages and data.get("layer", layer) == layer, "missing or wrong stages")
                for stage, result in results.items():
                    expected = {tag for tag, *_ in arms(stage, plan, layer)}
                    require(
                        result["passed"] and set(result["samples_ms"]) == expected,
                        "missing tile or wave control",
                    )
                    require(
                        set(result["reference"]) == ({"gmm1", "gmm2"} if stage == "joint" else {stage}),
                        "missing reference",
                    )
                    for op, h in result["reference"].items():
                        require(h and refs.setdefault(op, h) == h, "reference mismatch across runs")
                    for key, x in result["samples_ms"].items():
                        collect(stage, key, [v * 1000 for v in x])

    summary = []

    def add(scope, op, left, right, ideal):
        def series(key, card):
            if scope == "dhp" and layer == "wave" and key in ("wave", "order"):
                return [samples[scope, key + str(p)][card] for p in plan.pivots]
            return [samples[scope, key][card]]

        cards = []
        for i in range(metadata["devices"]):
            a, b = series(left, i), series(right, i)
            require(len({len(x) for x in a + b}) == 1, "unpaired sample counts")
            # First pool repeats within each dHp pivot; for paired deltas first
            # reduce the pivots within a round. Never align independent cards.
            cards.append(
                (
                    median(map(median, a)),
                    median(map(median, b)),
                    median(median(y) - median(x) for x, y in zip(zip(*a), zip(*b))),
                )
            )
        base, test, paired = map(median, zip(*cards))
        summary.append(
            dict(
                scope=scope,
                stage=op,
                control=left,
                candidate=right,
                ideal_us=ideal,
                base_us=base,
                p50_us=test,
                delta_us=test - base,
                paired_delta_us=paired,
                base_mfu_pct=100 * ideal / base,
                mfu_pct=100 * ideal / test,
                card_p50_us=[v[1] for v in cards],
            )
        )

    def unit(rows):
        return 2 * rows * plan.hidden * plan.ffn / (peak * 1e6)

    if layer == "pipeline":
        for scope, a, b, rows in [("full", 1, 2, plan.total + plan.tokens), ("shared", 0, 3, plan.tokens)]:
            for op, f in [("fwd", 3), ("bwd", 6), ("sum", 9)]:
                add(scope, op, op + str(a), op + str(b), unit(rows) * f)
        for op, key, f in zip(STAGES, ("fwd4", "fwd5", "bwd4", "bwd5", "bwd6", "bwd7"), (2, 1, 1, 2, 2, 1)):
            add("individual", op, key, key, unit(plan.tokens) * f)
    else:
        for stage in (*STAGES, "joint"):
            if not any(op == stage for op, _ in samples):
                continue
            if layer == "gemm":
                keys = [x[0] for x in arms(stage, plan, layer)]
                baseline = "tail_half" if stage == "dw2" else "256x256"
            else:
                keys = {"dhp": ["slice_only", "order", "wave"], "joint": ["wave", "full_lag", "wave_lag"]}.get(
                    stage, ["wave"]
                )
                baseline = "full"
            for key in keys:
                f = 3 if stage == "joint" else 2 if stage in ("gmm1", "dx", "dw1") else 1
                add(stage, stage, baseline, key, unit(plan.total) * f)
    result = dict(layer=layer, **metadata, peak_tflops=peak, runs=runs, references=refs, results=summary)
    if layer != "pipeline" and set(refs) == set(STAGES):
        # Descriptive sum of isolated medians only. Never mix this with paired Event timing.
        chosen = {
            stage: ("wave" if layer == "wave" else "tail_half" if stage == "dw2" else "256x256")
            for stage in STAGES
        }
        selected = [v for v in summary if chosen.get(v["stage"]) == v["candidate"]]
        require(len(selected) == len(STAGES), "ambiguous six-stage summary")
        total = sum(v["p50_us"] for v in selected)
        result["sum_of_isolated_p50"] = {
            "us": total,
            "mfu_pct": 100 * sum(v["ideal_us"] for v in selected) / total,
        }
    return result


def display(result):
    for v in result["results"]:
        print(
            f"{v['scope']:11} {v['stage']:5} {v['candidate']:14} {v['p50_us']:10.3f} us  "
            f"MFU {v['mfu_pct']:6.2f}%  delta {v['delta_us']:+8.3f} us"
        )

    if "sum_of_isolated_p50" in result:
        v = result["sum_of_isolated_p50"]
        print(f"sum of independent medians {v['us']:.3f} us  MFU {v['mfu_pct']:.2f}%")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", required=True, choices=("gemm", "wave", "pipeline"))
    parser.add_argument(
        "--legacy-p2", action="store_true", help="read the 48c38da9 P2 archive and verify its manifest"
    )
    parser.add_argument("--peak", type=float, default=864)
    parser.add_argument("--json", action="store_true")
    parser.add_argument("folders", nargs="+", type=Path)
    options = parser.parse_args()
    result = summarize(options.mode, options.folders, options.peak, options.legacy_p2)
    if options.json:
        print(json.dumps(result, indent=2))
    else:
        display(result)
