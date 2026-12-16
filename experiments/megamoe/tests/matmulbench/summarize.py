"""Aggregate per-device medians for one matmulbench sweep, without pairing unrelated ranks."""

import argparse
import collections
import csv
import json
import math
from pathlib import Path
import statistics
import sys


def summarize(reports, devices, peak=864.0):
    if devices < 1 or len(reports) != devices or {r["rank"] for r in reports} != set(range(devices)):
        raise ValueError("missing or duplicate ranks")
    if len({r["device"] for r in reports}) != devices:
        raise ValueError("expected independent cards on one host")
    if not math.isfinite(peak) or peak <= 0:
        raise ValueError("peak TFLOP/s must be positive")
    config_keys = ("abi", "lib_sha256", "seed", "warmup", "loops", "batch", "experts", "packed_x",
                   "split_edges", "tiles", "reverse", "wave_rows", "reset_cursor", "shapes", "rows")
    per_case = collections.defaultdict(dict)
    digests = {}
    expected = None
    for report in reports:
        if report.get("error") or report.get("current") or not report["results"]:
            raise ValueError(f"rank {report['rank']} failed or incomplete")
        if any(report.get(k) != reports[0].get(k) for k in config_keys):
            raise ValueError("inconsistent rank configuration")
        seen = set()
        for result in report["results"]:
            key = (result["shape"], result["m"], result["stage"], result["pitch"])
            tile = result["tile"]
            if (key, tile) in seen or not result["bitwise"]:
                raise ValueError(f"duplicate or incorrect result: {key}, {tile}")
            seen.add((key, tile))
            digest = result["reference_sha256"]
            if digests.setdefault(key, digest) != digest:
                raise ValueError(f"inconsistent reference: {key}")
            times = result["samples_ms"]
            if len(times) != report["loops"] or not times or any(not math.isfinite(t) or t <= 0 for t in times):
                raise ValueError(f"invalid timing samples: {key}")
            per_case[key].setdefault(tile, []).append(statistics.median(times))
        if "shapes" in report:
            planned = {(s, m, stage) for s in report["shapes"] for m in report["rows"]
                       for stage in ("gmm1", "gmm2")}
            if planned != {key[:3] for key, _ in seen}:
                raise ValueError("missing shape, row count or stage")
        if expected is not None and seen != expected:
            raise ValueError("incomplete sweep")
        expected = seen

    for (shape, m, stage, pitch), tiles in per_case.items():
        if set(tiles) != set(reports[0]["tiles"]):
            raise ValueError("missing tile")
        h, f = map(int, shape.split("x"))
        experts = reports[0]["experts"]
        flops = (4 if stage == "gmm1" else 2) * m * experts * h * f
        ref = tiles.get("256x256")
        for tile, values in tiles.items():
            p50 = statistics.median(values)
            wave = "edges" if reports[0]["split_edges"] else reports[0].get("wave_rows") or m
            yield dict(shape=shape, rows_per_expert=m, experts=experts, wave=wave,
                       reset_cursor=reports[0].get("reset_cursor", False), stage=stage, pitch=pitch, tile=tile,
                       cards=devices, us=round(p50 * 1000, 3), mfu_pct=round(flops / (p50 * 1e7 * peak), 3),
                       reduction_pct=round(100 * (1 - p50 / statistics.median(ref)), 3) if ref else "",
                       faster_cards=sum(t < b for t, b in zip(values, ref)) if ref else "",
                       slowest_card_us=round(max(values) * 1000, 3))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--devices", type=int, required=True)
    parser.add_argument("--peak", type=float, default=864.0, help="MXFP8 TFLOP/s per device")
    args = parser.parse_args()
    reports = [json.loads(p.read_bytes()) for p in sorted(args.directory.glob("rank_*.json"))]
    rows = list(summarize(reports, args.devices, args.peak))
    writer = csv.DictWriter(sys.stdout, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)


if __name__ == "__main__":
    main()
