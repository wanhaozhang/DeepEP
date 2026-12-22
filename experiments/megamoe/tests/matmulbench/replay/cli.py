"""Build and run W8A8 compute controls on independent Ascend 950DT cards."""

import argparse
import hashlib
import json
import multiprocessing as mp
import subprocess
from pathlib import Path

from . import isolate, layout, matrix, pipeline, report
from .plan import PRESETS, Plan

HERE = Path(__file__).resolve().parent
LAYERS = ("gemm", "wave", "pipeline")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build_inputs():
    # Include the real training headers, not just the shape-dependent extracts.
    repo = HERE.parents[4]
    paths = [f for f in HERE.iterdir() if f.suffix in (".py", ".cpp", ".hpp", ".sh")]
    for directory in (repo / "experiments/megamoe/csrc", repo / "csrc/kernels/common"):
        paths.extend(f for f in directory.rglob("*") if f.suffix in (".hpp", ".h", ".inc", ".inl"))
    return {f.relative_to(repo).as_posix(): digest(f) for f in sorted(paths)}


def generate(root, plan, mode):
    root.mkdir(parents=True, exist_ok=False)
    (root / "shape.hpp").write_text(plan.header(), encoding="utf8")
    if mode != "pipeline":
        training = isolate.text("catlass_gmm/mega_moe_w8a8_catlass_backward.hpp")
        writer = isolate.segment(
            training, "template <class Delegate>\nstruct TrainingGmWrite", "struct Copy : BaseCopy"
        )
        isolate.write(root, "write_policy.hpp", writer)
    if mode in ("all", "pipeline"):
        layout.forward(root, plan)
        layout.backward(root, plan)
        isolate.forward(root)
        isolate.backward(root)


def build(root, plan, mode, generate_only=False):
    inputs = build_inputs()
    names = [] if mode == "pipeline" else ["matrix.so"]
    if mode in ("all", "pipeline"):
        names += ["fwd.so", "bwd.so", "fwd.json", "bwd.json"]
    if root.exists():
        if generate_only or not (root / "manifest.json").is_file():
            raise ValueError(f"need a fresh or completed build directory: {root}")
        saved = json.loads((root / "manifest.json").read_bytes())
        if (
            saved["plan"] != plan.describe()
            or saved["mode"] not in (mode, "all")
            or saved["sources"] != inputs
            or any(saved["artifacts"].get(n) != digest(root / n) for n in names)
        ):
            raise ValueError("stale build, different mode/shape or corrupt files; use a new --build")
        return
    generate(root, plan, mode)
    if generate_only:
        return
    subprocess.run(["bash", str(HERE / "compile.sh"), mode], cwd=root, check=True)
    if inputs != build_inputs():
        raise RuntimeError("benchmark or training sources changed during build")
    manifest = dict(
        plan=plan.describe(), mode=mode, sources=inputs, artifacts={n: digest(root / n) for n in names}
    )
    (root / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf8")


def launch(args, layer):
    args.output.mkdir()
    target = pipeline.worker if layer == "pipeline" else matrix.worker
    if args.devices == 1:
        target(args, 0)
    else:
        ctx = mp.get_context("spawn")
        workers = [ctx.Process(target=target, args=(args, i)) for i in range(args.devices)]
        for proc in workers:
            proc.start()
        for proc in workers:
            proc.join()
        if any(proc.exitcode for proc in workers):
            raise RuntimeError(f"{layer} failed: {[p.exitcode for p in workers]}, see {args.output}")
    result = report.summarize(layer, [args.output], args.peak)
    (args.output / "summary.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf8")
    report.display(result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=(*LAYERS, "all"), required=True)
    parser.add_argument("--preset", choices=PRESETS, default="p2small")
    fields = ("tokens", "hidden", "ffn", "topk", "global_experts", "ep")
    for field in fields:
        parser.add_argument("--" + field.replace("_", "-"), type=int)
    parser.add_argument("--ranks-per-node", type=int, default=8)
    parser.add_argument("--clamp", type=float, default=10)
    parser.add_argument("--devices", type=int, choices=range(1, 9), default=1)
    parser.add_argument("--seed", type=int, default=20261216)
    parser.add_argument("--peak", type=float, default=864)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--loops", type=int)
    parser.add_argument("--batch", type=int, default=4, help="GEMM/Wave only; pipeline always times one call")
    parser.add_argument("--reverse", action="store_true")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--build", type=Path)
    opt = parser.add_mutually_exclusive_group()
    opt.add_argument("--plan-only", action="store_true")
    opt.add_argument("--generate-only", action="store_true")
    opt.add_argument("--build-only", action="store_true")
    args = parser.parse_args()
    if not __debug__:
        parser.error("checks require Python without -O")
    try:
        args.plan = Plan(
            *(
                getattr(args, key) if getattr(args, key) is not None else value
                for key, value in zip(fields, PRESETS[args.preset])
            ),
            args.clamp,
            args.ranks_per_node,
        )
    except ValueError as exc:
        parser.error(str(exc))
    if not (
        0 < args.peak < float("inf")
        and 0 < args.batch <= 1024
        and args.warmup >= 0
        and (args.loops is None or args.loops > 0)
    ):
        parser.error("invalid peak or iteration count")
    print(json.dumps(args.plan.describe(), indent=2), flush=True)
    if args.plan_only:
        return
    if args.build_only or args.generate_only:
        if not args.build:
            parser.error("supply --build DIRECTORY")
    else:
        if not args.output:
            parser.error("supply a fresh --output DIRECTORY")
        args.output.mkdir(parents=True, exist_ok=False)
    args.build = (args.build or args.output / "build").resolve()
    build(args.build, args.plan, args.mode, args.generate_only)
    if args.build_only or args.generate_only:
        return
    measured = {}
    for layer in LAYERS if args.mode == "all" else (args.mode,):
        job = argparse.Namespace(**vars(args))
        job.layer = layer
        job.output = args.output / layer
        job.loops = args.loops or (24 if layer == "gemm" else 32)
        measured[layer] = launch(job, layer)
        if (
            layer == "wave"
            and "gemm" in measured
            and measured["gemm"]["references"] != measured["wave"]["references"]
        ):
            raise ValueError("GEMM and Wave input reference hashes differ")
