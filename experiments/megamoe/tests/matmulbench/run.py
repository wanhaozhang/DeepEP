"""Single-card W8A8 MXFP8 GEMM comparisons. Each rank runs independently."""

import argparse
import ctypes
import hashlib
import json
import multiprocessing as mp
import os
from pathlib import Path
import statistics
import traceback


TILES = ("256x256", "128x128", "128x256", "256x128")
DEEP_TILE = "128x128k512"


def align(value, unit):
    return (value + unit - 1) // unit * unit


def packed_pitch(k):
    # X, padded feature scales and eight TopK weights in the training row.
    return align(align(k, 256) + align(k // 32, 32) + 32, 128)


def shape_arg(value):
    try:
        h, f = map(int, value.lower().split("x"))
    except ValueError as exc:
        raise argparse.ArgumentTypeError("expected HxF, for example 3584x1792") from exc
    if min(h, f) <= 0 or h % 128 or f % 128:
        raise argparse.ArgumentTypeError("H and F must be positive multiples of 128")
    return h, f


def parse_args():
    parser = argparse.ArgumentParser(
        description=__doc__,
        epilog="For six GMMs, Wave, shared experts and activations see: python run.py --mode all --help",
    )
    parser.add_argument("--lib", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--shape", action="append", type=shape_arg, required=True)
    parser.add_argument("--rows", type=int, nargs="+", default=[4096, 2048])
    parser.add_argument("--tiles", nargs="+", choices=(*TILES, DEEP_TILE), default=TILES)
    parser.add_argument("--experts", type=int, default=1)
    waves = parser.add_mutually_exclusive_group()
    waves.add_argument("--split-edges", action="store_true", help="halve only the first and last expert")
    waves.add_argument("--wave-rows", type=int, default=0, help="equal slices per expert; 0 uses the full expert")
    parser.add_argument("--reset-cursor", action="store_true", help="diagnostic: restart at AIC 0 every slice")
    parser.add_argument("--packed-x", action="store_true")
    parser.add_argument("--reverse", action="store_true")
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--loops", type=int, default=32)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--devices", type=int, help="number of local workers when running without torchrun")
    parser.add_argument("--seed", type=int, default=20261216)
    args = parser.parse_args()
    if min(args.experts, args.loops, args.batch, *args.rows) < 1 or args.warmup < 0:
        parser.error("experts, rows, loops and batch must be positive and warmup nonnegative")
    if args.split_edges and (args.experts < 2 or any(m % 512 for m in args.rows)):
        parser.error("--split-edges requires at least two experts and per-expert rows divisible by 512")
    if args.wave_rows and (args.wave_rows < 0 or args.wave_rows % 256 or any(m % args.wave_rows for m in args.rows)):
        parser.error("--wave-rows must be a multiple of 256 dividing each expert's row count")
    total = args.experts * max(args.rows)
    for h, f in args.shape:
        # Bound the largest A, B and BF16 C byte offsets of both stages.
        pitch = packed_pitch(h) if args.packed_x else h
        if args.packed_x and pitch > 65535:
            parser.error("packed X pitch must fit uint16")
        if max(args.batch, total * pitch, args.experts * 2 * f * h, total * max(4 * f, 2 * h)) >= 2**32:
            parser.error("batch or matrix byte count exceeds uint32")
    if args.devices is not None and args.devices < 1:
        parser.error("--devices must be positive")
    for label, items in (("tile", args.tiles), ("shape", args.shape), ("rows", args.rows)):
        if len(set(items)) != len(items):
            parser.error(f"duplicate {label}")
    return args


def benchmark(args, launch, h, f, m, paired, report):
    import torch
    import torch_npu

    n, k = (f, h) if paired else (h, f)
    columns = 2 * n if paired else n
    total = m * args.experts
    pitch = packed_pitch(k) if args.packed_x and paired else 0
    shape, stage = f"{h}x{f}", "gmm1" if paired else "gmm2"
    report["current"] = dict(shape=shape, stage=stage, m=m, pitch=pitch)
    # Keep the operands independent of shape order, tile order and rank.
    torch.npu.manual_seed(args.seed)
    opts = dict(device="npu", dtype=torch.bfloat16)
    a, sa = torch_npu.npu_dynamic_mx_quant(
        torch.randn((total, k), **opts), axis=-1, scale_alg=1, round_mode="rint", dst_type=torch.float8_e4m3fn
    )
    b, sb, _ = torch_npu.npu_dynamic_block_mx_quant(
        torch.randn((args.experts * columns, k), **opts), round_mode="rint", dst_type=torch.float8_e4m3fn
    )
    for values, scales, rows in ((a, sa, total), (b, sb, args.experts * columns)):
        if (values.shape != (rows, k) or scales.shape != (rows, k // 64, 2)
                or not values.is_contiguous() or not scales.is_contiguous()):
            raise ValueError(f"unexpected MX layout {values.shape}, {scales.shape}")
    ref = torch.empty((total, columns), device="cpu", dtype=torch.int16)
    for expert in range(args.experts):
        x = slice(expert * m, (expert + 1) * m)
        w = slice(expert * columns, (expert + 1) * columns)
        expected = torch_npu.npu_quant_matmul(
            a[x], b[w].T, sb[w].transpose(0, 1), pertoken_scale=sa[x], output_dtype=torch.bfloat16,
            scale_dtype=torch_npu.float8_e8m0fnu, pertoken_scale_dtype=torch_npu.float8_e8m0fnu,
            group_sizes=[1, 1, 32],
        )
        ref[x].copy_(expected.cpu().contiguous().view(torch.int16))
    digest = hashlib.sha256(ref.numpy()).hexdigest()
    out = torch.empty((total, columns), **opts)
    stream = torch.npu.current_stream()
    if pitch:
        offset = align(k, 256)
        packed = torch.zeros((total, pitch), dtype=torch.uint8, device=a.device)
        packed[:, :k].copy_(a.view(torch.uint8))
        packed[:, offset:offset + k // 32].copy_(sa.view(torch.uint8).flatten(1))
        x_ptr = packed.data_ptr()
        sx_ptr = x_ptr + offset
    else:
        x_ptr, sx_ptr = a.data_ptr(), sa.data_ptr()
    params = (stream.npu_stream, x_ptr, b.data_ptr(), sx_ptr, sb.data_ptr(), out.data_ptr(), m, n, k, int(paired))
    tiles = list(reversed(args.tiles)) if args.reverse else list(args.tiles)
    sizes = {tile: tuple(map(int, tile.partition("k")[0].split("x"))) for tile in tiles}
    calls = {tile: (*params, *sizes[tile]) for tile in tiles}

    def run(tile, batch):
        status = launch(*calls[tile], batch, args.experts, int(args.split_edges), pitch, int(tile == DEEP_TILE),
                        args.wave_rows, int(args.reset_cursor))
        if status:
            raise RuntimeError(f"{tile} launch failed with status {status}")

    samples = {tile: [] for tile in tiles}
    for tile in tiles:
        report["current"]["tile"] = tile
        out.fill_(float("nan"))
        stream.synchronize()
        run(tile, 1)
        actual = out.cpu().contiguous().view(torch.int16)
        if not torch.equal(actual, ref):
            mismatches = torch.count_nonzero(actual != ref).item()
            raise ValueError(f"{tile} BF16 bit mismatch in {mismatches}/{ref.numel()} elements")
    start, end = (torch.npu.Event(enable_timing=True) for _ in range(2))
    for iteration in range(-args.warmup, args.loops):
        for tile in (reversed(tiles) if iteration % 2 else tiles):
            report["current"].update(tile=tile, iteration=iteration)
            start.record(stream)
            run(tile, args.batch)
            end.record(stream)
            end.synchronize()
            if iteration >= 0:
                elapsed = start.elapsed_time(end) / args.batch
                if elapsed <= 0:
                    raise RuntimeError(f"invalid NPU event duration {elapsed} ms")
                samples[tile].append(elapsed)
    for tile, times in samples.items():
        tm, tn = sizes[tile]
        p50 = statistics.median(times)
        report["results"].append(dict(
            shape=shape, stage=stage, m=m, n=n, k=k, paired=paired,
            experts=args.experts, split_edges=args.split_edges, pitch=pitch, deep_k=tile == DEEP_TILE,
            tile=tile, tile_m=tm, tile_n=tn, bitwise=True, reference_sha256=digest,
            samples_ms=times, p50_ms=p50, tflops=2 * total * columns * k / (p50 * 1e9),
        ))
    del report["current"]


def worker(args, device):
    # Native ctypes launches bypass the torch_npu host task queue. Enqueue
    # both event records directly on that same stream to preserve ordering.
    os.environ["TASK_QUEUE_ENABLE"] = "0"
    rank = int(os.environ.get("RANK", device)) if "LOCAL_RANK" in os.environ else device
    path = args.output / f"rank_{rank}.json"
    report = dict(rank=rank, device=device, warmup=args.warmup, loops=args.loops, batch=args.batch,
                  experts=args.experts, split_edges=args.split_edges, packed_x=args.packed_x, tiles=args.tiles,
                  shapes=[f"{h}x{f}" for h, f in args.shape], rows=args.rows,
                  wave_rows=args.wave_rows, reset_cursor=args.reset_cursor,
                  reverse=args.reverse, seed=args.seed, lib=str(args.lib.resolve()), results=[])

    def save():
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        tmp.replace(path)

    try:
        import torch
        import torch_npu  # noqa: F401

        report["lib_sha256"] = hashlib.sha256(args.lib.read_bytes()).hexdigest()
        lib = ctypes.CDLL(report["lib"])
        lib.matmulbench_abi.argtypes = []
        lib.matmulbench_abi.restype = ctypes.c_int
        report["abi"] = lib.matmulbench_abi()
        if report["abi"] != 3:
            raise RuntimeError(f"matmulbench ABI 3 required, got {report['abi']}")
        torch.npu.set_device(device)
        launch = lib.launch_matmulbench
        launch.argtypes = [ctypes.c_void_p] * 6 + [ctypes.c_uint32] * 13
        launch.restype = ctypes.c_int
        for h, f in args.shape:
            for m in args.rows:
                for paired in (True, False):
                    benchmark(args, launch, h, f, m, paired, report)
                    save()
    except Exception:
        report["error"] = traceback.format_exc()
        save()
        raise


def main():
    args = parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    if "LOCAL_RANK" in os.environ:
        if (args.output / f"rank_{int(os.environ['RANK'])}.json").exists():
            raise FileExistsError("use a new output directory for each sweep")
        worker(args, int(os.environ["LOCAL_RANK"]))
    elif any(args.output.glob("rank_*.json")):
        raise FileExistsError("use a new output directory for each sweep")
    elif not args.devices or args.devices == 1:
        worker(args, 0)
    else:
        ctx = mp.get_context("spawn")
        workers = [ctx.Process(target=worker, args=(args, i)) for i in range(args.devices)]
        for process in workers:
            process.start()
        for process in workers:
            process.join()
        if any(process.exitcode for process in workers):
            raise SystemExit("matmulbench worker failed, see per-rank JSON")


if __name__ == "__main__":
    import sys

    if any(arg == "--mode" or arg.startswith("--mode=") for arg in sys.argv[1:]):
        from replay.cli import main as replay_main

        replay_main()
    else:
        main()
