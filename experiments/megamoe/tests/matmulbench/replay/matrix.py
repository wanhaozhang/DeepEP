"""Single-stage and interleaved GMM controls using common operand/reference code."""

import ctypes as ct
import hashlib
import json
import math
import os
import statistics as st
import traceback

from .plan import STAGES


class Gemm:
    def __init__(self, stage, args):
        import torch
        import torch_npu

        self.stage = stage
        self.dW = stage.startswith("dw")
        dtype, raw = (torch.float32, torch.int32) if self.dW else (torch.bfloat16, torch.int16)
        torch.npu.manual_seed(args.seed)
        m, n, k, pitch = args.plan.matrices()[stage]
        e = args.plan.experts
        self.m, self.n, self.k, self.pitch = m, n, k, pitch

        def quant(rows, block):
            x = torch.randn((rows, k), dtype=torch.bfloat16, device="npu")
            opt = dict(round_mode="rint", dst_type=torch.float8_e4m3fn)
            if block:
                q, s, _ = torch_npu.npu_dynamic_block_mx_quant(x, **opt)
            else:
                q, s = torch_npu.npu_dynamic_mx_quant(x, axis=-1, scale_alg=1, **opt)
            assert q.is_contiguous() and s.is_contiguous() and s.shape == (rows, k // 64, 2)
            return q, s

        a, sa = quant(e * m, False)
        b, sb = quant(e * n, not self.dW)
        ref = torch.empty((e * m, n), device="npu", dtype=raw)
        for i in range(e):
            rows = slice(i * m, (i + 1) * m)
            c = slice(i * n, (i + 1) * n)
            out = torch_npu.npu_quant_matmul(
                a[rows],
                b[c].T,
                sb[c].transpose(0, 1),
                pertoken_scale=sa[rows],
                output_dtype=dtype,
                scale_dtype=torch_npu.float8_e8m0fnu,
                pertoken_scale_dtype=torch_npu.float8_e8m0fnu,
                group_sizes=[1, 1, 32],
            )
            assert out.dtype == dtype
            ref[rows].copy_(out.contiguous().view(raw))
        self.hash = hashlib.sha256(ref.cpu().numpy()).hexdigest()

        self.ref = ref
        self.out = torch.empty((e * m, n), device="npu", dtype=dtype)
        self.keep = [b, sb]
        if pitch:
            stride = m * (2 * k if stage == "dhp" and args.layer == "wave" else pitch)
            buf = torch.zeros((e, stride), device="npu", dtype=torch.uint8)
            v = buf[:, : m * pitch].view(e, m, pitch)
            v[:, :, :k].copy_(a.view(torch.uint8).view(e, m, k))
            v[:, :, k : k + k // 32].copy_(sa.view(torch.uint8).view(e, m, k // 32))
            self.keep.append(buf)
            x, xs = buf.data_ptr(), buf.data_ptr() + k
        else:
            self.keep.extend((a, sa))
            x, xs = a.data_ptr(), sa.data_ptr()
        self.ptr = (x, b.data_ptr(), xs, sb.data_ptr(), self.out.data_ptr())
        if stage == "gmm1" and args.layer == "gemm":
            # Gate128,Up128: reorder both the weight and its scale bytes.
            def pack(t):
                return t.view(torch.uint8).reshape(e, 2, n // 256, 128, -1).transpose(1, 2).contiguous()

            pb, ps = pack(b), pack(sb)
            self.keep.extend((pb, ps))
            self.pair_ptr = (x, pb.data_ptr(), xs, ps.data_ptr(), self.out.data_ptr())
            self.pair_ref = ref.view(e * m, 2, n // 256, 128).transpose(1, 2).contiguous().view(e * m, n)

    def check(self, tag):
        import torch

        neq = self.out.view(torch.int32) != (self.pair_ref if tag == "pair" else self.ref).view(torch.int32)
        if neq.any().item():
            raise ValueError((self.stage, tag, "different words", neq.sum().item()))


def arms(op, plan, layer):
    if layer == "gemm":
        tags = [
            ("256x256", 0, 0),
            ("128x256", 2, 0),
            ("256x128", 3, 0),
            ("128x128", 4, 0),
            ("128x128k512", 5, 0),
        ]
        if op == "dw2":
            tags.append(("tail_half", 1, 0))
        if op == "gmm1":
            tags.append(("pair", 0, 0))
        return tags
    if op == "joint":
        return [("full", 0, 0), ("wave", 1, 0), ("full_lag", 2, 0), ("wave_lag", 3, 0)]
    if op == "dhp":
        seq = [("full", 0, 0), ("slice_only", 1, 0)]
        for j in range(len(plan.pivots)):
            step = 5 if math.gcd(5, len(plan.pivots)) == 1 else 1
            p = plan.pivots[(j * step) % len(plan.pivots)]
            seq.extend([("wave" + str(p), 2, p), ("order" + str(p), 3, p)])
        return seq
    return [("full", 0, 0), ("wave", 1, 0)]


def measure(lib, args, rank, op, data, save):
    import torch

    stream = torch.npu.current_stream()
    scope = [data[op]] if op != "joint" else [data["gmm1"], data["gmm2"]]
    g = scope[0]

    def run(arm, batch):
        tag, mode, pivot = arm
        if args.layer == "gemm" or op in ("dx", "dw1", "dw2"):
            # Wave uses identical expert-level controls for dX/dW.
            if args.layer == "wave":
                mode = int(op == "dw2")
            paired = op == "gmm1" and tag != "pair"
            mapping = {"gmm1": 0, "gmm2": 0, "dhp": 1, "dx": 2, "dw1": 3, "dw2": 4}[op]
            ptr = g.pair_ptr if tag == "pair" else g.ptr
            status = lib.launch_six(
                stream.npu_stream,
                *ptr,
                g.m,
                g.n // 2 if paired else g.n,
                g.k,
                int(paired),
                args.plan.experts,
                g.pitch,
                batch,
                mode,
                mapping,
            )
        else:
            status = lib.launch_wave(
                stream.npu_stream,
                *g.ptr,
                *scope[-1].ptr,
                {"gmm1": 1, "gmm2": 2, "joint": 3, "dhp": 4}[op],
                mode,
                pivot,
                batch,
            )
        if status:
            raise RuntimeError((op, tag, status))

    def check(record):
        for x in scope:
            x.out.fill_(float("nan"))
        stream.synchronize()
        run(record, 1)
        for x in scope:
            x.check(record[0])

    opts = arms(op, args.plan, args.layer)
    if args.reverse ^ bool(rank % 2):
        opts.reverse()
    save(op, "first check")
    for arm in opts:
        check(arm)
    save(op, "timing")
    samples = {arm[0]: [] for arm in opts}
    start, stop = (torch.npu.Event(enable_timing=True) for _ in range(2))
    for step in range(-args.warmup, args.loops):
        j = ((step // 2) * 7) % len(opts) if len(opts) > 4 and args.layer == "wave" else 0
        roll = opts[j:] + opts[:j]
        for arm in roll if step % 2 == 0 else roll[::-1]:
            start.record(stream)
            run(arm, args.batch)
            stop.record(stream)
            stop.synchronize()
            if step >= 0:
                ms = start.elapsed_time(stop) / args.batch
                assert 0 < ms < 100
                samples[arm[0]].append(ms)
    save(op, "second check")
    for arm in opts:
        check(arm)
    if rank == 0:
        print(
            op,
            {tag: round(1000 * st.median(t), 3) for tag, t in samples.items() if tag[:5] != "order"},
            flush=True,
        )
    return dict(samples_ms=samples, passed=True, reference={g.stage: g.hash for g in scope})


def worker(args, rank):
    file = args.output / f"rank_{rank}.json"
    library = args.build / "matrix.so"
    report = {
        "rank": rank,
        "layer": args.layer,
        "lib": hashlib.sha256(library.read_bytes()).hexdigest(),
        "plan": args.plan.describe(),
        "config": {k: getattr(args, k) for k in ("loops", "warmup", "devices", "batch", "seed", "reverse")},
        "results": {},
    }

    def save(op, where):
        report["phase"] = [op, where]
        tmp = file.with_suffix(".tmp")
        tmp.write_text(json.dumps(report, allow_nan=False) + "\n")
        tmp.replace(file)

    try:
        os.environ["TASK_QUEUE_ENABLE"] = "0"
        import torch
        import torch_npu  # noqa: F401 - registers torch.npu before set_device

        torch.set_num_threads(1)
        torch.npu.set_device(rank)
        lib = ct.CDLL(str(library.resolve()))
        lib.launch_six.argtypes = [ct.c_void_p] * 6 + [ct.c_uint32] * 9
        lib.launch_six.restype = ct.c_int
        if args.layer == "wave":
            lib.launch_wave.argtypes = [ct.c_void_p] * 11 + [ct.c_uint32] * 4
            lib.launch_wave.restype = ct.c_int
        order = list(STAGES)
        if args.layer == "wave":
            order.insert(2, "joint")
        if args.reverse:
            order = order[::-1]
        for op in order:
            save(op, "inputs")
            data = {j: Gemm(j, args) for j in (["gmm1", "gmm2"] if op == "joint" else [op])}
            report["results"][op] = measure(lib, args, rank, op, data, save)
            del data
            save(op, "ok")
        report["complete"] = True
        save("all", "complete")
    except Exception:
        report["error"] = traceback.format_exc()
        save("error", "failed")
        raise
