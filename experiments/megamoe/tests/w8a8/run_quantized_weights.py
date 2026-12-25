"""torchrun integration check for externally quantized MXFP8 planes on Ascend.

Use --routes with a frozen [EP,4096,8] int32/int64 .npy file. With a single
symmetric slot, check stored activations and recompute on both execution paths.
"""
import argparse
import hashlib
import json
import os
import statistics
import time
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
import torch_npu
from torch.utils._python_dispatch import TorchDispatchMode

from deep_ep_experimental.megamoe import (
    SymmBuffer, fp8_fp4_mega_moe, prepare_quantized_w8a8_weights, prepare_shared_w8a8_weights,
)

H, F, M, E, K = 3584, 1792, 4096, 256, 8
OUTPUTS = ("y", "counts", "dx", "dp", "dw1", "dw2", "shared_dw1", "shared_dw2")
CASES = ("flexbal", "flexbal_recompute", "native", "native_recompute")


def quantize(w):
    q, row, col = torch_npu.npu_dynamic_block_mx_quant(
        w.detach(), dst_type=torch.float8_e4m3fn, round_mode="rint")
    return (q, row.view(torch.float8_e8m0fnu)), (q, col.view(torch.float8_e8m0fnu))


def transpose(pair):
    return tuple(x.view(torch.uint8).transpose(1, 2).contiguous().view(x.dtype) for x in pair)


def old_weights(kind, phase, pairs, first):
    # Only the reference recreates the old framework's private construction.
    from deep_ep_experimental.megamoe._w8a8 import PreparedW8A8Weight
    fwd = phase == "forward"
    stream = torch.npu.current_stream()
    if kind == "shared" and not fwd:
        pairs = tuple(map(transpose, pairs))
    ready = stream.record_event()
    result = tuple(PreparedW8A8Weight(
        x if fwd else (first if i == 0 else None), None if fwd else x, stream, ready,
        forward_row_major=kind == "routed" and (fwd or (i == 0 and first is not None)),
    ) for i, x in enumerate(pairs))
    return result if kind == "routed" else prepare_shared_w8a8_weights(*result)


def snapshot(raw, phase, old):
    result = []
    for kind, tensors in (("routed", raw[:2]), ("shared", raw[2:])):
        direction = int(kind == "routed")
        pairs = [t[direction if phase == "forward" else 1 - direction] for t in tensors]
        first = tensors[0][direction] if phase == "backward_recompute" else None
        if old:
            result.append(old_weights(kind, phase, pairs, first))
        else:
            result.append(prepare_quantized_w8a8_weights(
                *pairs, expert_kind=kind, phase=phase, forward_w1=first))
    return tuple(result)


def gap():
    torch.npu.synchronize()
    time.sleep(0.002)
    dist.barrier(group=control_group)
    torch.npu.synchronize()


def timed(fn):
    gap()
    a, b = (torch.npu.Event(enable_timing=True) for _ in range(2))
    a.record()
    value = fn()
    b.record()
    b.synchronize()
    return value, a.elapsed_time(b)


class Copies(TorchDispatchMode):
    """Logical ATen copies; this is not a hardware traffic counter."""
    def __init__(self):
        super().__init__()
        self.copies = []

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        out = func(*args, **(kwargs or {}))
        if func in (torch.ops.aten.clone.default, torch.ops.aten.cat.default, torch.ops.aten.copy_.default):
            self.copies.append([str(func), list(out.shape), out.numel() * out.element_size()])
        return out


def profile_shared(raw):
    w1, w2 = [t[1] for t in raw[2:]]
    for h, f in ((H, F), (256, 192)):
        if h == H:
            a, b = w1, w2
        else:
            a, b = (quantize(torch.randn(*shape, device="npu", dtype=torch.bfloat16))[1]
                    for shape in ((1, 2*f, h), (1, h, f)))
        packed = prepare_quantized_w8a8_weights(a, b, expert_kind="shared", phase="backward")
        for src, dst in zip(a, packed.dgrad[:2], strict=True):
            expected = src[0].view(torch.uint8).transpose(0, 1).contiguous().flatten(1)
            for part, truth in zip(dst.view(torch.uint8).chunk(2), expected.chunk(2, 1), strict=True):
                assert torch.equal(part.contiguous(), truth.contiguous())
    for phase in ("forward", "backward", "backward_recompute"):
        routed, shared = snapshot(raw, phase, False)
        for value, source in zip(routed, raw[:2], strict=True):
            for pair, plane in ((value.forward_pair, source[1]), (value.dgrad_pair, source[0])):
                if pair is not None:
                    assert all(x.data_ptr() == y.data_ptr() for x, y in zip(pair, plane, strict=True))
        if shared.forward:
            planes = (*raw[2][0], *raw[3][0])
            assert all(x.data_ptr() == y.data_ptr() for x, y in zip(shared.forward, planes[:len(shared.forward)]))

    def reference():
        return tuple(torch.cat(x[0].view(torch.uint8).flatten(1).chunk(2, 1), 0)
                     for x in transpose(w1))

    def current():
        return old_weights("shared", "backward", (w1, w2), None).dgrad

    def direct():
        return prepare_quantized_w8a8_weights(w1, w2, expert_kind="shared", phase="backward").dgrad

    stats = {}
    for label, fn in (("historical_w1_only", reference), ("legacy_group", current), ("public_group", direct)):
        with Copies() as trace:
            value = fn()
        if label == "historical_w1_only":
            expected = value
        if label == "public_group":
            for a, b in zip(expected, value[:2], strict=True):
                assert torch.equal(a, b.view(torch.uint8))
        samples = [timed(fn)[1] for _ in range(12)]
        stats[label] = dict(copies=trace.copies, median_ms=statistics.median(samples[2:]))
    return stats


def run_case(case, weights, raw, inputs, loops):
    x, ids, p, dy = inputs
    flex = case.startswith("flexbal")
    save = "none" if case.endswith("recompute") else "bf16"
    phase = "backward_recompute" if save == "none" else "backward"
    op = SymmBuffer(
        dist.group.WORLD, E, M, K, H, F, mma_type="fp8xfp8", ranks_per_node=8, need_grad=True,
        num_shared_experts=1, shared_precision="mxfp8", shared_weight_quant="2d" if flex else "1d",
        shared_gmm1_save_type=save, max_recv_tokens=78080, gmm1_save_type=save,
        save_dispatched_x=False, dispatch_bf16=False, flexbal=flex, flexbal_proportional=flex,
        fuse_shared_and_redispatch=flex, forward_dispatch="udma", forward_combine="udma",
        backward_redispatch="udma", backward_dispatch="udma", backward_combine="udma")
    try:
        op.x, op.topk_idx, op.topk_weights = x, ids, p
        op.prepare(M)
        producer = torch.npu.Stream()
        producer.wait_stream(torch.npu.current_stream())
        report = dict(case=case, udma=op._udma_stages, matches={}, samples={})
        calls = []

        def forward(label, dest):
            stream = producer if label == "cross" else torch.npu.current_stream()

            def prepare(stage):
                with torch.npu.stream(stream):
                    return snapshot(raw, stage, label == "old")

            def provider():
                calls.append(label)
                return prepare(phase)

            routed, shared = prepare("forward")
            y = torch.empty_like(x)
            counts = torch.zeros(E // dist.get_world_size(), dtype=torch.int32, device=x.device)
            fp8_fp4_mega_moe(
                y, *weights[:2], op, *weights[2:], cumulative_local_expert_recv_stats=counts,
                activation_clamp=10., prepared_weights=routed, prepared_shared_weights=shared,
                backward_weights_provider=provider, weight_grad_dtype=torch.float32, weight_grad_out=dest)
            return y, counts

        def backward(output, dest):
            dx, dp = torch.autograd.grad(output[0], (x, p), dy)
            return (*output, dx, dp, *dest)

        def allocate():
            return tuple(torch.empty_like(w, dtype=torch.float32) for w in weights)

        ref_dw, new_dw = allocate(), allocate()
        gap()
        ref = forward("old", ref_dw)
        gap()
        ref = backward(ref, ref_dw)
        # Two live graphs share a single symmetric slot. Consume in reverse order.
        pending = []
        for label in ("same", "cross"):
            gap()
            dest = new_dw if label == "same" else allocate()
            pending.append((label, forward(label, dest), dest))
        while pending:
            label, output, dest = pending.pop()
            gap()
            value = backward(output, dest)
            checks = {}
            for key, a, b in zip(OUTPUTS, ref, value, strict=True):
                checks[key] = bool(torch.isfinite(b).all().item() and
                                   torch.equal(a.view(torch.uint8), b.view(torch.uint8)))
            report["matches"][label] = checks
        assert calls == ["old", "cross", "same"], calls
        if flex:
            report["physical"] = bool(op.last_plan.uses_physical)
        del ref, ref_dw, value
        if case == "flexbal":
            report["samples"] = {"old": [], "same": []}
            for i in range(5 + loops):
                for label in (("old", "same") if i % 2 == 0 else ("same", "old")):
                    fw, f = timed(lambda: forward(label, new_dw))
                    _, b = timed(lambda: backward(fw, new_dw))
                    if i >= 5:
                        report["samples"][label].append([f, b, f+b])
        gap()
        return report
    finally:
        op.destroy()


def main():
    global control_group
    job_path = Path("/runbench-job.json")
    job = json.loads(job_path.read_text()) if job_path.exists() else {}
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--routes", type=Path)
    parser.add_argument("--output", type=Path, default=Path("report.json"))
    parser.add_argument("--cases", choices=CASES, nargs="+", default=CASES)
    parser.add_argument("--loops", type=int, default=30)
    args = parser.parse_args([] if job else None)
    if job:
        args.routes = Path(f"/runbench/routes/source-hotspot-4k-ep{job['ep']}.npy")
        args.output = Path("/out/report.json")
        args.cases = job.get("cases") or CASES
        assert hashlib.sha256(Path(__file__).read_bytes()).hexdigest() == job["test_sha256"]
    digest = hashlib.sha256(args.routes.read_bytes()).hexdigest()
    assert not job or digest == job["route_sha256"]
    torch.npu.set_device(int(os.environ["LOCAL_RANK"]))
    dist.init_process_group("hccl")
    try:
        rank, ep = dist.get_rank(), dist.get_world_size()
        control_group = dist.new_group(backend="gloo")
        routes = np.load(args.routes)
        assert routes.shape == (ep, M, K) and ep in (8, 16)
        assert routes.min() >= 0 and routes.max() < E
        assert np.bincount((routes.flatten() // (E // ep)).astype(int)).max() <= 78080
        ids = torch.from_numpy(routes[rank].astype(np.int32)).npu()
        torch.manual_seed(1234 + rank)
        x = torch.randn(M, H, device="npu", dtype=torch.bfloat16, requires_grad=True)
        p = torch.rand(M, K, device="npu").softmax(-1).requires_grad_()
        dy = torch.randn_like(x)
        shapes = [(E//ep, H, 2*F), (E//ep, F, H), (1, 2*F, H), (1, H, F)]
        weights = tuple((torch.randn(*shape, device="npu", dtype=torch.bfloat16) * 0.015625).requires_grad_()
                        for shape in shapes)
        raw = tuple(map(quantize, weights))
        local = dict(rank=rank, profile=profile_shared(raw), cases={})
        for case in args.cases:
            if rank == 0:
                print("START", case, flush=True)
            local["cases"][case] = run_case(case, weights, raw, (x, ids, p, dy), args.loops)
            torch.npu.empty_cache()
        ranks = [None] * ep
        dist.all_gather_object(ranks, local, group=control_group)
        passed = all(all(checks.values()) and case.get("physical", True)
                     for item in ranks for case in item["cases"].values() for checks in case["matches"].values())
        if rank == 0:
            summary = {}
            if "flexbal" in args.cases:
                for label in ("old", "same"):
                    data = np.array([r["cases"]["flexbal"]["samples"][label] for r in ranks])
                    summary[label] = np.median(data.max(axis=0), axis=0).tolist()
            report = dict(runner="flexbal", commit=job.get("commit"), route_sha256=digest, passed=passed,
                          config=dict(ep=ep, cases=args.cases, loops=args.loops, gap_ms=2),
                          summary=summary, ranks=ranks)
            args.output.write_text(json.dumps(report, indent=2))
            print("RESULT", passed, summary, flush=True)
        assert passed, "See per-rank checks"
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
