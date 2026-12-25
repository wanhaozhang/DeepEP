# Copyright (c) 2026, Lu Lu
# Modified by xixing 2026
# Modified by guofanfeng 2026

"""Per-call BF16 state retained by PyTorch until backward completes."""

import torch
from torch.autograd.function import once_differentiable


class BF16Function(torch.autograd.Function):
    @staticmethod
    def forward(ctx, owner, plan, config, x, ids, p, w1, w2, out, *shared_weights):
        capture = getattr(owner, "_timer_capture", None)
        ctx.capture = capture
        replay = getattr(owner, "redispatch_x", False)
        ctx.replay = replay
        ctx.rebuild_dispatch = None if owner.save_dispatched_x or replay else owner.dispatch_rebuilder
        if not owner.save_dispatched_x and not replay and not callable(ctx.rebuild_dispatch):
            raise ValueError("Set sym_buffer.dispatch_rebuilder for this microbatch when save_dispatched_x=False")
        if capture is not None:
            capture.claim()
        shared = []
        if shared_weights:
            gate_up = x.new_empty((2, x.shape[0], shared_weights[1].shape[-1]))
            shared = [x, *shared_weights, gate_up]
        result = plan.forward(
            out,
            x,
            ids,
            p,
            w1,
            w2,
            config.max_recv,
            config.limit,
            config.save_type,
            capture is not None,
            owner.save_dispatched_x,
            **({"shared": shared} if shared else {}),
        )
        if capture is not None:
            capture.forward = result.timer
        saved = result.saved_state
        saved.gmm1_save_type = config.save_type
        ctx.owner, ctx.plan, ctx.config = owner, plan, config
        ctx.save_for_backward(p, w1, w2, result.counts, saved, x if replay else result.dispatch_output, *shared)
        ctx.mark_dirty(out)
        ctx.mark_non_differentiable(result.counts)
        return result.y, result.counts

    @staticmethod
    @once_differentiable
    def backward(ctx, dy, _counts=None):
        p, w1, w2, counts, saved, dispatched, *shared = ctx.saved_tensors
        b, config, capture = ctx.owner, ctx.config, ctx.capture
        runtime = b._runtime
        with b._lock:
            runtime.ensure_alive()
            if dispatched is None:
                dispatched = ctx.rebuild_dispatch()
            caller = runtime.use_bf16_caller_stream()
            if capture is not None:
                capture.begin_backward()
            contiguous_dy = dy.contiguous()
            if contiguous_dy is not dy:
                dy.record_stream(caller)
            destinations = config.weight_grad_out
            options = {"source_replay": True} if ctx.replay else {}
            if destinations:
                options["weight_grad_out"] = list(destinations[:2])
            shared_grads = ()
            if shared:
                shared_grads = destinations[2:] or (torch.empty_like(shared[1]), torch.empty_like(shared[2]))
                options["shared"] = [*shared, *shared_grads]
            result = ctx.plan.backward(
                contiguous_dy,
                p,
                w1,
                w2,
                counts,
                saved,
                dispatched,
                config.max_recv,
                config.limit,
                config.save_type,
                capture is not None,
                **options,
            )
            if destinations:
                torch.autograd.graph.increment_version(destinations)
                if len(destinations) == 4:
                    shared_grads = (None, None)
            if capture is not None:
                capture.backward = result.timer
        dw1, dw2 = (None, None) if destinations else (result.dw1, result.dw2)
        return None, None, None, result.dx, None, result.dtopk_weights, dw1, dw2, None, *shared_grads
