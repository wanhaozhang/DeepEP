# Copyright (c) 2026, Lu Lu
# Modified by xixing 2026

"""Autograd and per-call state for the W8A8 training path."""

from .._prepared_w8a8 import PreparedSharedW8A8Weights, PreparedW8A8Weight

import torch
from torch.autograd.function import once_differentiable

from .api import _extension, _routed_weight_layout
from ._gate_up import callback_gate_up, finish_shared_forward, shared_buffer, start_shared_forward
from .validation import (
    collective_check,
    resolve_weight_grad_dtype,
    training_clamp,
    validate_output_storage,
    validate_weight_grad_out as _validate_weight_grad_out,
)


def _quantize(value):
    import torch_npu

    width = value.shape[-1]
    data, scale = torch_npu.npu_dynamic_mx_quant(
        value.contiguous().view(-1, width), axis=-1, round_mode="rint", dst_type=torch.float8_e4m3fn, scale_alg=1
    )
    return data.reshape(value.shape), scale.view(torch.float8_e8m0fnu).reshape(*value.shape[:-1], width // 64, 2)


def _check_routed_forward_pair(operand, experts, n, k, name):
    pair = operand.forward_pair
    if pair is None or len(pair) != 2:
        raise ValueError(f"{name} requires a (data, scale) forward pair")
    data, scale = pair
    groups = (k + 63) // 64
    expected_data = (experts, k, n) if operand.forward_row_major else (experts, n, k)
    expected_scale = (experts, groups, n, 2) if operand.forward_row_major else (experts, n, groups, 2)
    if tuple(data.shape) != expected_data or tuple(scale.shape) != expected_scale:
        layout = "row-major" if operand.forward_row_major else "canonical"
        raise ValueError(
            f"{name} declared forward_row_major={operand.forward_row_major} ({layout}): "
            f"expected data {expected_data} and scale {expected_scale}, "
            f"got data {tuple(data.shape)} and scale {tuple(scale.shape)}"
        )


def _ordered_pairs(weights):
    """Accept either physical order of the two K-last MXFP8 matrices.

    Each scale belongs to its values, including for independent 1D quantization.
    Infer the order jointly: W1 alone is ambiguous when H == 2F. With a
    phase-specific provider either slot can be omitted.
    """
    w1, w2 = weights
    if w1.forward_row_major or w2.forward_row_major:
        # Recompute supplies a forward pair only for W1. Dgrad pairs stay K-last.
        if any(w.forward_row_major != (w.forward_pair is not None) for w in weights):
            raise ValueError("All supplied routed forward pairs must use the same layout")
        return weights
    if w2.forward_pair is not None and w1.forward_pair is not None:
        reverse, _ = _routed_weight_layout(w1.forward_pair[0], w2.forward_pair[0])
    elif w2.dgrad_pair is not None and w1.dgrad_pair is not None:
        dgrad_first, _ = _routed_weight_layout(w1.dgrad_pair[0], w2.dgrad_pair[0])
        reverse = not dgrad_first
    else:
        raise ValueError("Expected both W1 and W2 in at least one prepared direction")
    if not reverse:
        return weights
    return tuple(PreparedW8A8Weight(w.dgrad_pair, w.forward_pair, w.stream, w.ready) for w in weights)


def _block_quant(weight):
    import torch_npu

    q, scale, scale_t = torch_npu.npu_dynamic_block_mx_quant(
        weight.contiguous(), dst_type=torch.float8_e4m3fn, round_mode="rint"
    )
    return q, scale.view(torch.float8_e8m0fnu), scale_t.view(torch.float8_e8m0fnu)


def _weight_directions(source, weight_quant, original, transposed):
    if weight_quant == "1d":
        if original is not None:
            yield original, _quantize(source)
        if transposed is not None:
            yield transposed, _quantize(source.T)
        return
    q, scale, scale_t = _block_quant(source)
    # The same block scale applies to W and W.T. The NPU returns the latter's
    # expanded scales with the two matrix axes in source order.
    if original is not None:
        yield original, (q, scale)
    if transposed is not None:
        yield transposed, (q.T, scale_t.transpose(-3, -2))


@torch.no_grad()
def _prepare_local_weight(weight, stream, weight_quant, legacy, *, need_forward, need_dgrad):
    experts, rows, cols = weight.shape

    def allocate_pair(n, k):
        # Activation offload recognizes frozen weight operands through Parameter.
        values = weight.new_empty((experts, n, k), dtype=torch.float8_e4m3fn)
        scales = weight.new_empty((experts, n, k // 64, 2), dtype=torch.float8_e8m0fnu)
        return torch.nn.Parameter(values, requires_grad=False), torch.nn.Parameter(scales, requires_grad=False)

    # Megatron stores the dgrad orientation in the original matrix.
    need_original, need_transposed = (need_dgrad, need_forward) if legacy else (need_forward, need_dgrad)
    original = allocate_pair(rows, cols) if need_original else None
    transposed = allocate_pair(cols, rows) if need_transposed else None
    weight.record_stream(stream)
    for index in range(experts):
        source = weight[index].to(torch.bfloat16)
        for dest, (values, scales) in _weight_directions(source, weight_quant, original, transposed):
            dest[0][index].view(torch.uint8).copy_(values.view(torch.uint8))
            dest[1][index].view(torch.uint8).copy_(scales.view(torch.uint8))
            del values, scales
        del source
    forward, dgrad = (transposed, original) if legacy else (original, transposed)
    return PreparedW8A8Weight(forward, dgrad, stream, stream.record_event())


def prepare_weights(w1, w2, weight_quant, *, phase="both"):
    if weight_quant not in ("2d", "1d"):
        raise ValueError("weight_quant must be '2d' or '1d'")
    if phase not in ("both", "forward", "backward", "backward_recompute"):
        raise ValueError("phase must be 'both', 'forward', 'backward' or 'backward_recompute'")
    if w1.device != w2.device or any(
        w.ndim != 3
        or not w.shape[0]
        or w.dtype not in (torch.bfloat16, torch.float32)
        or any(size == 0 or size % 64 for size in w.shape[-2:])
        for w in (w1, w2)
    ):
        raise ValueError("Expected local BF16 or FP32 expert weights with 64-aligned matrix dimensions")
    legacy, _ = _routed_weight_layout(w1, w2)
    stream = torch.npu.current_stream(w1.device)
    return tuple(
        _prepare_local_weight(
            w, stream, weight_quant, legacy,
            need_forward=phase in ("both", "forward") or (phase == "backward_recompute" and index == 0),
            need_dgrad=phase != "forward",
        )
        for index, w in enumerate((w1, w2))
    )


@torch.no_grad()
def prepare_shared_weights(w1, w2):
    if not all(isinstance(weight, PreparedW8A8Weight) for weight in (w1, w2)):
        raise TypeError("Expected two prepared W8A8 weights for the shared expert")
    if w1.forward_row_major or w2.forward_row_major:
        raise ValueError("Row-major forward pairs are only supported for routed experts")
    from .._shared_training import fold_pairs
    w1, w2 = fold_pairs(_ordered_pairs((w1, w2)))
    if (w1.dgrad_pair is None) != (w2.dgrad_pair is None):
        raise ValueError("Provide both shared dgrad pairs or neither")
    if w2.forward_pair is not None and w1.forward_pair is None:
        raise ValueError("Shared W2 forward requires W1 forward")
    w2_value = w2.forward_pair[0] if w2.forward_pair is not None else w2.dgrad_pair[0]
    if w2_value.ndim != 3:
        raise ValueError("Expected a 3D shared W2 operand")
    _, h, f = w2_value.shape
    if w2.forward_pair is None:
        h, f = f, h
    if h == 0 or f == 0 or h % 64 or f % 64:
        raise ValueError("Shared H and F_shared must be positive multiples of 64")
    device = w2_value.device

    def validate_pair(pair, rows, width):
        value, scale = pair
        if (
            value.shape != (1, rows, width) or scale.shape != (1, rows, width // 64, 2)
            or value.dtype != torch.float8_e4m3fn or scale.dtype != torch.float8_e8m0fnu
            or value.device != device or scale.device != device
            or not value.is_contiguous() or not scale.is_contiguous()
        ):
            raise ValueError("Invalid prepared shared MXFP8 values or scales")

    if w1.forward_pair is not None:
        validate_pair(w1.forward_pair, 2 * f, h)
    if w2.forward_pair is not None:
        validate_pair(w2.forward_pair, h, f)
    if w1.dgrad_pair is not None:
        validate_pair(w1.dgrad_pair, h, 2 * f)
        validate_pair(w2.dgrad_pair, f, h)
    stream = torch.npu.current_stream(device)
    for weight in (w1, w2):
        if stream != weight.stream:
            stream.wait_event(weight.ready)

    def native_pair(pair):
        value, scale = pair
        return value[0], scale[0].view(torch.uint8).flatten(1)

    forward = tuple(t for w in (w1, w2) if w.forward_pair is not None for t in native_pair(w.forward_pair))
    if w1.dgrad_pair is None:
        return PreparedSharedW8A8Weights(forward, (), stream, stream.record_event())
    gate_up, gate_up_scale = native_pair(w1.dgrad_pair)
    # The shared kernel consumes Gate.T and Up.T as two consecutive matrices.
    gate_up.record_stream(stream)
    gate_up_scale.record_stream(stream)
    dgrad_w1 = torch.cat(gate_up.view(torch.uint8).chunk(2, dim=1), dim=0).view(gate_up.dtype)
    dgrad_w1_scale = torch.cat(gate_up_scale.chunk(2, dim=1), dim=0)
    dgrad = (dgrad_w1, dgrad_w1_scale, *native_pair(w2.dgrad_pair))
    return PreparedSharedW8A8Weights(forward, dgrad, stream, stream.record_event())


def _shared_operand(value):
    q, s = _quantize(value.reshape(-1, value.shape[-1]))
    return q, s.view(torch.uint8).flatten(1)


def _canonical_shared_weights(w1, w2):
    # Resolve both together: W1 alone is square when H == 2F. Preserve the
    # masters in autograd and only expose canonical views to quantization.
    legacy, _ = _routed_weight_layout(w1, w2)
    return (w1.transpose(-1, -2), w2.transpose(-1, -2)) if legacy else (w1, w2)


def _shared_weight_operand(weight):
    matrix = weight.reshape(-1, weight.shape[-1])
    values, scales, _ = _block_quant(matrix)
    return values, scales.view(torch.uint8).flatten(1)


def _shared_w1_transposed(w1):
    gate, up = w1[0].chunk(2)
    return _shared_weight_operand(torch.cat((gate.T, up.T)))


def _token_operand(x):
    rows = x.T.contiguous()
    tail = -x.shape[0] % 64
    return _shared_operand(torch.nn.functional.pad(rows, (0, tail)) if tail else rows)


def _shared_matmul(left, right):
    import torch_npu

    a, sa = left
    w, sw = right
    return torch_npu.npu_quant_matmul(
        a,
        w.T,
        sw.view(w.shape[0], -1, 2).transpose(0, 1),
        pertoken_scale=sa.view(a.shape[0], -1, 2),
        output_dtype=torch.bfloat16,
        scale_dtype=torch_npu.float8_e8m0fnu,
        pertoken_scale_dtype=torch_npu.float8_e8m0fnu,
        group_sizes=[1, 1, 32],
    )


def shared_expert_backward(x, w1, w2, gate_up, dy, activation):
    """Framework-side MXFP8 adjoint. The caller supplies its SwiGLU and clip gradient."""
    gate_weight, up_weight = w1[0].chunk(2)
    if gate_up is None:
        qx = _shared_operand(x)
        gate, up = (_shared_matmul(qx, _shared_weight_operand(w)) for w in (gate_weight, up_weight))
    else:
        gate, up = gate_up.unbind()
    dh = _shared_matmul(_shared_operand(dy), _shared_weight_operand(w2[0].T))
    with torch.enable_grad():
        gate = gate.detach().requires_grad_()
        up = up.detach().requires_grad_()
        hp = activation(gate.float(), up.float()).bfloat16()
        dg, du = torch.autograd.grad(hp, (gate, up), dh)
        # A compressed callback state with a non-BF16 clamp uses FP32 boundary values.
        dg, du = dg.bfloat16(), du.bfloat16()
    dw2 = _shared_matmul(_token_operand(dy), _token_operand(hp.detach()))
    xt = _token_operand(x)
    dw1 = torch.cat([_shared_matmul(_token_operand(dz), xt) for dz in (dg, du)])
    dxg = _shared_matmul(_shared_operand(dg), _shared_weight_operand(gate_weight.T))
    dxu = _shared_matmul(_shared_operand(du), _shared_weight_operand(up_weight.T))
    return dxg + dxu, dw1.unsqueeze(0), dw2.unsqueeze(0)


def enqueue_shared_backward(stream, activation, x, w1, w2, gate_up, dy):
    caller = torch.npu.current_stream(x.device)
    stream.wait_stream(caller)
    with torch.npu.stream(stream):
        for value in (x, w1, w2, gate_up, dy):
            if value is not None:
                value.record_stream(stream)
        grads = shared_expert_backward(x, w1, w2, gate_up, dy, activation)
        done = stream.record_event()

    def finish():
        caller.wait_event(done)
        for grad in grads:
            grad.record_stream(caller)
        return grads

    return finish


def enqueue_shared_forward(stream, activation, x, w1, w2, save):
    """Run external shared projections, optionally handing Gate/Up to native backward."""
    caller = torch.npu.current_stream(x.device)
    stream.wait_stream(caller)
    with torch.npu.stream(stream):
        for value in (x, w1, w2):
            value.record_stream(stream)
        qx = _shared_operand(x)
        gate, up = (_shared_matmul(qx, _shared_weight_operand(w)) for w in w1[0].chunk(2))
        hp = activation(gate.float(), up.float()).bfloat16()
        y = _shared_matmul(_shared_operand(hp), _shared_weight_operand(w2[0]))
        z = torch.stack((gate, up)) if save else None
        done = stream.record_event()

    def finish():
        caller.wait_event(done)
        y.record_stream(caller)
        if z is not None:
            z.record_stream(caller)
        return y, z

    return finish


def _launch_forward(owner, x, ids, p, w1, w2, out, limit, save_gate_up, save_dispatch, capture, shared, prepared, legacy):
    allocations = _extension()._StreamAllocations()
    if prepared is None:
        if legacy:
            w1, w2 = w1.transpose(-1, -2), w2.transpose(-1, -2)
        q1, q2 = _block_quant(w1)[:2], _block_quant(w2)[:2]
        allocations.remember((*q1, *q2))
    else:
        caller = torch.npu.current_stream(x.device)
        for operand in prepared:
            if caller == operand.stream:
                allocations.remember(operand.forward_pair + (operand.dgrad_pair or ()))
            else:
                caller.wait_event(operand.ready)
        q1, q2 = (operand.forward_pair for operand in prepared)
    state = owner._plan.training_forward(
        x,
        ids,
        p,
        q1[0],
        q2[0],
        q1[1],
        q2[1],
        out,
        limit,
        save_gate_up,
        save_dispatch,
        capture,
        p.dtype == torch.float32,
        allocations,
        shared,
        owner.dispatch_bf16,
        owner._udma_stages,
    )
    return state, q1, allocations


def _saved_gate_up_planes(raw, rows, ffn, limit):
    # Planes are capacity-strided; autograd keeps their active row prefix.
    if raw.dtype == torch.bfloat16:
        return raw[0, :rows], raw[1, :rows]
    capacity = raw.shape[0]
    widths = (ffn, ffn, ffn // 32, ffn // 32) + ((ffn // 8,) * 3 if limit else ())
    pieces = raw.view(-1).split([capacity * width for width in widths])
    gate, up, gs, us, *masks = [plane.view(capacity, width)[:rows] for plane, width in zip(pieces, widths)]
    return (
        gate.view(torch.float8_e4m3fn),
        gs.view(torch.float8_e8m0fnu),
        up.view(torch.float8_e4m3fn),
        us.view(torch.float8_e8m0fnu),
        *masks,
    )


def _validate_rebuilt_dispatch(result, owner, rows, padded_rows, p_dtype, recompute):
    # Framework callbacks may provide raw rows, H-axis packets, or prepared GEMM operands.
    if not isinstance(result, (tuple, list)) or len(result) not in (2, 3, 5):
        raise ValueError("Expected canonical (BF16 X, p) or two MXFP8 directions and p")

    def check(value, name, shape, dtype):
        if (
            not isinstance(value, torch.Tensor)
            or tuple(value.shape) != shape
            or value.dtype != dtype
            or value.device != owner._device
            or not value.is_contiguous()
        ):
            raise ValueError(f"Rebuilt W8A8 {name} must be contiguous {dtype} {shape} on the buffer's NPU")

    hidden = owner.hidden
    p = result[-1]
    check(p, "topk_weight", (rows,), p_dtype)
    if len(result) == 2:
        check(result[0], "BF16 X", (rows, hidden), torch.bfloat16)
        return result[0], None, (), p
    x, scale = result[:2]
    if len(result) == 3 or recompute or x is not None or scale is not None:
        check(x, "H-axis X", (rows, hidden), torch.float8_e4m3fn)
        check(scale, "H-axis scale", (rows, hidden // 32), torch.float8_e8m0fnu)
    if len(result) == 3:
        return x, scale, (), p
    token, ts = result[2:4]
    check(token, "token-axis X", (padded_rows * hidden,), torch.float8_e4m3fn)
    check(ts, "token-axis scale", (padded_rows * hidden // 32,), torch.float8_e8m0fnu)
    return x if x is not None else token, scale, (token, ts), p


def _shared_backward_pairs(prepared, recompute):
    return (*prepared.forward[:2], *prepared.dgrad) if recompute else prepared.dgrad


def _provided_weights(ctx, device, needs_routed, recompute_shared):
    # Resolve per graph, outside the buffer lock. Never cache a framework
    # all-gather's result on the shared buffer or on the autograd context.
    result = ctx.backward_weights_provider()
    if not isinstance(result, (tuple, list)) or len(result) != 2:
        raise ValueError("backward_weights_provider must return (routed, shared)")
    routed, shared = result
    if (routed is not None) != needs_routed or (shared is not None) != ctx.has_prepared_shared:
        raise ValueError("backward_weights_provider must match the prepared weight groups used in forward")
    caller = torch.npu.current_stream(device)
    weights = forward_w1 = shared_weights = ()
    if routed is not None:
        if not isinstance(routed, (tuple, list)) or len(routed) != 2 or not all(
            isinstance(w, PreparedW8A8Weight) for w in routed
        ):
            raise ValueError("backward_weights_provider requires both routed dgrad pairs")
        routed = _ordered_pairs(routed)
        if any(w.dgrad_pair is None or len(w.dgrad_pair) != 2 for w in routed):
            raise ValueError("backward_weights_provider requires both routed dgrad pairs")
        if ctx.recompute:
            forward_w1 = routed[0].forward_pair
            if forward_w1 is None or len(forward_w1) != 2:
                raise ValueError("backward_weights_provider requires forward W1 for GMM1 recompute")
            owner = getattr(ctx, "owner", None)
            if owner is not None:
                experts = owner.num_experts // owner._runtime.world_size
                n, k = 2 * owner.intermediate_hidden, owner.hidden
            else:
                experts, k, n = tuple(routed[0].dgrad_pair[0].shape)
            _check_routed_forward_pair(routed[0], experts, n, k, "W1 recompute")
        for w in routed:
            if caller != w.stream:
                caller.wait_event(w.ready)
        weights = (*routed[0].dgrad_pair, *routed[1].dgrad_pair)
    if shared is not None:
        if not isinstance(shared, PreparedSharedW8A8Weights) or len(shared.dgrad) != 4:
            raise ValueError("backward_weights_provider requires both packed shared dgrad pairs")
        if recompute_shared and len(shared.forward) < 2:
            raise ValueError("backward_weights_provider requires forward shared W1 for Gate/Up recompute")
        if caller != shared.stream:
            caller.wait_event(shared.ready)
        shared_weights = _shared_backward_pairs(shared, recompute_shared)
    return weights, forward_w1, shared_weights


class W8A8Function(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx, owner, limit, x, ids, p, w1, w2, out, sw1, sw2, prepared,
        weight_grad_dtype, weight_grad_out, prepared_shared, backward_weights_provider=None, legacy_weights=None, *extra,
    ):
        ctx.weight_grad_dtype = weight_grad_dtype
        ctx.weight_grad_out = weight_grad_out
        ctx.extended = bool(extra)
        ctx.separate = bool(extra and extra[0] is not None)
        ctx.restore = extra[2] if extra else None
        sx = extra[0] if ctx.separate else x
        ctx.legacy_weights = _routed_weight_layout(w1, w2)[0] if legacy_weights is None else legacy_weights
        ctx.rebuild_dispatch = None if owner.save_dispatched_x else owner.dispatch_rebuilder
        replay_x = not owner.save_dispatched_x and ctx.rebuild_dispatch is None
        capture = getattr(owner, "_timer_capture", None)
        ctx.capture = capture
        if capture is not None:
            capture.claim()
        recompute = owner.gmm1_save_type == "none"
        external_forward = getattr(owner, "shared_forward", None)
        finish_forward = None
        if sw1 is not None and external_forward is not None:
            finish_forward = start_shared_forward(external_forward, x, sw1, sw2, owner.save_shared_gate_up, limit)
        shared = () if sw1 is None or finish_forward is not None else _shared_forward_inputs(
            sx, sw1, sw2, owner, prepared_shared, owner.shared_gmm1_save_type, limit
        )
        if ctx.separate:
            shared = _separate_forward(shared, extra[1])
        ctx.shared_backward = getattr(owner, "shared_backward", None)
        ctx.shared_mx = sw1 is not None and owner.shared_precision == "mxfp8"
        shared_z = shared[3] if shared and owner.save_shared_gate_up else None
        state, w1_forward, allocations = _launch_forward(
            owner,
            x,
            ids,
            p,
            w1,
            w2,
            out,
            limit,
            owner.gmm1_save_type,
            owner.save_dispatched_x,
            capture is not None,
            shared,
            prepared,
            ctx.legacy_weights,
        )
        if finish_forward is not None:
            shared_z = finish_shared_forward(
                finish_forward, out, sw2.numel() // x.shape[-1], owner.shared_gmm1_save_type, limit
            )
        if capture is not None:
            capture.forward = state.timer
        ctx.expert_counts = state.counts.to("cpu", non_blocking=True)
        ctx.counts_ready = torch.npu.current_stream().record_event()
        offsets = torch.cat((state.counts.new_zeros(1), state.counts.cumsum(0, dtype=torch.int32)))
        ctx.dispatch_bf16 = owner.dispatch_bf16
        ctx.source_replay = replay_x
        routes = state.routes
        buffers = [routes, offsets]
        dispatch = state.dispatch if owner.save_dispatched_x else (x if replay_x else None)
        scales = state.scales if owner.save_dispatched_x else None
        if owner.save_dispatched_x:
            buffers.append(dispatch)
            if scales is not None:
                buffers.append(scales)
        if shared_z is not None:
            buffers.append(shared_z)
        if not recompute:
            buffers.append(state.gate_up)
        allocations.remember(buffers)
        ctx.allocations = allocations
        ctx.owner, ctx.limit, ctx.recompute, ctx.p_dtype = owner, limit, recompute, p.dtype
        ctx.backward_weights_provider = backward_weights_provider
        ctx.has_prepared_shared = prepared_shared is not None
        dgrad = shared_weights = ()
        if backward_weights_provider is None:
            if prepared is not None:
                dgrad = (*prepared[0].dgrad_pair, *prepared[1].dgrad_pair)
            if prepared_shared is not None:
                shared_weights = _shared_backward_pairs(prepared_shared, shared_z is None)
        elif prepared is not None:
            # The provider supplies W1 as well when GMM1 is recomputed.
            w1_forward = ()
        ctx.save_for_backward(
            w1 if prepared is None else None,
            w2 if prepared is None else None,
            dispatch,
            scales,
            routes,
            offsets,
            sx if ctx.separate or (sw1 is not None and not replay_x) else None,
            sw1,
            sw2,
            shared_z,
            *dgrad,
            *(w1_forward if recompute else (state.gate_up,)),
            *shared_weights,
        )
        ctx.mark_non_differentiable(state.counts)
        if ctx.separate:
            ctx.set_materialize_grads(True)
            ctx.mark_dirty(out, extra[1])
            return out, state.counts, extra[1]
        ctx.mark_dirty(out)
        return out, state.counts

    @staticmethod
    @once_differentiable
    def backward(ctx, dy, _counts=None, shared_dy=None):
        w1, w2, dispatch, scales, routes, offsets, shared_x, sw1, sw2, shared_z, *saved = ctx.saved_tensors
        prepared_shared = ()
        if ctx.backward_weights_provider is not None:
            weights, forward_w1, prepared_shared = _provided_weights(ctx, dy.device, w1 is None, shared_z is None)
            if ctx.recompute and w1 is None:
                saved = forward_w1
        else:
            if ctx.has_prepared_shared:
                count = 6 if shared_z is None else 4
                prepared_shared, saved = saved[-count:], saved[:-count]
            if w1 is None:
                weights, saved = saved[:4], saved[4:]
        owner = ctx.owner
        source = dispatch if shared_x is None else shared_x
        finish_shared = None
        if sw1 is not None and ctx.shared_backward is not None:
            external_z = callback_gate_up(shared_z, source.shape[0], ctx.limit)
            finish_shared = ctx.shared_backward(source, sw1, sw2, external_z, dy, ctx.limit)
        capture = ctx.capture
        runtime = owner._runtime
        destinations = ctx.weight_grad_out
        shared_destinations = destinations[2:]
        with owner._lock:
            runtime.ensure_alive()
            ctx.counts_ready.synchronize()
            counts = ctx.expert_counts.tolist()
            rows = sum(counts)
            maps = routes[:rows]
            if not ctx.recompute:
                saved = _saved_gate_up_planes(saved[0], rows, owner.intermediate_hidden, ctx.limit)
            token_pair = ()
            if ctx.rebuild_dispatch is not None:
                padded_rows = sum((n + 63) // 64 * 64 for n in counts)
                rebuilt = ctx.rebuild_dispatch()
                if ctx.dispatch_bf16 and isinstance(rebuilt, (tuple, list)) and len(rebuilt) == 3:
                    raise ValueError("dispatch_bf16 requires raw BF16 X or a directly quantized token-axis X")
                dispatch, scales, token_pair, p = _validate_rebuilt_dispatch(
                    rebuilt, owner, rows, padded_rows, ctx.p_dtype, ctx.recompute
                )
            else:
                p = maps[:, 3].contiguous().view(torch.float32).to(ctx.p_dtype)
                if not ctx.source_replay:
                    dispatch = dispatch[:rows]
                    if scales is not None:
                        scales = scales[:rows]
            caller = runtime.use_caller_stream()
            try:
                contiguous_dy = dy.contiguous()
                if contiguous_dy is not dy:
                    dy.record_stream(caller)
                    ctx.allocations.remember((contiguous_dy,))
            except (TypeError, ValueError, RuntimeError) as failure:
                # Match the other ranks' existing first-plan rendezvous even if the local copy fails.
                if owner._w8a8_backward_plan is None:
                    collective_check(owner.group, "W8A8 backward plan", str(failure) or type(failure).__name__)
                raise
            plan = owner._prepare_w8a8_backward(contiguous_dy)
            if w1 is not None:
                w1.record_stream(caller)
                w2.record_stream(caller)
                dgrad_w1, dgrad_w2 = (w1, w2) if ctx.legacy_weights else (w1.transpose(-1, -2), w2.transpose(-1, -2))
                weights = (*_block_quant(dgrad_w1)[:2], *_block_quant(dgrad_w2)[:2])
                ctx.allocations.remember(weights)
            shared = ()
            recompute_shared = sw1 is not None and shared_z is None
            dsw1 = dsw2 = None
            if sw1 is not None and ctx.shared_backward is None:
                if recompute_shared:
                    shared_z = source.new_empty((2, source.shape[0], sw2.numel() // source.shape[-1]))
                if shared_destinations:
                    dsw1, dsw2 = shared_destinations
                else:
                    dsw1 = sw1.new_empty(sw1.shape, dtype=ctx.weight_grad_dtype)
                    dsw2 = sw2.new_empty(sw2.shape, dtype=ctx.weight_grad_dtype)
                shared = (source, sw1, sw2, shared_z, dsw1, dsw2)
                if ctx.shared_mx:
                    # Pass only weights. The kernel prepares X/dY in both directions,
                    # including the feature-axis X needed by Gate/Up recompute.
                    forward_w1 = ()
                    if not prepared_shared:
                        sw1, sw2 = _canonical_shared_weights(sw1, sw2)
                    if recompute_shared:
                        forward_w1 = prepared_shared[:2] if prepared_shared else _shared_weight_operand(sw1)
                    dgrad_weights = prepared_shared[-4:] if prepared_shared else (
                        *_shared_w1_transposed(sw1), *_shared_weight_operand(sw2[0].T)
                    )
                    shared += (*forward_w1, *dgrad_weights)
            if capture is not None:
                capture.begin_backward()
            if finish_shared is not None:
                shared_dx, dsw1, dsw2 = finish_shared()
            if ctx.separate:
                shared_dx = torch.empty_like(source)
                up = shared_dx if ctx.shared_mx else torch.empty_like(source)
                shared += (shared_dy.contiguous(), shared_dx, up)
            dx, dp, dw1, dw2, timer = plan.backward(
                contiguous_dy,
                p,
                dispatch,
                scales,
                maps,
                offsets,
                () if ctx.recompute else saved,
                (*weights, *saved) if ctx.recompute else weights,
                ctx.limit,
                capture is not None,
                ctx.allocations,
                shared,
                recompute_shared,
                ctx.source_replay,
                token_pair,
                ctx.dispatch_bf16,
                owner._udma_stages,
                ctx.legacy_weights,
                fp32_weight_grad=ctx.weight_grad_dtype == torch.float32,
                weight_grad_out=destinations[:2],
                # Reuse the host counts above. The GEMM reduction extent is unchanged.
                token_pitch_rows=0 if token_pair else sum((n + 255) // 256 * 256 for n in counts),
            )
            if destinations:
                # The kernel writes the storage outside PyTorch dispatch.
                torch.autograd.graph.increment_version(destinations)
            if capture is not None:
                capture.backward = timer
        if ctx.separate and not ctx.shared_mx:
            shared_dx.add_(up)
        if ctx.restore is not None:
            from .._shared_training import restore_grads
            restore_grads(ctx.restore, shared_destinations)
        if finish_shared is not None:
            dx = (dx.float() + shared_dx.float()).to(dx.dtype)
        if destinations:
            dw1 = dw2 = None
        if shared_destinations:
            dsw1 = dsw2 = None
        suffix = (shared_dx if ctx.separate else None, None, None) if ctx.extended else ()
        return None, None, dx, None, dp, dw1, dw2, None, dsw1, dsw2, None, None, None, None, None, None, *suffix


def validate_inputs(buffer, bs, x, ids, p):
    def match(value, shape, dtype, name, *, contiguous=True):
        if (
            not isinstance(value, torch.Tensor)
            or tuple(value.shape) != shape
            or value.dtype not in dtype
            or value.device != buffer._device
            or (contiguous and not value.is_contiguous())
        ):
            layout = "contiguous " if contiguous else ""
            raise ValueError(f"{name} must be a {layout}{dtype} tensor with shape {shape} on the buffer's NPU")

    if not 0 < bs <= buffer.num_max_tokens_per_rank:
        raise ValueError("BS is outside the W8A8 buffer capacity")
    match(x, (bs, buffer.hidden), (torch.bfloat16,), "x")
    match(ids, (bs, buffer.num_topk), (torch.int32,), "topk_idx")
    match(p, (bs, buffer.num_topk), (torch.bfloat16, torch.float32), "topk_weights")
    return match


def _separate_forward(state, output):
    if len(state) == 8:
        state = (*state[:4], *_shared_operand(state[0]), *state[4:])
    return (*state, output)


def _shared_forward_inputs(x, w1, w2, owner, prepared_shared, save_type="none", limit=0.0):
    if w1 is None:
        return ()
    state = (x, w1, w2, shared_buffer(x, w2.numel() // x.shape[-1], save_type, limit))
    if prepared_shared is not None:
        caller = torch.npu.current_stream(x.device)
        if caller != prepared_shared.stream:
            caller.wait_event(prepared_shared.ready)
        state += prepared_shared.forward
    elif owner.shared_precision == "mxfp8":
        w1, w2 = _canonical_shared_weights(w1, w2)
        state += (*_shared_weight_operand(w1), *_shared_weight_operand(w2))
    return state


def validate_shared(buffer, sw1, sw2, match, prepared_shared, shared_hidden=None):
    if buffer.num_shared_experts == 0:
        if sw1 is not None or sw2 is not None or prepared_shared is not None:
            raise ValueError("Configure num_shared_experts=1 to supply shared weights")
        return ()
    h = shared_hidden or buffer.hidden
    legacy, (_, _, f) = _routed_weight_layout(sw1, sw2)
    if f <= 0 or f % 64:
        raise ValueError("Shared F_shared must be a positive multiple of 64")
    if legacy and (buffer.shared_precision != "mxfp8" or buffer.shared_forward is not None
                   or buffer.shared_backward is not None):
        raise ValueError("Megatron shared weights require fused MXFP8 shared forward and backward")
    if prepared_shared is not None:
        if not isinstance(prepared_shared, PreparedSharedW8A8Weights):
            raise TypeError("prepared_shared_weights must be built by prepare_shared_w8a8_weights")
        if buffer.shared_precision != "mxfp8" or buffer.shared_forward is not None or buffer.shared_backward is not None:
            raise ValueError("prepared_shared_weights requires fused MXFP8 shared forward and backward")
        if len(prepared_shared.forward) != 4:
            raise ValueError("prepared_shared_weights requires both forward pairs")
        q1, _, q2, _ = prepared_shared.forward
        if q1.shape != (2 * f, h) or q2.shape != (h, f) or q1.device != buffer._device:
            raise ValueError("Prepared shared weights must match the local layer shape and device")
    types = (torch.bfloat16,) if prepared_shared is None else (torch.bfloat16, torch.float32)
    match(sw1, (1, h, 2 * f) if legacy else (1, 2 * f, h), types, "shared_l1_weights", contiguous=prepared_shared is None)
    match(sw2, (1, f, h) if legacy else (1, h, f), types, "shared_l2_weights", contiguous=prepared_shared is None)
    return sw1, sw2


def run(y, x, ids, p, w1, w2, buffer, stats, activation_clamp, sw1=None, sw2=None, prepared=None, *,
        weight_grad_dtype=None, weight_grad_out=None, prepared_shared=None, backward_weights_provider=None,
        shared_x=None, shared_out=None):
    limit = training_clamp(activation_clamp)
    bs, h, f = y.shape[0], buffer.hidden, buffer.intermediate_hidden
    runtime = buffer._runtime
    e = buffer.num_experts // runtime.world_size
    match = validate_inputs(buffer, bs, x, ids, p)
    match(y, (bs, h), (torch.bfloat16,), "y")
    weight_types = (torch.bfloat16,) if prepared is None else (torch.float32, torch.bfloat16)
    legacy, _ = _routed_weight_layout(w1, w2, (e, h, f))
    forward_shapes = ((e, 2 * f, h), (e, h, f))
    for weight, (experts, n, k), name in zip((w1, w2), forward_shapes, ("l1_weights", "l2_weights")):
        match(weight, (experts, k, n) if legacy else (experts, n, k), weight_types, name, contiguous=prepared is None)
    if prepared is not None:
        if len(prepared) != 2 or not all(isinstance(w, PreparedW8A8Weight) for w in prepared):
            raise ValueError("prepared_weights must contain the two outputs of prepare_w8a8_weights")
        prepared = _ordered_pairs(prepared)
        for operand, (experts, n, k) in zip(prepared, forward_shapes):
            shape = (experts, k, n) if operand.forward_row_major else (experts, n, k)
            if (
                operand.forward_pair is None
                or tuple(operand.forward_pair[0].shape) != shape
                or operand.forward_pair[0].device != buffer._device
            ):
                raise ValueError("Prepared routed weights must match the local layer shape and device")
            if operand.forward_row_major and operand.forward_pair[1].shape != (experts, k // 64, n, 2):
                raise ValueError("Row-major routed weights require [E,K/64,N,2] forward scales")
    extra = ()
    separate = shared_x is not None or shared_out is not None
    if separate or buffer.num_shared_experts > 1:
        from .._shared_training import prepare
        if buffer.shared_forward is not None or buffer.shared_backward is not None:
            raise ValueError("Multiple or separate shared experts require the built-in training path")
        sw1, sw2, weight_grad_out, extra = prepare(
            buffer.num_shared_experts, x, y, sw1, sw2, shared_x, shared_out, weight_grad_out,
            prepared=prepared_shared is not None, other=(w1, w2, ids, p, stats))
    shared = validate_shared(buffer, sw1, sw2, match, prepared_shared, extra[0].shape[1] if separate else None)
    inputs = (x, ids, p, w1, w2, *shared)
    if prepared_shared is not None:
        inputs += (*prepared_shared.forward, *prepared_shared.dgrad)
    if y.requires_grad:
        raise ValueError("y must be separate storage without an existing autograd history")
    if stats is not None:
        match(stats, (e,), (torch.int32,), "cumulative_local_expert_recv_stats")
    input_ranges = validate_output_storage(inputs, y, stats, collect_ranges=weight_grad_out is not None)
    gradients = torch.is_grad_enabled() and (any(t.requires_grad for t in (x, p, w1, w2, *shared)) or (separate and extra[0].requires_grad))
    if backward_weights_provider is not None:
        if not callable(backward_weights_provider) or (prepared is None and prepared_shared is None):
            raise ValueError("backward_weights_provider must be callable and requires prepared weights")
    elif gradients and (
        (prepared is not None and any(w.dgrad_pair is None for w in prepared))
        or (prepared_shared is not None and not prepared_shared.dgrad)
    ):
        raise ValueError("Forward-only prepared weights require backward_weights_provider for training")
    weight_grad_dtype = resolve_weight_grad_dtype(weight_grad_dtype, weight_grad_out)
    destinations = ()
    if weight_grad_out is not None:
        if not gradients:
            raise ValueError("weight_grad_out requires an autograd-enabled W8A8 training call")
        # Routed MXFP8 planes are additional dW exclusions. A provider may
        # supply dgrad later, so only check planes present in this call.
        routed = (t for w in (prepared or ()) for t in w.forward_pair + (w.dgrad_pair or ()))
        destinations = _validate_weight_grad_out(
            weight_grad_out, weight_grad_dtype, (w1, w2, *shared), routed,
            bool(shared) and getattr(buffer, "shared_backward", None) is None,
            input_ranges=input_ranges,
        )
    with buffer._lock:
        runtime.ensure_alive()
        caller = runtime.use_caller_stream()
        buffer._prepare(bs)
        # Record the original weights used by the Python quantization fallback.
        if prepared is None:
            w1.record_stream(caller)
            w2.record_stream(caller)
        if gradients:
            outputs = W8A8Function.apply(
                buffer, limit, x, ids, p, w1, w2, y, sw1, sw2, prepared, weight_grad_dtype, destinations,
                prepared_shared, backward_weights_provider, legacy, *extra,
            )
            y, counts = outputs[:2]
        else:
            provider = getattr(buffer, "shared_forward", None)
            finish = None
            if sw1 is not None and provider is not None:
                finish = start_shared_forward(provider, x, sw1, sw2, False, limit)
            shared_inputs = () if finish is not None else _shared_forward_inputs(extra[0] if separate else x, sw1, sw2, buffer, prepared_shared)
            if separate:
                shared_inputs = _separate_forward(shared_inputs, extra[1])
            state, _, _ = _launch_forward(
                buffer, x, ids, p, w1, w2, y, limit, "none", False, False, shared_inputs, prepared, legacy
            )
            counts = state.counts
            if finish is not None:
                finish_shared_forward(finish, y, sw2.numel() // x.shape[-1], "none", limit)
        if stats is not None:
            stats.add_(counts)
            stats.record_stream(caller)
    if separate:
        return y, extra[1]
    return y, counts
