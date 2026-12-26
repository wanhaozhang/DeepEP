# Copyright (c) 2026, Lu Lu
# Modified by SimpleBright_Man 2026

"""MegaMoE public inputs, collective resources and native execution plans."""

from __future__ import annotations

from functools import lru_cache
import importlib
import math
import numbers
import threading
import sys
from typing import TYPE_CHECKING, Literal

from ..api import SymmBuffer as _BaseBuffer, _MegaRuntime
from deep_ep._runtime import integer, warn_unclosed
from deep_ep._native import npu_api, require_native
from deep_ep._store import StoreGroup
from .validation import check_routing, collective_check

if TYPE_CHECKING:
    from collections.abc import Callable
    from torch import Tensor, dtype
    from torch.distributed import ProcessGroup
    from ._w8a8 import PreparedSharedW8A8Weights, PreparedW8A8Weight

    WeightPair = tuple[Tensor, Tensor]
    BackwardWeightsProvider = Callable[
        [], tuple[tuple[PreparedW8A8Weight, PreparedW8A8Weight] | None, PreparedSharedW8A8Weights | None]
    ]


@lru_cache(maxsize=1)
def _extension():
    core = require_native("MegaMoE")
    if not hasattr(core, "create_megamoe_runtime"):
        raise RuntimeError("Install a wheel built with DEEPEP_BUILD_MEGAMOE=ON")
    try:
        extension = importlib.import_module(".._native_C", __package__)
    except ImportError as error:
        raise ImportError("Cannot load MegaMoE Beta: check matching Torch, torch_npu, CANN and SHMEM") from error
    if getattr(extension, "api_protocol", None) != 16:
        raise RuntimeError("MegaMoE Python/native versions differ; rebuild and reinstall the complete Beta wheel")
    return extension


def build_mode() -> str:
    """Return the installed MegaMoE build mode (full, train, w8a8_train or bf16_train)."""
    # Wheels predating selective builds always shipped all three capabilities.
    return getattr(_extension(), "build_mode", "full")


def _check_build_mode(bf16_training: bool, w8a8_training: bool) -> None:
    mode = build_mode()
    if mode == "full":
        return
    if bf16_training:
        if mode in ("train", "bf16_train"):
            return
        feature = "BF16 training"
    elif w8a8_training:
        if mode in ("train", "w8a8_train"):
            return
        feature = "W8A8 training"
    else:
        feature = "inference (need_grad=False)"
    raise RuntimeError(
        f"MegaMoE wheel built with DEEPEP_MEGAMOE_BUILD_MODE={mode} does not include {feature}. "
        "Install a compatible wheel or rebuild with DEEPEP_MEGAMOE_BUILD_MODE=full."
    )


def _pair(value, name):
    if not isinstance(value, tuple) or len(value) != 2:
        raise TypeError(f"{name} must be (quantized_data, E8M0_scales)")
    return value


def _routed_weight_layout(w1, w2, dimensions=None):
    if getattr(w1, "ndim", 0) == getattr(w2, "ndim", 0) == 3:
        for legacy in (False, True):
            e, n, h = (w1.shape[0], w1.shape[2], w1.shape[1]) if legacy else w1.shape
            if n % 2 or (dimensions is not None and (e, h, n // 2) != dimensions):
                continue
            expected_w2 = (e, n // 2, h) if legacy else (e, h, n // 2)
            if tuple(w2.shape) == expected_w2:
                return legacy, (e, h, n // 2)
    raise ValueError("Routed weights must use [E,2F,H]/[E,H,F] or [E,H,2F]/[E,F,H]")


def _check_fp4_weight_format(weight, name):
    import torch_npu

    actual = torch_npu.get_npu_format(weight)
    # 请求 NZ(29) 不等于返回码必为29：torch_npu 将 FP4 C0=32 映射成 uint8 C0=16(50)。
    # 不能放行所有 NZ 子格式，uint8 C0=32(51) 并非本路径的打包布局。
    if actual not in (29, 50):
        raise ValueError(
            f"{name}: packed FP4 weights require NZ format 29 or 50 (NZ_C0_16), "
            f"got format={actual}, dtype={weight.dtype}, shape={tuple(weight.shape)}; "
            "call transform_weights_for_mega_moe on raw ND weights once"
        )


def _check_shared_fp8_weight_format(weight, name):
    import torch_npu

    actual = torch_npu.get_npu_format(weight)
    if actual not in (29, 51):
        raise ValueError(
            f"{name}: shared FP8 weights require NZ format 29 or 51 (NZ_C0_32), got format={actual}; "
            "call transform_weights_for_mega_moe(..., shared=True) on raw ND weights once"
        )


class SymmBuffer(_BaseBuffer):
    """Collective resource owner. All ranks construct/call/destroy in the same order.

    num_experts is global; intermediate_hidden is the post-SwiGLU width.
    This Beta supports nonempty, same-BS calls and one device operation at a time per buffer.
    Differentiable forwards retain independent states for their backwards.
    W8A8 training defaults to eight ranks per node. Pass the actual count for other layouts.
    """

    _training_api = sys.modules[__name__]

    def __init__(
        self,
        group: ProcessGroup | StoreGroup,
        num_experts: int,
        num_max_tokens_per_rank: int,
        num_topk: int,
        hidden: int,
        intermediate_hidden: int,
        num_shared_experts: int = 0,
        mma_type: str = "fp8xfp4",
        activation: str = "swiglu",
        *,
        ranks_per_node: int | None = None,
        timeout: int = 120,
        need_grad: bool = False,
        gmm1_save_type: str | None = None,
        max_recv_tokens: int | None = None,
        flexbal: bool = False,
        debug_collectives: bool = False,
        save_dispatched_x: bool = True,
        save_shared_gate_up: bool = True,
        shared_gmm1_save_type: str | None = None,
        dispatch_bf16: bool = False,
        shared_precision: str = "mxfp8",
        forward_dispatch: str | None = None,
        forward_combine: str | None = None,
        backward_redispatch: str | None = None,
        backward_dispatch: str | None = None,
        backward_combine: str | None = None,
        route_weight_before_quant: bool = False,
        variable_token_counts: bool = False,
        backward_dispatch_qp_weights: tuple[int, ...] | Literal["auto"] | None = None,
    ):
        import torch
        import torch.distributed as dist

        self.flexbal = False

        if not isinstance(group, (StoreGroup, dist.ProcessGroup)):
            raise TypeError("Pass a StoreGroup or an initialized ProcessGroup explicitly")
        size = group.size() if isinstance(group, StoreGroup) else dist.get_world_size(group)
        bf16 = mma_type == "bf16xbf16"
        bf16_training = bf16 and need_grad is True
        w8a8_training = mma_type == "fp8xfp8" and need_grad is True
        if ranks_per_node is None:
            ranks_per_node = 8 if bf16_training or w8a8_training else 0
        stages = (forward_dispatch, forward_combine, backward_redispatch, backward_dispatch, backward_combine)
        udma_stages = 0
        qp_weights = ()
        auto_qps = 0
        if gmm1_save_type is None:
            gmm1_save_type = "bf16"
        error = None
        try:
            if shared_gmm1_save_type is None:
                shared_gmm1_save_type = "bf16" if save_shared_gate_up else "none"
            elif shared_gmm1_save_type not in ("bf16", "mxfp8", "none"):
                raise ValueError("shared_gmm1_save_type must be bf16, mxfp8 or none")
            elif not (bf16_training or w8a8_training):
                raise ValueError("shared_gmm1_save_type requires BF16 or W8A8 training")
            elif not save_shared_gate_up and shared_gmm1_save_type != "none":
                raise ValueError("save_shared_gate_up=False conflicts with saving shared GMM1")
            stage_transport = bf16 or mma_type == "fp8xfp8"
            udma_available = stage_transport and hasattr(_extension(), "training_udma_qps")
            if need_grad and udma_available:
                ext = _extension()
                udma_stages = ext.w8a8_default_udma_stages if w8a8_training else ext.bf16_default_udma_stages
            for i, engine in enumerate(stages):
                if engine not in (None, "mte", "udma"):
                    raise ValueError("Stage transport must be mte or udma")
                if engine is not None and (not stage_transport or (i >= 2 and not need_grad)):
                    raise ValueError("Transport settings require W8A8 or BF16; backward stages require training")
                if engine == "udma" and not udma_available:
                    raise ValueError("UDMA requires a wheel built with DEEPEP_MEGAMOE_UDMA=ON")
                if engine == "udma":
                    udma_stages |= 1 << i
                elif engine == "mte":
                    udma_stages &= ~(1 << i)
            integer("num_experts", num_experts, 1, 2048 if bf16 else 16384)
            integer("num_max_tokens_per_rank", num_max_tokens_per_rank, 1, 16384 if bf16 else 65536)
            integer("num_topk", num_topk, 1, min(32, num_experts))
            integer("hidden", hidden, 256 if bf16 else 1024, 131072 if bf16 else 8192)
            integer("intermediate_hidden", intermediate_hidden, 256, 131072 if bf16 else 4096)
            integer("num_shared_experts", num_shared_experts, 0, 8)
            integer("world_size", size, 2, 1024 if bf16 else 128)
            integer("ranks_per_node", ranks_per_node, 0, size)
            integer("timeout", timeout, 1, 3600 if bf16 else 300)
            if hidden % (256 if bf16 else 64) or intermediate_hidden % (256 if bf16 else 128):
                divisors = (256, 256) if bf16 else (64, 128)
                raise ValueError(f"hidden must be divisible by {divisors[0]}; intermediate_hidden by {divisors[1]}")
            if activation != "swiglu" or mma_type not in {"fp8xfp4", "fp8xfp8", "bf16xbf16"}:
                raise ValueError("Only SwiGLU with fp8xfp4, fp8xfp8 or bf16xbf16 is supported")
            if type(dispatch_bf16) is not bool:
                raise ValueError("dispatch_bf16 must be a bool")
            if type(save_shared_gate_up) is not bool:
                raise TypeError("save_shared_gate_up must be bool")
            if shared_precision not in ("mxfp8", "bf16"):
                raise ValueError("shared_precision must be mxfp8 or bf16")
            if type(route_weight_before_quant) is not bool or type(variable_token_counts) is not bool:
                raise TypeError("route_weight_before_quant and variable_token_counts must be bool")
            if variable_token_counts and mma_type != "fp8xfp4":
                raise ValueError("Variable token counts require FP8xFP4")
            if route_weight_before_quant and (mma_type != "fp8xfp4" or num_topk > 8):
                raise ValueError("Pre-quantization route weighting requires FP8xFP4 with TopK <= 8")
            if num_experts % size or num_experts // size > (32 if bf16 else 128):
                raise ValueError(f"Experts must divide EP, with at most {32 if bf16 else 128} local experts")
            if (
                type(need_grad) is not bool
                or type(debug_collectives) is not bool
                or type(save_dispatched_x) is not bool
            ):
                raise TypeError("need_grad, debug_collectives and save_dispatched_x must be bool")
            if gmm1_save_type not in {"bf16", "none", "mxfp8"}:
                raise ValueError("gmm1_save_type must be bf16, none or mxfp8")
            # Select by buffer contract, including training calls made inside torch.no_grad().
            _check_build_mode(bf16_training, w8a8_training)
            if bf16:
                if max_recv_tokens is None and not need_grad:
                    max_recv_tokens = _extension()._inference_max_recv_tokens(
                        num_max_tokens_per_rank, size, num_topk, num_experts // size
                    )
                integer("max_recv_tokens", max_recv_tokens, 1, (1 << 31) - 1)
            elif w8a8_training:
                if max_recv_tokens is not None:
                    integer("max_recv_tokens", max_recv_tokens, 1, (1 << 31) - 1)
            elif not save_dispatched_x or need_grad or max_recv_tokens is not None or gmm1_save_type != "bf16":
                raise ValueError("Training and receive-capacity settings require BF16 or W8A8 training")
            if ranks_per_node and size % ranks_per_node:
                raise ValueError("ranks_per_node must divide EP (contiguous node-major ranks)")
            qp_weight_path = (w8a8_training and udma_stages & (1 << 3) and
                              gmm1_save_type != "none" and not dispatch_bf16)
            if isinstance(backward_dispatch_qp_weights, str) and backward_dispatch_qp_weights == "auto":
                if qp_weight_path and 0 < ranks_per_node < size:
                    qp_count = _extension().training_udma_qps()
                    auto_qps = qp_count if size > qp_count else 0
            elif backward_dispatch_qp_weights is not None:
                if not qp_weight_path:
                    raise ValueError("QP weights require saved Gate/Up and UDMA dY Dispatch with MXFP8 transport")
                if not 0 < ranks_per_node < size:
                    raise ValueError("QP weights require a multi-node EP group with explicit ranks_per_node")
                qp_count = _extension().training_udma_qps()
                qp_weights = tuple(backward_dispatch_qp_weights)
                if size <= qp_count or len(qp_weights) != qp_count:
                    raise ValueError("QP weights require one weight per local QP and more EP ranks than QPs")
                for weight in qp_weights:
                    integer("backward_dispatch_qp_weights entry", weight, 1, 255)
        except (TypeError, ValueError, ImportError, RuntimeError) as failure:
            error = str(failure)
        # 在进入 SHMEM 之前共同校验布局，不能各 rank 各自选择通信偏移。
        config = (
            num_experts,
            num_max_tokens_per_rank,
            num_topk,
            hidden,
            intermediate_hidden,
            num_shared_experts,
            mma_type,
            activation,
            ranks_per_node,
            timeout,
            need_grad,
            gmm1_save_type,
            max_recv_tokens,
            debug_collectives,
            save_dispatched_x,
            shared_gmm1_save_type,
            dispatch_bf16,
            shared_precision,
            udma_stages,
            route_weight_before_quant,
            variable_token_counts,
        )
        # QP weights can differ by rank. They change local read ownership, not the shared window layout.
        collective_check(group, "configuration", error, config)
        ext = _extension()
        if bf16:
            if not getattr(ext, "bf16_enabled", False):
                raise RuntimeError("Install a wheel built with DEEPEP_BUILD_MEGAMOE=ON")
            capacity = int(
                ext.bf16_buffer_size(
                    num_max_tokens_per_rank,
                    hidden,
                    intermediate_hidden,
                    num_topk,
                    size,
                    num_experts // size,
                    max_recv_tokens,
                    need_grad,
                )
            )
        elif w8a8_training:
            dimensions = (size, num_experts // size, num_max_tokens_per_rank, num_topk, hidden)
            forward_bytes = ext.w8a8_training_buffer_size(*dimensions, save_dispatched_x and dispatch_bf16)
            capacity = forward_bytes + ext.w8a8_backward_buffer_size(*dimensions, not save_dispatched_x)
        else:
            if not getattr(ext, "quantized_enabled", True):
                raise RuntimeError("Install a wheel built with DEEPEP_BUILD_MEGAMOE=ON")
            capacity = int(
                ext.buffer_size(
                    size,
                    num_experts // size,
                    num_max_tokens_per_rank,
                    num_topk,
                    hidden,
                    route_weight_before_quant or variable_token_counts,
                )
            )
        self._lock = threading.Lock()
        self._device = torch.device(f"npu:{npu_api().current_device()}")
        self._plan = self._plan_bs = None
        self.group, self.num_experts = group, num_experts
        self.num_max_tokens_per_rank, self.num_topk = num_max_tokens_per_rank, num_topk
        self.hidden, self.intermediate_hidden = hidden, intermediate_hidden
        self.num_shared_experts, self.mma_type = num_shared_experts, mma_type
        self.route_weight_before_quant = route_weight_before_quant
        self.variable_token_counts = variable_token_counts
        self.ranks_per_node = ranks_per_node
        self.shared_gmm1_save_type = shared_gmm1_save_type
        self.save_shared_gate_up = shared_gmm1_save_type != "none"
        self.shared_precision = "bf16" if bf16 else shared_precision
        # Bound per forward so interleaved microbatches keep their own shared backward provider.
        self.shared_backward = None
        self.shared_forward = None
        self.dispatch_bf16 = dispatch_bf16
        self._udma_stages = udma_stages
        self._backward_dispatch_qp_weights = qp_weights
        self.save_dispatched_x = save_dispatched_x
        self.dispatch_rebuilder = None
        self.need_grad, self.gmm1_save_type = need_grad, gmm1_save_type
        self._w8a8_training = w8a8_training
        self._w8a8_forward_bytes = forward_bytes if w8a8_training else 0
        self._w8a8_backward_plan = None
        self.max_recv_tokens = max_recv_tokens
        self._plan_key = None
        self._graph_plans = {}
        self.x = self.x_sf = self.topk_idx = self.topk_weights = None
        error = None
        try:
            self.allocate_inputs()
        except Exception as failure:
            error = str(failure)
        # 输入分配失败先通知所有 rank，再进入 SHMEM，避免其他 rank 已在建链等待。
        collective_check(group, "input allocation", error)
        route_log = None
        if auto_qps:
            from .._dispatch_qp_routes import DispatchQpRouteLog

            route_log = DispatchQpRouteLog()
        self._runtime = _MegaRuntime(
            group,
            capacity,
            timeout,
            bf16=bf16,
            bf16_training=bf16_training,
            w8a8_training=w8a8_training,
            udma_qps=ext.training_udma_qps() if udma_stages else 0,
            debug_collectives=debug_collectives,
        )
        if route_log is not None:
            self._backward_dispatch_qp_weights = route_log.weights(self._runtime.rank, size, ranks_per_node, auto_qps)
        if bf16:
            self._runtime.barrier()

    def allocate_inputs(self):
        """Legacy idempotent helper. Inputs are already allocated by the constructor."""
        import torch

        if hasattr(self, "_runtime"):
            self._runtime.ensure_alive()
        if self.x is not None:
            return self
        input_bf16 = self.mma_type == "bf16xbf16" or self._w8a8_training
        self.x = torch.empty(
            (self.num_max_tokens_per_rank, self.hidden),
            dtype=torch.bfloat16 if input_bf16 else torch.float8_e4m3fn,
            device=self._device,
        )
        self.x_sf = (
            None
            if input_bf16
            else torch.empty(
                (self.num_max_tokens_per_rank, self.hidden // 32), dtype=torch.float8_e8m0fnu, device=self._device
            )
        )
        self.topk_idx = torch.empty(
            (self.num_max_tokens_per_rank, self.num_topk), dtype=torch.int32, device=self._device
        )
        self.topk_weights = torch.empty_like(self.topk_idx, dtype=torch.float32)
        return self

    def _prepare(self, bs, limit=0.0, save_type=None, *, capturing=None):
        integer("BS", bs, 1, self.num_max_tokens_per_rank)
        if self.mma_type == "bf16xbf16":
            from .._bf16 import prepare_plan, validate_buffer_inputs

            validate_buffer_inputs(self, bs)
            return prepare_plan(self, bs, limit, save_type)
        if self._w8a8_training:
            return self._prepare_w8a8_training(bs)
        if capturing is None:
            capturing = self._stream_is_capturing()
        if self._plan_bs == bs:
            if capturing:
                if self._plan.compute_replay_enabled:
                    raise RuntimeError("Compute replay cannot run during graph capture")
                self._graph_plans[bs] = self._plan
            return
        previous = self._plan
        plan = self._graph_plans.get(bs)
        if plan is None:
            # A captured graph can later write its scratch without going through this method.
            workspace_hint = None
            if previous is not None and self._plan_bs not in self._graph_plans:
                workspace_hint = previous.workspace_tensor
            runtime = self._runtime
            address = require_native("MegaMoE").megamoe_workspace_address(runtime.native)
            ext = _extension()
            plan = ext.Plan(
                self.x[:bs],
                self.intermediate_hidden,
                self.num_topk,
                self.num_experts // self.group.size(),
                self.group.size(),
                self.num_max_tokens_per_rank,
                self.mma_type == "fp8xfp4",
                self.num_shared_experts,
                self.ranks_per_node,
                ext.ffts_config(),
                address,
                runtime.native.capacity,
                -1,
                self.route_weight_before_quant,
                self.variable_token_counts,
                workspace_hint,
            )
        if previous is not None:
            previous.disable_compute_replay()
        self._plan, self._plan_bs = plan, bs
        if capturing:
            self._graph_plans[bs] = self._plan

    def _prepare_w8a8_training(self, bs):
        # Shared training planes are folded into one physical FFN.
        shared_experts = int(self.num_shared_experts > 0)
        if self.shared_forward is not None:
            shared_experts = 0
        key = (bs, self.max_recv_tokens, shared_experts)
        if self._plan_key == key:
            return
        # 只保留当前 BS 的计划，不让不同 BS 的最坏容量 workspace 累积占满 HBM。
        self._plan = self._plan_bs = self._plan_key = None
        runtime = self._runtime
        address = require_native("MegaMoE").megamoe_workspace_address(runtime.native)
        ext = _extension()
        self._plan = ext.Plan(
            self.x[:bs],
            self.intermediate_hidden,
            self.num_topk,
            self.num_experts // self.group.size(),
            self.group.size(),
            self.num_max_tokens_per_rank,
            self.mma_type == "fp8xfp4",
            shared_experts,
            self.ranks_per_node,
            ext.ffts_config(),
            address,
            self._w8a8_forward_bytes,
            w8a8_training=True,
            max_recv_tokens=self.max_recv_tokens or 0,
        )
        self._plan_bs = bs
        self._plan_key = key

    def _prepare_w8a8_backward(self, value):
        if self._w8a8_backward_plan is None:
            runtime = self._runtime
            address = require_native("MegaMoE").megamoe_workspace_address(runtime.native)
            ext = _extension()
            plan = None
            error = None
            try:
                topology = {}
                if self._backward_dispatch_qp_weights:
                    topology["dispatch_qp_weights"] = self._backward_dispatch_qp_weights
                plan = ext.W8A8BackwardPlan(
                    address + self._w8a8_forward_bytes,
                    runtime.native.capacity - self._w8a8_forward_bytes,
                    self.num_max_tokens_per_rank,
                    self.hidden,
                    self.intermediate_hidden,
                    self.num_topk,
                    self.num_experts // runtime.world_size,
                    runtime.world_size,
                    value,
                    ext.ffts_config(),
                    self.ranks_per_node,
                    **topology,
                )
            except (TypeError, ValueError, RuntimeError) as failure:
                error = str(failure)
            collective_check(self.group, "W8A8 backward plan", error)
            self._w8a8_backward_plan = plan
        return self._w8a8_backward_plan

    def prepare(self, bs: int) -> SymmBuffer:
        """Collectively prepare/reuse one BS before timing; all ranks must call together."""
        error = None
        with self._lock:
            try:
                self._runtime.ensure_alive()
                integer("BS", bs, 1, self.num_max_tokens_per_rank)
            except Exception as failure:
                error = str(failure)
            collective_check(self.group, "prepare", error, None if self.variable_token_counts else bs)
            try:
                runtime = self._runtime
                if self.mma_type == "bf16xbf16" or self._w8a8_training:
                    runtime.use_caller_stream()
                    self._prepare(bs)
                else:
                    runtime.stream.wait_stream(npu_api().current_stream(runtime.device))
                    with npu_api().stream(runtime.stream):
                        self._prepare(bs)
            except Exception as failure:
                error = str(failure)
            stage = "prepare complete" if self.variable_token_counts else f"prepare BS={bs}"
            collective_check(self.group, stage, error)
        return self

    @staticmethod
    def _stream_is_capturing():
        return bool(getattr(npu_api(), "is_current_stream_capturing", lambda: False)())

    def retain_prepared_plan(self):
        """Keep a prepared quantized plan alive for graph replay on its work stream."""
        with self._lock:
            self._runtime.ensure_alive()
            if self.mma_type == "bf16xbf16" or self._plan is None:
                raise RuntimeError("Prepare a quantized MegaMoE plan before retaining it")
            self._graph_plans[self._plan_bs] = self._plan

    def enable_compute_replay(self):
        """Replay local expert compute using a priming forward's dispatch data."""
        with self._lock:
            self._runtime.ensure_alive()
            if self.mma_type == "bf16xbf16" or self._plan is None:
                raise RuntimeError("Compute replay requires a quantized plan and a priming forward")
            if self._stream_is_capturing():
                raise RuntimeError("Compute replay cannot be enabled during graph capture")
            _check_build_mode(bf16_training=False, w8a8_training=False)
            self._plan.enable_compute_replay()

    def disable_compute_replay(self):
        """Restore complete forwards and require a new one before re-enabling replay."""
        with self._lock:
            self._runtime.ensure_alive()
            if self.mma_type == "bf16xbf16" or self._plan is None:
                raise RuntimeError("Compute replay requires a prepared quantized plan")
            _check_build_mode(bf16_training=False, w8a8_training=False)
            self._plan.disable_compute_replay()

    @property
    def workspace_bytes(self) -> int:
        """Prepared local scratch only; excludes symmetric heap, inputs and weights."""
        return self._plan.workspace_bytes if self._plan is not None else 0

    @property
    def symmetric_buffer_bytes(self) -> int:
        return self._runtime.native.capacity

    @property
    def timer_enabled(self) -> bool:
        return bool(_extension().timer_enabled and self.mma_type == "fp8xfp4")

    def allocate_timer(self) -> Tensor:
        """Fresh zeroed device trace; pass only to a separate diagnostic invocation."""
        import torch

        self._runtime.ensure_alive()
        if not self.timer_enabled:
            raise RuntimeError("W4A8 timer requires DEEPEP_MEGAMOE_TIMER=ON")
        return torch.zeros(_extension().timer_numel, dtype=torch.int64, device=self._device)

    def validate_inputs(self, bs: int, *, x: Tensor | None = None) -> None:
        """Collective, synchronizing routing scan. Run after filling inputs, outside timing."""
        if self._w8a8_training:
            from ._w8a8 import validate_inputs

            error = None
            try:
                self._runtime.ensure_alive()
                integer("BS", bs, 1, self.num_max_tokens_per_rank)
                value = self.x[:bs] if x is None else x
                ids, p = self.topk_idx[:bs], self.topk_weights[:bs]
                validate_inputs(self, bs, value, ids, p)
                check_routing(ids.cpu().tolist(), p.detach().cpu().tolist(), self.num_experts, self.num_topk)
            except (ValueError, RuntimeError, TypeError) as failure:
                error = str(failure)
            collective_check(self.group, "input preflight", error, bs)
            return
        if self.mma_type == "bf16xbf16":
            error = None
            try:
                from .._bf16 import validate_buffer_inputs

                self._runtime.ensure_alive()
                integer("BS", bs, 1, self.num_max_tokens_per_rank)
                if x is not None:
                    raise ValueError("Assign the original BF16 input to sym_buffer.x")
                validate_buffer_inputs(self, bs)
                check_routing(
                    self.topk_idx[:bs].cpu().tolist(),
                    self.topk_weights[:bs].cpu().tolist(),
                    self.num_experts,
                    self.num_topk,
                )
            except Exception as failure:
                error = str(failure)
            collective_check(self.group, "input preflight", error, bs)
            return
        error = None
        try:
            import torch

            self._runtime.ensure_alive()
            integer("BS", bs, 1, self.num_max_tokens_per_rank)
            for name, tensor, dtype, shape in (
                ("topk_idx", self.topk_idx, torch.int32, (self.num_max_tokens_per_rank, self.num_topk)),
                ("topk_weights", self.topk_weights, torch.float32, (self.num_max_tokens_per_rank, self.num_topk)),
            ):
                if tensor.device != self._device or tensor.dtype != dtype or tuple(tensor.shape) != shape:
                    raise ValueError(f"{name} must retain its buffer dtype/device/shape")
            if x is None:
                for name, tensor, dtype, shape in (
                    ("x", self.x, torch.float8_e4m3fn, (self.num_max_tokens_per_rank, self.hidden)),
                    ("x_sf", self.x_sf, torch.float8_e8m0fnu, (self.num_max_tokens_per_rank, self.hidden // 32)),
                ):
                    if (
                        tensor.device != self._device
                        or tensor.dtype != dtype
                        or tuple(tensor.shape) != shape
                        or not tensor.is_contiguous()
                    ):
                        raise ValueError(f"{name} must retain its buffer dtype/device/contiguous shape")
            if x is not None and (
                x.dtype != torch.bfloat16 or x.device != self._device or tuple(x.shape) != (bs, self.hidden)
            ):
                raise ValueError("x override must be BF16 [BS,H] on the buffer device")
            check_routing(
                self.topk_idx[:bs].cpu().tolist(),
                self.topk_weights[:bs].cpu().tolist(),
                self.num_experts,
                self.num_topk,
                allow_invalid=self.variable_token_counts,
            )
        except Exception as failure:
            error = str(failure)
        collective_check(
            self.group, "input preflight", error, (None if self.variable_token_counts else bs, x is not None)
        )

    def _check_ready(self):
        self._runtime.ensure_alive()

    def destroy(self):
        with self._lock:
            self._runtime.close()
            self._plan = self._plan_bs = self._plan_key = None
            self._w8a8_backward_plan = None
            self._graph_plans.clear()
            self.x = self.x_sf = self.topk_idx = self.topk_weights = None

    def __del__(self):
        warn_unclosed(self)


def mega_moe(
    x,
    topk_idx,
    topk_weights,
    l1_weights,
    l2_weights,
    sym_buffer,
    *,
    shared_l1_weights=None,
    shared_l2_weights=None,
    out=None,
    timer=None,
    activation_clamp=None,
    weight_grad_dtype=None,
    weight_grad_out=None,
    shared_x=None,
    shared_out=None,
):
    """Explicit-input convenience API; prefer fp8_fp4_mega_moe for DeepGEMM-style use.

    x: BF16 [B,H], or (FP8 E4M3 [B,H], E8M0 [B,H/32]).
    FP8 is copied into the original communication record, never dequantized/requantized.
    With an FP8xFP8 training buffer, x and the original weights are BF16.
    The weight gradient options follow fp8_fp4_mega_moe.
    """
    return _run(
        x,
        topk_idx,
        topk_weights,
        l1_weights,
        l2_weights,
        sym_buffer,
        shared_l1_weights=shared_l1_weights,
        shared_l2_weights=shared_l2_weights,
        out=out,
        timer=timer,
        activation_clamp=activation_clamp,
        weight_grad_dtype=weight_grad_dtype,
        weight_grad_out=weight_grad_out, shared_x=shared_x, shared_out=shared_out,
    )


def _run(
    x,
    topk_idx,
    topk_weights,
    l1_weights,
    l2_weights,
    sym_buffer,
    *,
    shared_l1_weights=None,
    shared_l2_weights=None,
    out=None,
    timer=None,
    cumulative_stats=None,
    activation_clamp=None,
    weight_grad_dtype=None,
    weight_grad_out=None,
    shared_x=None,
    shared_out=None,
):
    import torch

    if not isinstance(sym_buffer, SymmBuffer):
        raise TypeError("sym_buffer must be this installation's MegaMoE SymmBuffer")
    if sym_buffer._w8a8_training:
        from ._w8a8 import run

        if timer is not None:
            raise ValueError("Use TimerCapture for W8A8 training")
        if out is None:
            out = torch.empty_like(x)
        return run(
            out,
            x,
            topk_idx,
            topk_weights,
            l1_weights,
            l2_weights,
            sym_buffer,
            cumulative_stats,
            activation_clamp,
            shared_l1_weights,
            shared_l2_weights,
            weight_grad_dtype=weight_grad_dtype,
            weight_grad_out=weight_grad_out, shared_x=shared_x, shared_out=shared_out,
        )
    raise TypeError("Expected a W8A8 training buffer")


def prepare_w8a8_weights(
    l1_weights: Tensor,
    l2_weights: Tensor,
    *,
    weight_quant: str = "2d",
    phase: Literal["both", "forward", "backward", "backward_recompute"] = "both",
) -> tuple[PreparedW8A8Weight, PreparedW8A8Weight]:
    """Build the requested MXFP8 orientations from local FP32 or BF16 weights.

    "2d" uses one E8M0 scale per 32x32 block and transposes the same FP8
    values for backward. "1d" quantizes each orientation separately along K.
    The default "both" prepares forward and dgrad pairs for reuse. With
    backward_weights_provider, use "forward" for prepared_weights and
    "backward" in the provider for the same parameter version. Use
    "backward_recompute" when recomputing Gate/Up to include forward W1
    alongside both dgrad pairs. Omitted pairs are None.
    Storage contains quantized values and scales only. The positional weight
    tensors in fp8_fp4_mega_moe carry gradients back to the model parameters.
    Accepts both canonical and Megatron weights. The resulting pairs always
    use GEMM order. Reuse them until the source weight version changes.
    """
    from ._w8a8 import prepare_weights

    return prepare_weights(l1_weights, l2_weights, weight_quant, phase=phase)


def prepare_shared_w8a8_weights(
    l1: PreparedW8A8Weight, l2: PreparedW8A8Weight
) -> PreparedSharedW8A8Weights:
    """Pack framework-quantized shared weights once per weight version.

    Pass the routed format with one expert. W1 [1,2F,H]/[1,H,2F] and
    W2 [1,H,F]/[1,F,H] can both be given in the reverse order. Each direction has
    contiguous E4M3 values and E8M0 scales of shape [1,N,K/64,2]. Scales
    may come from 32x32 weight tiles or independent K-axis groups in
    each orientation. The helper waits on producer events and rearranges
    W1 dgrad for the shared kernel. Pass the result as prepared_shared_weights.
    With backward_weights_provider, forward can omit both dgrad pairs.
    The backward pack can omit both forward pairs unless Gate/Up must be
    recomputed, in which case include the forward W1 pair as well.
    """
    from ._w8a8 import prepare_shared_weights

    return prepare_shared_weights(l1, l2)


def fp8_fp4_mega_moe(
    y: Tensor,
    l1_weights: WeightPair | Tensor,
    l2_weights: WeightPair | Tensor,
    sym_buffer: SymmBuffer,
    shared_l1_weights: WeightPair | Tensor | None = None,
    shared_l2_weights: WeightPair | Tensor | None = None,
    cumulative_local_expert_recv_stats: Tensor | None = None,
    recipe: tuple[int, int, int] = (1, 1, 32),
    activation: str = "swiglu",
    activation_clamp: float | None = None,
    fast_math: bool = True,
    *,
    x: Tensor | None = None,
    timer: Tensor | None = None,
    prepared_weights: tuple[PreparedW8A8Weight, PreparedW8A8Weight] | None = None,
    prepared_shared_weights: PreparedSharedW8A8Weights | None = None,
    backward_weights_provider: BackwardWeightsProvider | None = None,
    weight_grad_dtype: dtype | None = None,
    weight_grad_out: tuple[Tensor, ...] | None = None,
    shared_x: Tensor | None = None,
    shared_out: Tensor | None = None,
):
    """Write BF16 y in place, return None; accumulate stats if supplied.

    Positional parameters follow DeepGEMM. Ascend-only keyword extensions:
    x is optional BF16 [BS,H] (quantized internally, NOT BF16 GEMM);
    timer is a fresh buffer.allocate_timer() for a separate diagnostic call.
    Inference applies route weights after GMM2.
    With mma_type="fp8xfp8" and need_grad=True, pass BF16 x and routed
    weights. Unprepared BF16 weights use 32x32 block quantization before
    kernel launch. Pass prepared_weights to reuse prequantized routed weights
    and bind BF16 or FP32 master weights. In fused MXFP8 shared mode,
    prepared_shared_weights supplies the shared operands and leaves the
    BF16 or FP32 shared weight slots available for autograd. Frameworks
    can use same-shaped placeholders for prepared weights and consume
    FP32 gradients directly via weight_grad_out.
    To release prepared operands after forward, pass a per-call zero-argument
    backward_weights_provider. At backward it returns (routed, shared) for
    the same weight version, with None for each unprepared group. Supply
    dgrad operands and, for Gate/Up recomputation, the forward W1 pair.
    The provider must not capture the forward tensors. Without a provider
    autograd saves the prepared operands needed by backward.
    Native dW defaults to FP32. Select BF16 with weight_grad_dtype or supply
    BF16 output buffers and omit weight_grad_dtype.
    weight_grad_out optionally supplies (dW1, dW2) or (dW1, dW2, dSW1, dSW2).
    The backward overwrites these buffers and omits their autograd gradient
    returns. The caller must order subsequent reads and reuse across streams.
    Use these buffers to consume a gradient at a different dtype than its
    autograd weight. Training applies route weights before GMM2.
    W8A8 routed weights use either [E,2F,H]/[E,H,F] or [E,H,2F]/[E,F,H].
    Prepared W8A8 training accepts K-last pairs in either order. Each scale
    follows its data. With prepared_shared_weights, the shared master slots
    support both layouts as well. Each dW follows its own master slot.
    Inference scales stay in [E,N,ceil(K/64),2] order for both layouts.
    """
    if recipe != (1, 1, 32) or activation != "swiglu" or fast_math is not True:
        raise NotImplementedError("Beta supports recipe=(1,1,32), SwiGLU and default math")
    if not isinstance(sym_buffer, SymmBuffer):
        raise TypeError("sym_buffer must be this installation's MegaMoE SymmBuffer")
    import torch

    sym_buffer._runtime.ensure_alive()
    if y.ndim != 2 or y.dtype != torch.bfloat16:
        raise ValueError("y must be BF16 [BS,H]")
    bs = y.shape[0]
    if x is not None and (x.dtype != torch.bfloat16 or tuple(x.shape) != (bs, sym_buffer.hidden)):
        raise ValueError("x override must be BF16 [BS,H]; omit x for buffered FP8 input")
    if sym_buffer._w8a8_training:
        from ._w8a8 import run

        if timer is not None:
            raise ValueError("Use TimerCapture for W8A8 training")
        result = run(
            y,
            sym_buffer.x[:bs] if x is None else x,
            sym_buffer.topk_idx[:bs],
            sym_buffer.topk_weights[:bs],
            l1_weights,
            l2_weights,
            sym_buffer,
            cumulative_local_expert_recv_stats,
            activation_clamp,
            shared_l1_weights,
            shared_l2_weights,
            prepared_weights,
            weight_grad_dtype=weight_grad_dtype,
            weight_grad_out=weight_grad_out, shared_x=shared_x, shared_out=shared_out,
            prepared_shared=prepared_shared_weights,
            backward_weights_provider=backward_weights_provider,
        )
        return result if shared_x is not None or shared_out is not None else None
    raise TypeError("Expected a W8A8 training buffer")
