# Copyright (c) 2026, Lu Lu
# Modified by SimpleBright_Man 2026

"""MegaMoE public inputs, collective resources and native execution plans."""

from __future__ import annotations

from functools import lru_cache, wraps
import importlib
import math
import numbers
import os
import sys
import threading
from typing import TYPE_CHECKING

from deep_ep._runtime import Runtime, _physical_device_id, integer, warn_unclosed
from deep_ep._native import npu_api, require_native
from deep_ep._store import StoreGroup
from .validation import check_routing, collective_check

if TYPE_CHECKING:
    from torch import Tensor
    from torch.distributed import ProcessGroup

    WeightPair = tuple[Tensor, Tensor]


@lru_cache(maxsize=1)
def _extension():
    core = require_native("MegaMoE")
    if not hasattr(core, "create_megamoe_runtime"):
        raise RuntimeError("Install a wheel with the MegaMoE inference or BF16 component enabled")
    try:
        extension = importlib.import_module(__package__ + "._C")
    except ImportError as error:
        raise ImportError("Cannot load MegaMoE Beta: check matching Torch, torch_npu, CANN and SHMEM") from error
    if getattr(extension, "api_protocol", None) != 16:
        raise RuntimeError("MegaMoE Python/native versions differ; rebuild and reinstall the complete Beta wheel")
    return extension


def build_mode() -> str:
    """Return the installed MegaMoE build mode (full, w8a8_train, or bf16_train)."""
    return getattr(_extension(), "build_mode", "full")


def _check_build_mode(bf16_training: bool, w8a8_training: bool) -> None:
    _require_build_mode(build_mode(), bf16_training, w8a8_training)


def _require_build_mode(mode, bf16_training, w8a8_training):
    if mode == "full":
        return
    if bf16_training:
        if mode == "bf16_train":
            return
        feature = "BF16 training"
    elif w8a8_training:
        if mode == "w8a8_train":
            return
        feature = "W8A8 training"
    else:
        feature = "inference (need_grad=False)"
    raise RuntimeError(
        f"MegaMoE wheel built with DEEPEP_MEGAMOE_BUILD_MODE={mode} does not include {feature}. "
        "Install a compatible wheel or rebuild with DEEPEP_MEGAMOE_BUILD_MODE=full."
    )


_SPARSE_QP_SHIFT = 30
_SPARSE_LANES_TO_MODE = {0: 0, 4: 1, 12: 2}


def _resolve_megamoe_udma_sparse_lanes(udma_qps: int, token_qps: int, world_size: int = 0) -> int:
    """Resolve MegaMoE sparse per-peer UDMA QP spec (0=dense default, 4=4+8, 12=4+12)."""
    del world_size
    if not udma_qps:
        return 0
    dense = os.environ.get("DEEPEP_SHMEM_DENSE_QPS", "0")
    if dense not in ("0", "1"):
        raise ValueError("DEEPEP_SHMEM_DENSE_QPS must be 0 or 1")
    if token_qps != 32 or dense == "1":
        return 0
    raw = os.environ.get("DEEPEP_MEGAMOE_UDMA_QP_MODE")
    mode = (raw or "").strip().lower() or "dense"
    if mode in ("dense", "auto", "0", "off", "legacy"):
        return 0
    if mode in ("on_demand", "sparse", "sparse4", "sparse_4", "4", "4+8"):
        return 4
    if mode in ("sparse4w12", "sparse_4_12", "4+12", "12"):
        return 12
    raise ValueError(
        "DEEPEP_MEGAMOE_UDMA_QP_MODE must be one of dense (default), on_demand, or sparse4w12 (4+12); "
        f"got {raw!r}"
    )


def _encode_udma_stages_with_sparse(udma_stages: int, sparse_lanes: int) -> int:
    if not udma_stages or not sparse_lanes:
        return int(udma_stages)
    return int(udma_stages) | (_SPARSE_LANES_TO_MODE[sparse_lanes] << _SPARSE_QP_SHIFT)


class _MegaRuntime(Runtime):
    _megamoe = True

    def __init__(
        self,
        group,
        capacity,
        timeout=120,
        *,
        bf16=False,
        bf16_training=False,
        w8a8_training=False,
        udma_qps=0,
        udma_sparse_lanes=0,
        ranks_per_node=0,
        udma_token_qps=0,
        weight_arena=None,
        debug_collectives=False,
        **kwargs,
    ):
        self._bf16_context = None
        self._megamoe_train = bf16 or w8a8_training
        self._megamoe = not self._megamoe_train
        self._megamoe_udma_qps = udma_qps
        self._megamoe_udma_port_weighted_qps = udma_qps > 0
        self._megamoe_udma_sparse_lanes = udma_sparse_lanes if udma_qps > 0 else 0
        self._megamoe_ranks_per_node = ranks_per_node if self._megamoe_udma_sparse_lanes > 0 else 0
        self._megamoe_udma_token_qps = udma_token_qps if self._megamoe_udma_sparse_lanes > 0 else 0
        self._use_caller_stream = bf16 or w8a8_training
        self._weight_arena = weight_arena
        super().__init__(group, capacity, timeout, debug_collectives=debug_collectives, **kwargs)

    def close(self):
        # Drain the buffer's streams and close the window before invalidating
        # handles retained by older plans, including outstanding graphs.
        super().close()
        ctx = getattr(self, "_bf16_context", None)
        if ctx is not None:
            ctx._release()
            self._bf16_context = None

    def use_caller_stream(self):
        self.ensure_alive()
        # The buffer lock orders submissions on the host. Order the shared SHMEM window
        # on the device as well when successive calls use different streams.
        caller = npu_api().current_stream(self.device)
        if caller != self.stream:
            caller.wait_stream(self.stream)
            self.stream = caller
        return caller

    use_bf16_caller_stream = use_caller_stream


def _default_flexbal_max_recv_tokens(max_tokens: int, topk: int, world_size: int, home_experts: int) -> int:
    avg_rows = max_tokens * topk
    # Align with moonep_rank's 1.15x home-bypass threshold and 256-row HomeRowBudget.
    min_rows = max((avg_rows * 115 + 99) // 100, avg_rows + 256)
    aligned = (min_rows + 255) // 256 * 256
    worst_rows = max_tokens * world_size * min(topk, 2 * home_experts)
    return min(aligned, worst_rows)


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


def _pair(value, name):
    if not isinstance(value, tuple) or len(value) != 2:
        raise TypeError(f"{name} must be (quantized_data, E8M0_scales)")
    return value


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


def _check_dimensions(integer, num_experts, num_max_tokens_per_rank, num_topk, hidden, intermediate_hidden,
                      num_shared_experts, mma_type, activation, size, ranks_per_node, timeout, *,
                      max_tokens, check_world=True):
    bf16 = mma_type == "bf16xbf16"
    integer("num_experts", num_experts, 1, 2048 if bf16 else 16384)
    integer("num_max_tokens_per_rank", num_max_tokens_per_rank, 1, max_tokens)
    integer("num_topk", num_topk, 1, min(32, num_experts))
    integer("hidden", hidden, 256 if bf16 else 1024, 131072 if bf16 else 8192)
    integer("intermediate_hidden", intermediate_hidden, 256, 131072 if bf16 else 4096)
    integer("num_shared_experts", num_shared_experts, 0, 8)
    if check_world:
        integer("world_size", size, 2, 1024 if bf16 else 128)
    integer("ranks_per_node", ranks_per_node, 0, size)
    integer("timeout", timeout, 1, 3600 if bf16 else 300)
    if hidden % (256 if bf16 else 64) or intermediate_hidden % (256 if bf16 else 128):
        divisors = (256, 256) if bf16 else (64, 128)
        raise ValueError(f"hidden must be divisible by {divisors[0]}; intermediate_hidden by {divisors[1]}")
    if activation != "swiglu" or mma_type not in {"fp8xfp4", "fp8xfp8", "bf16xbf16"}:
        raise ValueError("Only SwiGLU with fp8xfp4, fp8xfp8 or bf16xbf16 is supported")


def _check_save_options(need_grad, debug_collectives, save_dispatched_x, gmm1_save_type):
    if (
        type(need_grad) is not bool
        or type(debug_collectives) is not bool
        or type(save_dispatched_x) is not bool
    ):
        raise TypeError("need_grad, debug_collectives and save_dispatched_x must be bool")
    if gmm1_save_type not in {"bf16", "none", "mxfp8"}:
        raise ValueError("gmm1_save_type must be bf16, none or mxfp8")


def _bf16_buffer_size(ext, max_tokens, hidden, intermediate, topk, size, home, max_recv_tokens, need_grad):
    if not getattr(ext, "bf16_enabled", False):
        raise RuntimeError("Install a wheel built with DEEPEP_BUILD_MEGAMOE=ON")
    return int(ext.bf16_buffer_size(max_tokens, hidden, intermediate, topk, size, home, max_recv_tokens, need_grad))


class SymmBuffer:
    """Collective resource owner. All ranks construct/call/destroy in the same order.

    ProcessGroup and StoreGroup distribute the SHMEM UID from group rank zero.
    Set DEEPEP_SHMEM_ENDPOINT on every rank to use endpoint bootstrap instead.

    num_experts is global; intermediate_hidden is the post-SwiGLU width.
    This Beta supports nonempty, same-BS calls and one device operation at a time per buffer.
    Differentiable BF16 forwards retain independent states for their backwards.
    """

    # Keep access to the creating extension even for inference, where
    # _training_api is deliberately unset.
    _buffer_api = sys.modules[__name__]
    _training_api = None
    _w8a8_training = False
    _w8a8_buffer = False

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
        flexbal: bool = False,
        route_weight_before_gmm2: bool | None = None,
        gmm1_save_type: str = "bf16",
        max_recv_tokens: int | None = None,
        debug_collectives: bool = False,
        save_dispatched_x: bool = False,
        redispatch_x: bool = False,
        shared_gmm1_save_type: str = "bf16",
        forward_dispatch: str | None = None,
        forward_combine: str | None = None,
        backward_redispatch: str | None = None,
        backward_dispatch: str | None = None,
        backward_combine: str | None = None,
        _extra_symmetric_bytes: int = 0,
        _external_buffers=(),
        udma_stages: int | None = None,
        _reserve_replica_weight_qps: bool = False,
        symmetric_weight_layers: int = 0,
        _symmetric_weight_layer_bytes: int = 0,
    ):
        import torch
        import torch.distributed as dist

        if not isinstance(group, (StoreGroup, dist.ProcessGroup)):
            raise TypeError("Pass a StoreGroup or an initialized ProcessGroup explicitly")
        size = group.size() if isinstance(group, StoreGroup) else dist.get_world_size(group)
        bf16 = mma_type == "bf16xbf16"
        if ranks_per_node is None:
            ranks_per_node = min(size, 8) if (bf16 and (size <= 8 or size % 8 == 0)) else 0
        stages = (forward_dispatch, forward_combine, backward_redispatch, backward_dispatch, backward_combine)
        error = None
        udma_qps = token_qps = udma_sparse_lanes = 0
        try:
            _check_dimensions(integer, num_experts, num_max_tokens_per_rank, num_topk, hidden, intermediate_hidden,
                              num_shared_experts, mma_type, activation, size, ranks_per_node, timeout, max_tokens=65536)
            if type(redispatch_x) is not bool:
                raise TypeError("redispatch_x must be bool")
            if redispatch_x and not (bf16 and need_grad):
                raise ValueError("redispatch_x requires BF16 training")
            if shared_gmm1_save_type != "bf16":
                raise ValueError("shared_gmm1_save_type must be bf16")
            if bf16 and need_grad and num_shared_experts and not save_dispatched_x:
                redispatch_x = True
            elif mma_type not in ("fp8xfp4", "bf16xbf16") and num_shared_experts:
                raise ValueError("Shared experts currently require FP8xFP4 weights")
            if num_experts % size or num_experts // size > (64 if bf16 else 128):
                raise ValueError(f"Experts must divide EP, with at most {64 if bf16 else 128} local experts")
            integer("_extra_symmetric_bytes", _extra_symmetric_bytes, 0, (1 << 62) - 1)
            if _extra_symmetric_bytes and not bf16:
                raise ValueError("Additional symmetric storage requires BF16")
            _check_save_options(need_grad, debug_collectives, save_dispatched_x, gmm1_save_type)
            if route_weight_before_gmm2 is None:
                route_weight_before_gmm2 = bool(need_grad)
            elif type(route_weight_before_gmm2) is not bool:
                raise TypeError("route_weight_before_gmm2 must be bool or None")
            if need_grad and not route_weight_before_gmm2:
                raise ValueError("Training requires route_weight_before_gmm2=True")
            if mma_type == "fp8xfp4" and route_weight_before_gmm2:
                raise ValueError("route_weight_before_gmm2 is only supported for bf16xbf16 and fp8xfp8")
            if bf16:
                if max_recv_tokens is None and not need_grad:
                    max_recv_tokens = _extension()._inference_max_recv_tokens(
                        num_max_tokens_per_rank, size, num_topk, num_experts // size
                    )
                integer("max_recv_tokens", max_recv_tokens, 1, (1 << 31) - 1)
            elif save_dispatched_x or need_grad or max_recv_tokens is not None or gmm1_save_type != "bf16":
                raise ValueError("Training and receive-capacity settings require bf16xbf16")
            if ranks_per_node and size % ranks_per_node:
                raise ValueError("ranks_per_node must divide EP (contiguous node-major ranks)")
            bf16_training = bf16 and need_grad is True
            udma_available = bf16 and hasattr(_extension(), "training_udma_qps")
            if udma_stages is None:
                if bf16_training:
                    udma_stages = getattr(_extension(), "bf16_default_udma_stages", 0)
                elif udma_available:
                    # Default BF16 inference to ForwardDispatch | ForwardCombine UDMA.
                    # Small-BS Decode callers can explicitly pass forward_dispatch="mte", forward_combine="mte".
                    udma_stages = 3
                else:
                    udma_stages = 0
            integer("udma_stages", udma_stages, 0, 31)
            for i, engine in enumerate(stages):
                if engine not in (None, "mte", "udma"):
                    raise ValueError("Stage transport must be mte or udma")
                if engine is not None and (not bf16 or (i >= 2 and not need_grad)):
                    raise ValueError("Transport settings require BF16; backward stages require training")
                if engine == "udma" and not udma_available:
                    raise ValueError("UDMA requires a wheel built with DEEPEP_MEGAMOE_UDMA=ON")
                if engine == "udma":
                    udma_stages |= 1 << i
                elif engine == "mte":
                    udma_stages &= ~(1 << i)
            if _external_buffers:
                raise ValueError("Legacy external VMM buffers were replaced by SymmetricWeightArena")
            integer("symmetric_weight_layers", symmetric_weight_layers, 0, 1024)
            integer("_symmetric_weight_layer_bytes", _symmetric_weight_layer_bytes, 0, (1 << 62) - 1)
            if symmetric_weight_layers and not bf16_training:
                raise ValueError("symmetric_weight_layers requires BF16 training SymmBuffer")
            if udma_stages:
                if not bf16:
                    raise ValueError("UDMA stage mask requires BF16")
                if not bf16_training and (udma_stages & ~3):
                    raise ValueError("Backward UDMA stages require BF16 training")
                get_qps = getattr(_extension(), "training_udma_qps", None)
                if get_qps is None:
                    raise ValueError("UDMA requires a wheel built with DEEPEP_MEGAMOE_UDMA=ON")
                token_qps = int(get_qps())
                udma_qps = token_qps
                if _reserve_replica_weight_qps and bf16_training and udma_stages & 1:
                    # Ascend950 SDK ACLSHMEM_MAX_QP_NUM. Preserve every token QP.
                    udma_qps = max(token_qps, min(2 * token_qps, 56))
            udma_sparse_lanes = _resolve_megamoe_udma_sparse_lanes(udma_qps, token_qps, world_size=size) if bf16_training else 0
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
            route_weight_before_gmm2,
            gmm1_save_type,
            max_recv_tokens,
            debug_collectives,
            save_dispatched_x,
            redispatch_x,
            _extra_symmetric_bytes,
            udma_stages,
            udma_qps,
        )
        if udma_sparse_lanes:
            config += (udma_sparse_lanes,)
        if symmetric_weight_layers:
            layer_bytes = _symmetric_weight_layer_bytes or (
                ((6 * (num_experts // size) * hidden * intermediate_hidden + 511) // 512) * 512
            )
            config += (symmetric_weight_layers, layer_bytes)
        else:
            layer_bytes = 0
        collective_check(group, "configuration", error, config)
        ext = _extension()
        if bf16:
            if need_grad:
                _check_build_mode(True, False)
            capacity = _bf16_buffer_size(ext, num_max_tokens_per_rank, hidden, intermediate_hidden, num_topk,
                                         size, num_experts // size, max_recv_tokens, route_weight_before_gmm2)
        else:
            if not getattr(ext, "quantized_enabled", True):
                raise RuntimeError("Install a wheel built with DEEPEP_BUILD_MEGAMOE=ON")
            capacity = int(ext.buffer_size(size, num_experts // size, num_max_tokens_per_rank, num_topk, hidden))
        # Balanced BF16 owns an explicitly disjoint suffix. Keep the original
        # payload extent for its offset, and preserve Runtime's 2-MiB alignment.
        self._base_symmetric_bytes = capacity
        if _extra_symmetric_bytes:
            alignment = 2 << 20
            capacity = (capacity + _extra_symmetric_bytes + alignment - 1) // alignment * alignment
        self._lock = threading.Lock()
        self._device = torch.device(f"npu:{npu_api().current_device()}")
        self._plan = self._plan_bs = None
        self.group, self.num_experts = group, num_experts
        self.num_max_tokens_per_rank, self.num_topk = num_max_tokens_per_rank, num_topk
        self.hidden, self.intermediate_hidden = hidden, intermediate_hidden
        self.num_shared_experts, self.mma_type = num_shared_experts, mma_type
        self.ranks_per_node = ranks_per_node
        self._udma_stages = udma_stages
        self._udma_qps = udma_qps
        self._udma_sparse_lanes = udma_sparse_lanes
        self._launch_udma_stages = _encode_udma_stages_with_sparse(udma_stages, udma_sparse_lanes)
        self._replica_weight_udma = udma_qps > token_qps
        self.redispatch_x = redispatch_x
        self.shared_gmm1_save_type = shared_gmm1_save_type
        self.save_dispatched_x = save_dispatched_x and not redispatch_x
        self.dispatch_rebuilder = None
        self.need_grad, self.gmm1_save_type = need_grad, gmm1_save_type
        self.route_weight_before_gmm2 = route_weight_before_gmm2
        self.max_recv_tokens = max_recv_tokens
        self._plan_key = None
        self.x = self.x_sf = self.topk_idx = self.topk_weights = None
        self._symmetric_weight_layers = symmetric_weight_layers
        self._symmetric_weight_layer_bytes = layer_bytes
        self._symmetric_weight_arena = None
        self._symmetric_weight_range = None
        error = None
        try:
            self.allocate_inputs()
            if symmetric_weight_layers:
                physical_device = _physical_device_id(self._device.index, os.environ.get("ASCEND_RT_VISIBLE_DEVICES", ""))
                self._symmetric_weight_arena = require_native("MegaMoE")._SymmetricWeightArena(
                    symmetric_weight_layers * layer_bytes, physical_device
                )
        except Exception as failure:
            error = str(failure)
        # 输入分配失败先通知所有 rank，再进入 SHMEM，避免其他 rank 已在建链等待。
        collective_check(group, "input allocation", error)
        self._runtime = _MegaRuntime(
            group,
            capacity,
            timeout,
            bf16=bf16,
            bf16_training=bf16 and need_grad,
            udma_qps=udma_qps,
            udma_sparse_lanes=udma_sparse_lanes,
            ranks_per_node=ranks_per_node,
            udma_token_qps=token_qps,
            weight_arena=self._symmetric_weight_arena,
            debug_collectives=debug_collectives,
        )
        if self._symmetric_weight_arena is not None:
            arena = self._symmetric_weight_arena
            self._symmetric_weight_range = (arena.local_address(0, 1), arena.symmetric_address(0, 1), arena.size)
        if bf16:
            self._runtime.barrier()

    @wraps(__init__)
    def __new__(cls, *args, **kwargs):
        if cls is SymmBuffer:
            mma_type = args[7] if len(args) > 7 else kwargs.get("mma_type", "fp8xfp4")
            flexbal = kwargs.get("flexbal", False)
            if type(flexbal) is not bool:
                raise TypeError("flexbal must be bool")
            if mma_type == "fp8xfp8":
                if kwargs.get("need_grad", False) is False:
                    _check_build_mode(False, False)
                from ._w8a8_api import W8A8Buffer

                return object.__new__(W8A8Buffer)
            if mma_type == "bf16xbf16" and flexbal:
                from .balancing import BalancedBF16Buffer

                return object.__new__(BalancedBF16Buffer)
            if flexbal:
                raise ValueError("flexbal=True is only supported for bf16xbf16 and fp8xfp8")
        return object.__new__(cls)

    def _symmetric_weight_addresses(self, planes):
        sym_range = getattr(self, "_symmetric_weight_range", None)
        if sym_range is None:
            return ()
        local, symmetric, size = sym_range
        offsets = tuple(plane.data_ptr() - local for plane in planes)
        registered = tuple(0 <= offset <= size - plane.nbytes for offset, plane in zip(offsets, planes))
        if all(registered):
            return tuple(symmetric + offset for offset in offsets)
        if any(registered):
            raise ValueError("All weight planes must belong to the same SymmetricWeightArena")
        return ()

    def _bf16_symmetric_slot_views(self, slot: int, home: int, ffn: int, hidden: int):
        import torch

        if self._symmetric_weight_arena is None or type(slot) is not int or not 0 <= slot < self._symmetric_weight_layers:
            raise ValueError("Select a registered symmetric weight layer slot")
        arena = self._symmetric_weight_arena
        keepalive = arena.keepalive()
        view = _extension()._symmetric_weight_view
        w1_bytes = home * 2 * ffn * hidden * 2
        w2_bytes = home * hidden * ffn * 2
        base = slot * self._symmetric_weight_layer_bytes
        if w1_bytes + w2_bytes > self._symmetric_weight_layer_bytes:
            raise ValueError("BF16 weights exceed the registered symmetric layer slot")
        w1 = view(self.x, arena.local_address(base, w1_bytes), (home, 2 * ffn, hidden), torch.bfloat16, keepalive)
        w2 = view(self.x, arena.local_address(base + w1_bytes, w2_bytes), (home, hidden, ffn), torch.bfloat16, keepalive)
        return w1, w2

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

    def _prepare(self, bs, limit=0.0, save_type=None):
        integer("BS", bs, 1, self.num_max_tokens_per_rank)
        if self.mma_type == "bf16xbf16":
            from ._bf16 import prepare_plan, validate_buffer_inputs

            validate_buffer_inputs(self, bs)
            return prepare_plan(self, bs, limit, save_type)
        if self._plan_bs == bs:
            return
        # 只保留当前 BS 的计划，不让不同 BS 的最坏容量 workspace 累积占满 HBM。
        self._plan = self._plan_bs = None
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
            self.num_shared_experts,
            self.ranks_per_node,
            ext.ffts_config(),
            address,
            runtime.native.capacity,
        )
        self._plan_bs = bs

    def prepare(self, bs: int) -> SymmBuffer:
        """Collectively prepare/reuse one BS before timing; all ranks must call together."""
        self._reject_frozen()
        api = self._buffer_api
        variable = self._w8a8_buffer and self.variable_token_counts
        error = None
        with self._lock:
            try:
                self._runtime.ensure_alive()
                api.integer("BS", bs, 1, self.num_max_tokens_per_rank)
            except Exception as failure:
                error = str(failure)
            api.collective_check(self.group, "prepare", error, None if variable else bs)
            try:
                runtime = self._runtime
                if self.mma_type == "bf16xbf16" or self._w8a8_training:
                    if self._w8a8_buffer:
                        runtime.use_caller_stream()
                    else:
                        runtime.use_bf16_caller_stream()
                    self._prepare(bs)
                else:
                    runtime.stream.wait_stream(api.npu_api().current_stream(runtime.device))
                    with api.npu_api().stream(runtime.stream):
                        self._prepare(bs)
            except Exception as failure:
                error = str(failure)
            stage = "prepare complete" if variable else f"prepare BS={bs}"
            api.collective_check(self.group, stage, error)
        return self

    @property
    def workspace_bytes(self) -> int:
        """Prepared local scratch only; excludes symmetric heap, inputs and weights."""
        return self._plan.workspace_bytes if self._plan is not None else 0

    @property
    def symmetric_buffer_bytes(self) -> int:
        return self._runtime.native.capacity

    @property
    def timer_enabled(self) -> bool:
        return bool(self._buffer_api._extension().timer_enabled and self.mma_type == "fp8xfp4")

    def allocate_timer(self) -> Tensor:
        """Fresh zeroed device trace; pass only to a separate diagnostic invocation."""
        import torch

        self._runtime.ensure_alive()
        if not self.timer_enabled:
            raise RuntimeError("W4A8 timer requires DEEPEP_MEGAMOE_TIMER=ON")
        return torch.zeros(self._buffer_api._extension().timer_numel, dtype=torch.int64, device=self._device)

    def validate_inputs(self, bs: int, *, x: Tensor | None = None) -> None:
        """Collective, synchronizing routing scan. Run after filling inputs, outside timing."""
        self._reject_frozen()
        api = self._buffer_api
        if self.mma_type == "bf16xbf16":
            error = None
            try:
                from ._bf16 import validate_buffer_inputs

                self._runtime.ensure_alive()
                api.integer("BS", bs, 1, self.num_max_tokens_per_rank)
                if x is not None:
                    raise ValueError("Assign the original BF16 input to sym_buffer.x")
                validate_buffer_inputs(self, bs)
                api.check_routing(
                    self.topk_idx[:bs].cpu().tolist(),
                    self.topk_weights[:bs].cpu().tolist(),
                    self.num_experts,
                    self.num_topk,
                    allow_invalid=not self._w8a8_buffer,
                )
            except Exception as failure:
                error = str(failure)
            api.collective_check(self.group, "input preflight", error, bs)
            return
        error = None
        try:
            import torch

            self._runtime.ensure_alive()
            api.integer("BS", bs, 1, self.num_max_tokens_per_rank)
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
            api.check_routing(
                self.topk_idx[:bs].cpu().tolist(),
                self.topk_weights[:bs].cpu().tolist(),
                self.num_experts,
                self.num_topk,
                allow_invalid=self._w8a8_buffer and self.variable_token_counts,
            )
        except Exception as failure:
            error = str(failure)
        agreed_bs = None if self._w8a8_buffer and self.variable_token_counts else bs
        api.collective_check(self.group, "input preflight", error, (agreed_bs, x is not None))

    def _check_ready(self):
        self._runtime.ensure_alive()

    @property
    def instance_id(self):
        return self._runtime.native.instance_id

    def freeze_submissions(self):
        """Signal STOP without waiting for a thread executing a device operation."""
        self._runtime._submissions_frozen = True

    def _reject_frozen(self):
        # Never turn a stale reference into an unmatched collective on the restored group.
        if getattr(self._runtime, "_submissions_frozen", False):
            self._runtime.ensure_alive()

    def abort_local(self):
        """Retire this buffer after all peers have stopped device work. Never call on a live EP group."""
        self.freeze_submissions()
        if not self._lock.acquire(blocking=False):
            raise RuntimeError("MegaMoE submission still in progress during local abort")
        try:
            self._runtime.abort_local()
            self._release_local()
        finally:
            self._lock.release()

    def _release_local(self):
        self._plan = self._plan_bs = self._plan_key = None
        if hasattr(self, "_w8a8_backward_plan"):
            self._w8a8_backward_plan = None
        graph_plans = getattr(self, "_graph_plans", None)
        if graph_plans is not None:
            graph_plans.clear()
        self._symmetric_weight_arena = self._symmetric_weight_range = None
        if hasattr(self, "_runtime") and hasattr(self._runtime, "_weight_arena"):
            self._runtime._weight_arena = None
        self.x = self.x_sf = self.topk_idx = self.topk_weights = None

    def destroy(self):
        with self._lock:
            self._runtime.close()
            self._release_local()

    def __del__(self):
        self._buffer_api.warn_unclosed(self)


def _interleave_gate_up_128(tensor):
    """Permute the N axis of raw [E, 2I, ...] storage without numeric conversion."""
    experts, columns, *tail = tensor.shape
    return (
        tensor.reshape((experts, 2, columns // 256, 128, *tail))
        .transpose(1, 2)
        .contiguous()
        .reshape((experts, columns, *tail))
    )


class _RoutedWeightPair(tuple):
    """Tuple-compatible immutable prepared weights; both layouts are built off the hot path."""

    def __new__(cls, fused, planar):
        value = super().__new__(cls, fused)
        value._planar = planar
        value._versions = tuple(t._version for t in (*fused, *planar))
        return value

    def select(self, fused):
        if tuple(t._version for t in (*self, *self._planar)) != self._versions:
            raise ValueError("Prepared GMM1 weights/scales were modified in-place; transform raw ND weights again")
        return tuple(self) if fused else self._planar


def transform_weights_for_mega_moe(
    l1_weights: WeightPair,
    l2_weights: WeightPair,
    activation: str = "swiglu",
    *,
    shared: bool = False,
    keep_planar: bool = True,
    layout: str = "auto",
    legacy_batch_size: int = 256,
) -> tuple[WeightPair, WeightPair]:
    """Convert raw Ascend packed weights to NZ once, without quantizing again.

    Raw inputs use [gate | up]. Routed FP4 GMM1 prepares both planar Prefill and
    [gate128, up128] Decode layouts. Keep the returned l1 pair intact and immutable;
    the API selects its layout by actual BS without a timed conversion. Pass shared=True for
    shared experts, whose GMM1 remains planar. FP8 and GMM2 keep their layout.
    For routed FP8 either canonical or Megatron ND storage is accepted. In
    both cases scales follow [E,N,K/64,2]. The original layout options are
    accepted for W8 callers but never reorder their FP8 weights.
    This is not the CUDA UTCCP transform. Old prepared FP4 routed weights must
    be regenerated from raw ND inputs; do not transform prepared NZ twice.
    """
    import torch
    import torch_npu

    if activation != "swiglu":
        raise NotImplementedError("Only SwiGLU is supported")
    if layout not in ("auto", "tiled", "legacy") or type(keep_planar) is not bool:
        raise ValueError("layout must be auto, tiled or legacy and keep_planar must be bool")
    integer("legacy_batch_size", legacy_batch_size, 1, 65536)
    w1, w2 = _pair(l1_weights, "l1_weights")[0], _pair(l2_weights, "l2_weights")[0]
    fp8 = all(w.ndim == 3 and w.dtype == torch.float8_e4m3fn for w in (w1, w2))
    # W1 can be square (200B). Use W2 to identify the alternate K axis.
    # Independently prepared projections still use their original K-last layout.
    row_major = (not shared and fp8 and w1.shape[2] % 2 == 0
                 and tuple(w2.shape) == (w1.shape[0], w1.shape[2] // 2, w1.shape[1]))
    if layout == "tiled" and (shared or not fp8 or any(w.shape[1] % 256 for w in (w1, w2))):
        raise ValueError("Tiled layout requires routed FP8 weights with N divisible by 256")
    if not fp8 and (layout != "auto" or not keep_planar or legacy_batch_size != 256):
        raise ValueError("The FP4 path always prepares both layouts; use the default layout options")
    transformed = []
    for name, value in (("l1_weights", l1_weights), ("l2_weights", l2_weights)):
        weight, scale = _pair(value, name)
        if weight.device.type != "npu" or scale.device != weight.device:
            raise ValueError("Move weights and scales to the same NPU before preparing")
        if weight.ndim != 3:
            raise ValueError(f"{name}: weights must be [E,N,K] or packed [E,N,K/2]")
        if weight.dtype in {torch.int8, torch.uint8} and torch_npu.get_npu_format(weight) in (29, 50):
            raise ValueError(f"{name}: prepare from raw ND weights, not already converted NZ weights")
        if weight.dtype == torch.int8:
            weight = weight.view(torch.uint8)  # 重解释 FP4 的位模式，不能做数值类型转换。
        if weight.dtype not in {torch.uint8, torch.float8_e4m3fn}:
            raise TypeError("Weights must be packed FP4 int8/uint8 or FP8 E4M3")
        if row_major:
            experts, k, n = weight.shape
        else:
            experts, n, width = weight.shape
            k = width * (2 if weight.dtype == torch.uint8 else 1)
        expected = (experts, n, k // 64, 2)
        if k % 64:
            raise ValueError(f"{name}: K must be divisible by 64")
        if scale.dtype == torch.int32 and tuple(scale.shape) == (experts, n, k // 128) and k % 128 == 0:
            # 仅接受逻辑行优先、尚未做 CUDA UTCCP 重排的 packed E8M0。
            scale = scale.contiguous().view(torch.uint8).view(torch.float8_e8m0fnu).reshape(expected)
        if scale.dtype != torch.float8_e8m0fnu or tuple(scale.shape) != expected:
            raise ValueError(f"{name}: expected E8M0 scales {expected} or raw packed int32 [E,N,K/128]")
        scale = scale.contiguous()
        if weight.dtype == torch.uint8:
            if name == "l1_weights" and not shared:
                if weight.shape[1] % 256:
                    raise ValueError("Routed FP4 GMM1 requires gate/up widths divisible by 128")
                # 两种布局一次准备；独立存储并启用版本计数，禁止原地修改后两份权重失配。
                with torch.inference_mode(False):
                    planar_weight = torch_npu.npu_format_cast(
                        weight, 29, customize_dtype=torch.float8_e4m3fn, input_dtype=torch_npu.float4_e2m1fn_x2
                    )
                    planar_scale = scale.view(torch.uint8).clone().view(torch.float8_e8m0fnu)
                    weight = _interleave_gate_up_128(weight)
                    scale = _interleave_gate_up_128(scale.view(torch.uint8)).view(torch.float8_e8m0fnu)
                    weight = torch_npu.npu_format_cast(
                        weight, 29, customize_dtype=torch.float8_e4m3fn, input_dtype=torch_npu.float4_e2m1fn_x2
                    )
                    _check_fp4_weight_format(planar_weight, name)
                    _check_fp4_weight_format(weight, name)
                    transformed.append(_RoutedWeightPair((weight, scale), (planar_weight, planar_scale)))
                continue
            # uint8 只是两个 FP4 的存储载体；FP8 布局参数不能代替输入的 FP4 类型声明。
            weight = torch_npu.npu_format_cast(
                weight,
                29,
                customize_dtype=torch.float8_e4m3fn,
                input_dtype=torch_npu.float4_e2m1fn_x2,
            )
            _check_fp4_weight_format(weight, name)
        transformed.append((weight, scale))
    return tuple(transformed)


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
    Routed work uses the prefill scheduler; W4 shared strategy switches at B=256.
    BF16 accepts explicit inputs and returns (y, counts), including fused shared training.
    W8A8 training uses the plan selected when creating the buffer.
    """
    if getattr(sym_buffer, "mma_type", None) == "bf16xbf16":
        import torch

        if timer is not None or weight_grad_dtype not in (None, torch.bfloat16):
            raise ValueError("Use BF16 timer capture and BF16 weight gradients")
        if getattr(sym_buffer, "flexbal", False):
            from .balancing import fast_bf16_mega_moe

            y = fast_bf16_mega_moe(
                x, topk_idx, topk_weights, l1_weights, l2_weights, sym_buffer,
                shared_l1_weights=shared_l1_weights, shared_l2_weights=shared_l2_weights,
                activation_clamp=activation_clamp, out=out,
                weight_grad_dtype=weight_grad_dtype, weight_grad_out=weight_grad_out,
                shared_x=shared_x, shared_out=shared_out,
            )
            return y if shared_x is not None or shared_out is not None else (y, sym_buffer.last_counts)
        from ._bf16 import run

        y = torch.empty_like(x) if out is None else out
        counts = run(
            y, l1_weights, l2_weights, sym_buffer, shared_l1_weights, shared_l2_weights,
            None, "swiglu", activation_clamp, True,
            weight_grad_dtype=weight_grad_dtype, weight_grad_out=weight_grad_out,
            shared_x=shared_x, shared_out=shared_out, inputs=(x, topk_idx, topk_weights),
        )
        return counts if shared_x is not None or shared_out is not None else (y, counts)
    training = getattr(sym_buffer, "_training_api", None)
    if training is not None:
        return training.mega_moe(
            x, topk_idx, topk_weights, l1_weights, l2_weights, sym_buffer,
            shared_l1_weights=shared_l1_weights, shared_l2_weights=shared_l2_weights,
            out=out, timer=timer, activation_clamp=activation_clamp,
            weight_grad_dtype=weight_grad_dtype, weight_grad_out=weight_grad_out,
            shared_x=shared_x, shared_out=shared_out,
        )
    if weight_grad_dtype is not None or weight_grad_out is not None:
        raise ValueError("Training arguments require W8A8 training")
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
        shared_x=shared_x,
        shared_out=shared_out,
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
    shared_x=None,
    shared_out=None,
):
    import torch

    if not isinstance(sym_buffer, SymmBuffer):
        raise TypeError("sym_buffer must be this installation's MegaMoE SymmBuffer")
    w8 = sym_buffer.mma_type == "fp8xfp8"
    if activation_clamp is not None:
        if not w8:
            raise ValueError("Training arguments require W8A8 training")
        if (isinstance(activation_clamp, bool) or not isinstance(activation_clamp, numbers.Real)
                or not math.isfinite(activation_clamp) or not 0 < activation_clamp <= 3.4028234663852886e38):
            raise ValueError("activation_clamp must be None or finite positive FP32")
        activation_clamp = float(activation_clamp)
    data, scales = _pair(x, "x") if isinstance(x, tuple) else (x, None)
    w1, s1 = _pair(l1_weights, "l1_weights")
    w2, s2 = _pair(l2_weights, "l2_weights")
    shared = (None, None, None, None)
    if (shared_l1_weights is None) != (shared_l2_weights is None):
        raise ValueError("Supply both shared weight pairs, or neither")
    b = sym_buffer
    if data.ndim != 2 or not 0 < data.shape[0] <= b.num_max_tokens_per_rank or data.shape[1] != b.hidden:
        raise ValueError("x must be nonempty [BS,H] within the buffer capacity")
    if data.device != b._device:
        raise ValueError("x must be on the buffer's creating device")
    expected = (b.num_experts // b.group.size(), b.intermediate_hidden * 2)
    if w8:
        _routed_weight_layout(w1, w2, (expected[0], b.hidden, b.intermediate_hidden))
    if (not w8 and tuple(w1.shape[:2]) != expected) or tuple(topk_idx.shape) != (data.shape[0], b.num_topk):
        raise ValueError("Weight/routing shapes do not match the buffer configuration")
    planes = mx_input = separate_io = ()
    if w8 and shared_l1_weights is not None:
        from ._shared_inference import prepare

        shared, planes, mx_input, separate_io = prepare(
            b, data, scales, shared_l1_weights, shared_l2_weights, shared_x, shared_out,
            (out, cumulative_stats, data, scales, topk_idx, topk_weights, w1, w2, s1, s2, timer),
        )
    else:
        if shared_x is not None or shared_out is not None:
            raise ValueError("Separate outputs require W8A8 shared weights")
        if shared_l1_weights is not None:
            sw1, ss1 = _pair(shared_l1_weights, "shared_l1_weights")
            sw2, ss2 = _pair(shared_l2_weights, "shared_l2_weights")
            shared = (sw1, sw2, ss1, ss2)
        if (shared[0].shape[0] if shared[0] is not None else 0) != b.num_shared_experts:
            raise ValueError("Shared expert count does not match the buffer configuration")
    expected_dtype = torch.uint8 if b.mma_type == "fp8xfp4" else torch.float8_e4m3fn
    if w1.dtype != expected_dtype:
        raise TypeError("Weight dtype differs from buffer mma_type")
    prepared_inputs = ()
    if w1.dtype == torch.uint8:
        fused = data.shape[0] <= _extension().small_batch_max_tokens
        if isinstance(l1_weights, _RoutedWeightPair):
            prepared_inputs = (*l1_weights, *l1_weights._planar)
            w1, s1 = l1_weights.select(fused)
        elif not fused:
            raise ValueError(
                "Prefill requires both prepared GMM1 layouts; call transform_weights_for_mega_moe "
                "on raw ND weights and keep its returned l1 pair intact"
            )
    if any(t is not None and t.requires_grad for t in (data, scales, topk_weights, w1, s1, w2, s2, out, *shared)):
        raise NotImplementedError("MegaMoE Beta is inference-only")
    if out is not None and any(
        out.untyped_storage().data_ptr() == tensor.untyped_storage().data_ptr()
        for tensor in (data, scales, topk_idx, topk_weights, w1, w2, s1, s2, timer, *shared, *prepared_inputs)
        if tensor is not None
    ):
        raise ValueError("out must not overlap any input or timer storage")
    if topk_idx.dtype != torch.int32:
        raise TypeError("topk_idx must be int32; convert explicitly before timing")
    if w1.dtype == torch.uint8:
        for name, weight in (
            ("l1_weights", w1),
            ("l2_weights", w2),
            ("shared_l1_weights", shared[0]),
            ("shared_l2_weights", shared[1]),
        ):
            if weight is not None:
                _check_fp4_weight_format(weight, name)
    if cumulative_stats is not None:
        stats = cumulative_stats
        if (
            stats.dtype != torch.int32
            or tuple(stats.shape) != (b.num_experts // b.group.size(),)
            or stats.device != b._device
            or not stats.is_contiguous()
        ):
            raise ValueError("Cumulative stats must be contiguous local-expert int32 on the buffer device")
        if any(
            stats.untyped_storage().data_ptr() == t.untyped_storage().data_ptr()
            for t in (data, scales, topk_idx, topk_weights, w1, w2, s1, s2, out, timer, *shared, *prepared_inputs)
            if t is not None
        ):
            raise ValueError("Cumulative stats must not alias inputs, output or timer")
    runtime = b._runtime
    with b._lock:
        runtime.ensure_alive()
        caller = npu_api().current_stream(runtime.device)
        capturing = w8 and b._stream_is_capturing()
        runtime.stream.wait_stream(caller)
        # 同一 owner 的调用串行进入专属流，禁止不同流覆盖仍在使用的对称空间。
        with npu_api().stream(runtime.stream):
            native_args = ()
            if w8:
                b._prepare(data.shape[0], capturing=capturing)
                shared_mx = ()
                if shared[0] is not None and b.shared_precision == "mxfp8":
                    from ._w8a8 import _shared_operand

                    # Only a routed BF16 input is quantized by the inline dispatch stage.
                    if separate_io and not mx_input:
                        mx_input = _shared_operand(separate_io[0])
                    if not planes:
                        planes = (*_shared_operand(shared[0]), *_shared_operand(shared[1]))
                    shared_mx = (*mx_input, *planes)
                native_args = (False, activation_clamp, shared_mx, b._udma_stages, *separate_io)
            else:
                b._prepare(data.shape[0])
            result = b._plan.forward(data, scales, topk_idx, topk_weights, w1, w2, s1, s2, timer, *shared, out, *native_args)
            if cumulative_stats is not None:
                cumulative_stats.add_(result[1])
                cumulative_stats.record_stream(runtime.stream)
        if capturing:
            b._plan.disable_compute_replay()
        caller.wait_stream(runtime.stream)
        for tensor in result:
            tensor.record_stream(caller)
        if separate_io:
            # A supplied output may have been allocated on a third stream.
            separate_io[1].record_stream(caller)
            return result[0], separate_io[1]
        return result


def prepare_shared_w8a8_weights(*args, **kwargs):
    """Expose shared MXFP8 planes to W8A8 training without repacking W1 dgrad."""
    from ._w8a8_api import prepare_shared_w8a8_weights as prepare

    return prepare(*args, **kwargs)


def prepare_w8a8_weights(*args, **kwargs):
    """Prepare local weights or register them with the selected training buffer."""
    from ._w8a8_api import prepare_w8a8_weights as prepare

    return prepare(*args, **kwargs)


def register_w8a8_weights(*args, **kwargs):
    from ._w8a8_api import register_w8a8_weights as register

    return register(*args, **kwargs)


def prepare_quantized_w8a8_weights(*args, **kwargs):
    from ._w8a8_api import prepare_quantized_w8a8_weights as prepare

    return prepare(*args, **kwargs)


def fp8_fp4_mega_moe(
    y: Tensor,
    l1_weights: WeightPair,
    l2_weights: WeightPair,
    sym_buffer: SymmBuffer,
    shared_l1_weights: WeightPair | None = None,
    shared_l2_weights: WeightPair | None = None,
    cumulative_local_expert_recv_stats: Tensor | None = None,
    recipe: tuple[int, int, int] = (1, 1, 32),
    activation: str = "swiglu",
    activation_clamp: float | None = None,
    fast_math: bool = True,
    *,
    x: Tensor | None = None,
    timer: Tensor | None = None,
    prepared_weights=None,
    prepared_shared_weights=None,
    backward_weights_provider=None,
    weight_grad_dtype=None,
    weight_grad_out=None,
    shared_x=None,
    shared_out=None,
) -> None:
    """Write BF16 y in place and accumulate stats if supplied.

    Separate W8A8 outputs return (y, shared_out). Otherwise return None.

    Positional parameters follow DeepGEMM. Ascend-only keyword extensions:
    x can be BF16 [BS,H] or an explicit W8A8 (E4M3, E8M0) pair;
    timer is a fresh buffer.allocate_timer() for a separate diagnostic call.
    Routed weights are applied after GMM2; see README numerical compatibility.
    """
    training = getattr(sym_buffer, "_training_api", None)
    if training is not None:
        return training.fp8_fp4_mega_moe(
            y, l1_weights, l2_weights, sym_buffer, shared_l1_weights, shared_l2_weights,
            cumulative_local_expert_recv_stats, recipe, activation, activation_clamp, fast_math,
            x=x, timer=timer, prepared_weights=prepared_weights, prepared_shared_weights=prepared_shared_weights,
            backward_weights_provider=backward_weights_provider, weight_grad_dtype=weight_grad_dtype,
            weight_grad_out=weight_grad_out, shared_x=shared_x, shared_out=shared_out,
        )
    if any(value is not None for value in (
        prepared_weights, prepared_shared_weights, backward_weights_provider, weight_grad_dtype, weight_grad_out
    )):
        raise ValueError("Training arguments require W8A8 training")
    if recipe != (1, 1, 32) or activation != "swiglu" or fast_math is not True:
        raise NotImplementedError("Beta supports recipe=(1,1,32), SwiGLU and default math only")
    if not isinstance(sym_buffer, SymmBuffer):
        raise TypeError("sym_buffer must be this installation's MegaMoE SymmBuffer")
    if activation_clamp is not None and sym_buffer.mma_type != "fp8xfp8":
        raise NotImplementedError("activation_clamp in inference is only supported for fp8xfp8")
    import torch

    sym_buffer._runtime.ensure_alive()
    if y.ndim != 2 or y.dtype != torch.bfloat16:
        raise ValueError("y must be BF16 [BS,H]")
    bs = y.shape[0]
    if x is None and sym_buffer.mma_type == "fp8xfp8" and shared_l1_weights is not None and shared_x is None:
        raise ValueError("Pass original BF16 x or an explicit MXFP8 input for shared experts")
    if isinstance(x, tuple) and sym_buffer.mma_type == "fp8xfp8":
        if tuple(_pair(x, "x")[0].shape) != (bs, sym_buffer.hidden):
            raise ValueError("Expected MXFP8 x [BS,H]")
    elif x is not None and (x.dtype != torch.bfloat16 or tuple(x.shape) != (bs, sym_buffer.hidden)):
        raise ValueError("x override must be BF16 [BS,H]; omit x for buffered FP8 input")
    result = _run(
        (sym_buffer.x[:bs], sym_buffer.x_sf[:bs]) if x is None else x,
        sym_buffer.topk_idx[:bs],
        sym_buffer.topk_weights[:bs],
        l1_weights,
        l2_weights,
        sym_buffer,
        shared_l1_weights=shared_l1_weights,
        shared_l2_weights=shared_l2_weights,
        out=y,
        timer=timer,
        cumulative_stats=cumulative_local_expert_recv_stats,
        activation_clamp=activation_clamp,
        shared_x=shared_x,
        shared_out=shared_out,
    )
    if shared_x is not None or shared_out is not None:
        return result


def bf16_mega_moe(
    y,
    l1_weights,
    l2_weights,
    sym_buffer,
    shared_l1_weights=None,
    shared_l2_weights=None,
    cumulative_local_expert_recv_stats=None,
    activation="swiglu",
    activation_clamp=None,
    fast_math=True,
    *,
    weight_grad_dtype=None,
    weight_grad_out=None,
    shared_x=None,
    shared_out=None,
    plan=None,
    peer_home_weights=None,
    backward_weights_provider=None,
    weight_version=None,
    weight_layout="canonical",
):
    """Write BF16 y in place; dispatches both Native (flexbal=False) and FlexBal (flexbal=True) BF16."""
    if getattr(sym_buffer, "flexbal", False):
        if activation != "swiglu" or fast_math is not True:
            raise NotImplementedError("BF16 supports SwiGLU and the default math configuration")
        from .balancing import balanced_bf16_mega_moe

        result = balanced_bf16_mega_moe(
            y, l1_weights, l2_weights, sym_buffer,
            plan=plan, activation_clamp=activation_clamp,
            shared_l1_weights=shared_l1_weights, shared_l2_weights=shared_l2_weights,
            peer_home_weights=peer_home_weights,
            weight_grad_dtype=weight_grad_dtype, weight_grad_out=weight_grad_out,
            shared_x=shared_x, shared_out=shared_out,
            backward_weights_provider=backward_weights_provider,
            weight_version=weight_version, weight_layout=weight_layout,
        )
        if cumulative_local_expert_recv_stats is not None and sym_buffer.last_counts is not None:
            cumulative_local_expert_recv_stats.add_(sym_buffer.last_counts)
        if shared_x is not None or shared_out is not None:
            return result
        return None
    from ._bf16 import run

    result = run(
        y,
        l1_weights,
        l2_weights,
        sym_buffer,
        shared_l1_weights,
        shared_l2_weights,
        cumulative_local_expert_recv_stats,
        activation,
        activation_clamp,
        fast_math,
        weight_grad_dtype=weight_grad_dtype,
        weight_grad_out=weight_grad_out, shared_x=shared_x, shared_out=shared_out,
    )
    if shared_x is not None or shared_out is not None:
        return result
