# Copyright (c) 2026, Lu Lu
# Modified by xixing 2026

"""Autograd and per-call state for the W8A8 training path."""

from typing import NamedTuple

import torch


class PreparedW8A8Weight(NamedTuple):
    # A framework providing weights per phase can omit the unused direction.
    forward_pair: tuple[torch.Tensor, torch.Tensor] | None
    dgrad_pair: tuple[torch.Tensor, torch.Tensor] | None
    stream: torch.Stream
    ready: torch.Event
    # Raw routed [E,K,N] with [E,K/64,N,2] scales. Its shape alone looks like dgrad.
    forward_row_major: bool = False

    @classmethod
    @torch.no_grad()
    def from_block_mx(cls, data, scale):
        """Pack one contiguous 32x32 block-quantized matrix on the producer stream.

        The supplied pair can be in either storage order. Build its other
        direction once, without requantizing. Never use this for 1D scales.
        """
        if data.ndim != 3:
            raise ValueError("Expected [E,N,K] block-quantized values")
        e, n, k = data.shape
        if (
            min(e, n, k) <= 0 or n % 64 or k % 64 or scale.shape != (e, n, k // 64, 2)
            or data.dtype != torch.float8_e4m3fn or scale.dtype != torch.float8_e8m0fnu
            or scale.device != data.device or not data.is_contiguous() or not scale.is_contiguous()
        ):
            raise ValueError("Expected contiguous E4M3 values and 32x32 E8M0 block scales [E,N,K/64,2]")
        stream = torch.npu.current_stream(data.device)
        # The same scale is repeated for all 32 rows of a block. Transpose
        # the block grid, then expand along the new row dimension.
        grid = scale.view(torch.uint8).view(e, n // 32, 32, k // 32)[:, :, 0, :]
        expanded = grid.transpose(1, 2).unsqueeze(2).expand(-1, -1, 32, -1)
        scale_t = expanded.contiguous().view(e, k, n // 64, 2).view(scale.dtype)
        data_t = data.view(torch.uint8).transpose(1, 2).contiguous().view(data.dtype)
        return cls((data, scale), (data_t, scale_t), stream, stream.record_event())


class PreparedSharedW8A8Weights(NamedTuple):
    forward: tuple[torch.Tensor, ...]
    dgrad: tuple[torch.Tensor, ...]
    stream: torch.Stream
    ready: torch.Event
