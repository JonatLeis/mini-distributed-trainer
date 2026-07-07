"""One softmax path for everyone.

Both the stage-1 baseline and the stage-3 TP attention call this, so they
either both hit the custom kernel or both fall back to F.softmax. That's what
makes the TP correctness test kernel-vs-kernel instead of apples-vs-oranges.
Kernel is JIT-built once on import (see core/cuda_ext.py).
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

from .cuda_ext import try_load_ext

_ext     = try_load_ext()
_HAS_EXT = _ext is not None


class _FusedSoftmaxFn(torch.autograd.Function):
    """Autograd bridge to the CUDA kernel (fwd + analytic bwd)."""

    @staticmethod
    def forward(ctx, x: torch.Tensor) -> torch.Tensor:
        out = _ext.fused_softmax_forward(x)
        ctx.save_for_backward(out)
        return out

    @staticmethod
    def backward(ctx, grad: torch.Tensor) -> torch.Tensor:
        (out,) = ctx.saved_tensors
        return _ext.fused_softmax_backward(out, grad.contiguous())


def fused_softmax(x: torch.Tensor) -> torch.Tensor:
    """Last-dim softmax via the CUDA kernel; falls back to F.softmax unless the
    tensor is float32-on-CUDA (the only case the kernel handles)."""
    if _HAS_EXT and x.is_cuda and x.dtype == torch.float32:
        shape = x.shape
        return _FusedSoftmaxFn.apply(x.reshape(-1, shape[-1])).reshape(shape)
    return F.softmax(x, dim=-1)


def has_ext() -> bool:
    """True if the CUDA extension actually loaded."""
    return _HAS_EXT
