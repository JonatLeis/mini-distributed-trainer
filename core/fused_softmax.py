"""
Shared fused-softmax autograd wrapper — single source of truth.

Both the baseline GPT (stage 1) and the tensor-parallel attention (stage 3)
route their softmax through here, so they use exactly the same path:
  - when the custom CUDA kernel is available, BOTH use it — which makes the
    TP correctness test an apples-to-apples comparison (kernel vs kernel);
  - when it is not (CPU build, incompatible host compiler, no GPU), BOTH fall
    back to F.softmax identically.

The kernel is JIT-built once on first import (see core/cuda_ext.py) and cached.
Set DIST_TRAIN_EXT_VERBOSE=1 to see the build log.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

from .cuda_ext import try_load_ext

_ext     = try_load_ext()
_HAS_EXT = _ext is not None


class _FusedSoftmaxFn(torch.autograd.Function):
    """Autograd bridge to the custom CUDA softmax (forward + analytic backward)."""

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
    """Softmax over the last dimension via the custom CUDA kernel when possible.

    Falls back to torch.nn.functional.softmax when the extension is unavailable
    or the tensor is not float32-on-CUDA (the only case the kernel handles).
    """
    if _HAS_EXT and x.is_cuda and x.dtype == torch.float32:
        shape = x.shape
        return _FusedSoftmaxFn.apply(x.reshape(-1, shape[-1])).reshape(shape)
    return F.softmax(x, dim=-1)


def has_ext() -> bool:
    """True if the custom CUDA extension built and loaded successfully."""
    return _HAS_EXT
