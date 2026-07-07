"""Thin NVTX wrapper, no-op when CUDA isn't around.

NVTX ranges show up as colored bars on the "NVTX" row in Nsight Systems, right
above the kernel rows, so you can tell which chunk of python fired which kernel.

    with rng("forward"):
        logits, loss = model(x, y)
    with rng("allreduce/tp"):
        dist.all_reduce(tensor, group=tp_group)
"""

import contextlib
from typing import Generator

try:
    import torch
    # torch.cuda.nvtx imports fine but range_push/pop throw at runtime on
    # CPU-only builds, so probe with a real push/pop here
    torch.cuda.nvtx.range_push("_probe")
    torch.cuda.nvtx.range_pop()
    _push = torch.cuda.nvtx.range_push
    _pop  = torch.cuda.nvtx.range_pop
    _AVAILABLE = True
except Exception:
    _AVAILABLE = False


@contextlib.contextmanager
def rng(name: str) -> Generator[None, None, None]:
    """NVTX range as a context manager. No-op when CUDA isn't available."""
    if _AVAILABLE:
        _push(name)
    try:
        yield
    finally:
        if _AVAILABLE:
            _pop()


def mark(name: str) -> None:
    """Single NVTX marker (a point, no duration)."""
    if _AVAILABLE:
        torch.cuda.nvtx.range_push(name)
        torch.cuda.nvtx.range_pop()
