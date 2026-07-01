"""
Thin wrappers around torch.distributed communication ops.

Stage 1 doesn't call any of these — they become active in Stage 3+.
Having them here keeps the model code clean: a tensor-parallel layer
just calls tp_all_reduce() without caring about group handles.

NVTX-Ranges sind in jede Kommunikationsoperation eingebettet.
In Nsight Systems erscheinen sie als:
  "comm/tp_allreduce"  →  direkt über dem ncclAllReduce-Kernel
  "comm/tp_allgather"  →  direkt über dem ncclAllGather-Kernel
So sieht man sofort welcher Python-Aufruf welche NCCL-Operationen auslöst.
"""

import torch
import torch.distributed as dist

from .process_group import get_tp_group, get_dp_group

try:
    _nvtx_push = torch.cuda.nvtx.range_push
    _nvtx_pop  = torch.cuda.nvtx.range_pop
    _NVTX = True
except Exception:
    _NVTX = False


def _push(name: str) -> None:
    if _NVTX:
        _nvtx_push(name)

def _pop() -> None:
    if _NVTX:
        _nvtx_pop()


def all_reduce(
    tensor: torch.Tensor,
    group: dist.ProcessGroup = None,
    op: dist.ReduceOp = dist.ReduceOp.SUM,
) -> torch.Tensor:
    """In-place all-reduce. Returns the same tensor."""
    if not dist.is_initialized():
        return tensor
    _push("comm/all_reduce")
    dist.all_reduce(tensor, op=op, group=group)
    _pop()
    return tensor


def all_gather_along_last_dim(
    tensor: torch.Tensor,
    group: dist.ProcessGroup = None,
) -> torch.Tensor:
    """All-gather and concatenate along the last dimension."""
    if not dist.is_initialized():
        return tensor
    world_size = dist.get_world_size(group=group)
    _push("comm/all_gather")
    shards = [torch.empty_like(tensor) for _ in range(world_size)]
    dist.all_gather(shards, tensor, group=group)
    _pop()
    return torch.cat(shards, dim=-1)


# --- Convenience wrappers scoped to TP / DP groups ---

def tp_all_reduce(tensor: torch.Tensor) -> torch.Tensor:
    _push("comm/tp_allreduce")
    result = all_reduce(tensor, group=get_tp_group())
    _pop()
    return result

def tp_all_gather(tensor: torch.Tensor) -> torch.Tensor:
    _push("comm/tp_allgather")
    result = all_gather_along_last_dim(tensor, group=get_tp_group())
    _pop()
    return result

def dp_all_reduce(tensor: torch.Tensor) -> torch.Tensor:
    _push("comm/dp_allreduce")
    result = all_reduce(tensor, group=get_dp_group())
    _pop()
    return result
