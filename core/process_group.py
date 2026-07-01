"""
Process group management for tensor- and data-parallelism.

Rank layout for world_size=8, tp_size=2, dp_size=4:

    global ranks:   0  1  2  3  4  5  6  7
    tp_rank:        0  1  0  1  0  1  0  1
    dp_rank:        0  0  1  1  2  2  3  3

    TP groups: [0,1]  [2,3]  [4,5]  [6,7]   (consecutive blocks of tp_size)
    DP groups: [0,2,4,6]  [1,3,5,7]          (same tp_rank, stride tp_size)

This layout is the same as Megatron-LM's default.
"""

import torch.distributed as dist
from typing import Optional

_TP_GROUP: Optional[dist.ProcessGroup] = None
_DP_GROUP: Optional[dist.ProcessGroup] = None


def init_dist(backend: str = "nccl", tp_size: int = 1) -> tuple[int, int]:
    """Initialize distributed training and build TP / DP process groups.

    Returns:
        (global_rank, world_size)
    """
    global _TP_GROUP, _DP_GROUP

    dist.init_process_group(backend=backend)

    world_size = dist.get_world_size()
    rank       = dist.get_rank()

    assert world_size % tp_size == 0, (
        f"world_size ({world_size}) must be divisible by tp_size ({tp_size})"
    )
    dp_size = world_size // tp_size

    # Tensor-parallel groups: tp_size consecutive ranks
    for dp_rank in range(dp_size):
        ranks = list(range(dp_rank * tp_size, (dp_rank + 1) * tp_size))
        group = dist.new_group(ranks=ranks)
        if rank in ranks:
            _TP_GROUP = group

    # Data-parallel groups: same tp_rank, stride tp_size
    for tp_rank in range(tp_size):
        ranks = list(range(tp_rank, world_size, tp_size))
        group = dist.new_group(ranks=ranks)
        if rank in ranks:
            _DP_GROUP = group

    return rank, world_size


# --- Accessors ---

def get_tp_group() -> Optional[dist.ProcessGroup]:
    return _TP_GROUP

def get_dp_group() -> Optional[dist.ProcessGroup]:
    return _DP_GROUP

def get_tp_rank() -> int:
    if _TP_GROUP is None or not dist.is_initialized():
        return 0
    return dist.get_rank(group=_TP_GROUP)

def get_dp_rank() -> int:
    if _DP_GROUP is None or not dist.is_initialized():
        return dist.get_rank() if dist.is_initialized() else 0
    return dist.get_rank(group=_DP_GROUP)

def get_tp_world_size() -> int:
    if _TP_GROUP is None or not dist.is_initialized():
        return 1
    return dist.get_world_size(group=_TP_GROUP)

def get_dp_world_size() -> int:
    if _DP_GROUP is None or not dist.is_initialized():
        return 1
    return dist.get_world_size(group=_DP_GROUP)

def is_main_process() -> bool:
    """Only rank 0 logs and saves checkpoints."""
    return dist.get_rank() == 0 if dist.is_initialized() else True
