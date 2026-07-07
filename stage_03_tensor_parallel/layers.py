"""Tensor-parallel building blocks, Megatron-LM style (Shoeybi et al. 2019).

  ColumnParallelLinear  splits W column-wise
  RowParallelLinear     splits W row-wise

Chain them as a column->row pair and the whole thing costs exactly one
all-reduce:

  X --[Col, gather=False]--> H_i --[Row]--> AllReduce --> Y

Zero comm in the forward until the row layer, one all-reduce at its output,
one in the backward (the dual of the forward's).
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from core import get_tp_rank, get_tp_world_size, tp_all_reduce, tp_all_gather
# Shared softmax path: uses the custom CUDA kernel when available (same as the
# stage-1 reference model), else falls back to F.softmax. Keeping both models on
# the same path makes the TP correctness test a like-for-like comparison.
from core.fused_softmax import fused_softmax


# autograd functions that wire the comm into the backward pass correctly

class _AllReduceFn(torch.autograd.Function):
    """Forward all-reduces the partial outputs; backward is identity (every rank
    already holds the same grad after the forward all-reduce)."""
    @staticmethod
    def forward(ctx, x: torch.Tensor) -> torch.Tensor:
        tp_all_reduce(x)
        return x

    @staticmethod
    def backward(ctx, grad: torch.Tensor) -> torch.Tensor:
        return grad   # grad is already complete, nothing to do


class _AllGatherFn(torch.autograd.Function):
    """Forward all-gathers along the last dim; backward reduce-scatters (its
    dual), handing each rank back its own slice."""
    @staticmethod
    def forward(ctx, x: torch.Tensor) -> torch.Tensor:
        return tp_all_gather(x)

    @staticmethod
    def backward(ctx, grad: torch.Tensor) -> torch.Tensor:
        # reduce-scatter: sum, then keep only this rank's slice
        tp_all_reduce(grad)
        tp_size = get_tp_world_size()
        tp_rank = get_tp_rank()
        chunk   = grad.size(-1) // tp_size
        return grad[..., tp_rank * chunk : (tp_rank + 1) * chunk].contiguous()


class _CopyToTpRegionFn(torch.autograd.Function):
    """Megatron's `f`: identity forward, all-reduce backward. Sits at the input
    of a column-parallel layer so its grad accumulates across the TP region."""
    @staticmethod
    def forward(ctx, x: torch.Tensor) -> torch.Tensor:
        return x

    @staticmethod
    def backward(ctx, grad: torch.Tensor) -> torch.Tensor:
        tp_all_reduce(grad)
        return grad


class ColumnParallelLinear(nn.Module):
    """Y = X @ W^T + b, W split column-wise. Each rank holds
    (out_features // tp_size, in_features) and computes its own output slice, no
    all-reduce (that waits for the row layer).

    gather_output=True   all-gather to (..., out_features)
    gather_output=False  leave it sharded, feeds straight into RowParallelLinear

    copy_to_region=True   wrap the input in _CopyToTpRegionFn (default, standalone
                          column layer).
    copy_to_region=False  caller already applied it to the shared input. Use when
                          several column layers share one input (q/k/v), otherwise
                          you'd pay a redundant backward all-reduce per projection
                          instead of one shared one.
    """

    def __init__(self, in_features: int, out_features: int,
                 bias: bool = True, gather_output: bool = True,
                 copy_to_region: bool = True):
        super().__init__()
        tp_size = get_tp_world_size()
        tp_rank = get_tp_rank()

        assert out_features % tp_size == 0, \
            f"out_features ({out_features}) must be divisible by tp_size ({tp_size})"

        self.in_features    = in_features
        self.out_features   = out_features
        self.out_per_rank   = out_features // tp_size
        self.gather_output  = gather_output
        self.copy_to_region = copy_to_region

        # "init full, then partition": build the whole (out, in) matrix
        # deterministically and keep only this rank's row-slice. Every rank runs
        # the same construction with the same RNG, so they draw the SAME matrix
        # and each takes a different slice: shards differ AND concatenate back to
        # a single-GPU init (Megatron semantics). Seeding only the local slice
        # would make every shard identical, i.e. a degenerate [W; W] weight.
        full = torch.empty(out_features, in_features)
        nn.init.normal_(full, std=math.sqrt(2.0 / (in_features + out_features)))
        rows = slice(tp_rank * self.out_per_rank, (tp_rank + 1) * self.out_per_rank)
        self.weight = nn.Parameter(full[rows].contiguous())
        self.bias   = nn.Parameter(torch.zeros(self.out_per_rank)) if bias else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # copy through the TP region for correct backward grads; skip if the
        # caller already did it (shared input)
        if self.copy_to_region:
            x = _CopyToTpRegionFn.apply(x)

        # local matmul, each rank computes its slice
        out = F.linear(x, self.weight, self.bias)

        if self.gather_output:
            out = _AllGatherFn.apply(out)

        return out

    def extra_repr(self) -> str:
        return (f"in={self.in_features}, out={self.out_features}, "
                f"out_per_rank={self.out_per_rank}, gather={self.gather_output}")


class RowParallelLinear(nn.Module):
    """Y = X @ W^T + b, W split row-wise. Input must already be sharded
    (..., in_features // tp_size); each rank holds
    (out_features, in_features // tp_size).

      Y_i = X_i @ W_i^T   (partial sum)
      Y   = AllReduce(Y_i)
      Y   = Y + bias      (bias added after the all-reduce)

    All-reduce, not all-gather: each rank has a *partial sum* of the same output
    vector, so summing them (not concatenating) is what's correct.
    """

    def __init__(self, in_features: int, out_features: int, bias: bool = True):
        super().__init__()
        tp_size = get_tp_world_size()
        tp_rank = get_tp_rank()

        assert in_features % tp_size == 0, \
            f"in_features ({in_features}) must be divisible by tp_size ({tp_size})"

        self.in_features  = in_features
        self.out_features = out_features
        self.in_per_rank  = in_features // tp_size

        # "init full, then partition", same as ColumnParallelLinear but the input
        # dim (columns) is the one being sharded
        full = torch.empty(out_features, in_features)
        nn.init.normal_(full, std=math.sqrt(2.0 / (in_features + out_features)))
        cols = slice(tp_rank * self.in_per_rank, (tp_rank + 1) * self.in_per_rank)
        self.weight = nn.Parameter(full[:, cols].contiguous())
        # bias added after the all-reduce, so all ranks add the same thing
        self.bias   = nn.Parameter(torch.zeros(out_features)) if bias else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x is (..., in_per_rank), already sharded
        out = F.linear(x, self.weight)          # partial sum, no bias yet
        out = _AllReduceFn.apply(out)           # sum the partials

        if self.bias is not None:
            out = out + self.bias

        return out

    def extra_repr(self) -> str:
        return f"in={self.in_features}, out={self.out_features}, in_per_rank={self.in_per_rank}"


class ParallelCausalSelfAttention(nn.Module):
    """Multi-head attention with the heads split across TP ranks
    (n_head_local = n_head // tp_size per rank).

    Q/K/V are three separate ColumnParallel(gather=False), so each rank produces
    Q/K/V for its own heads and the output stays sharded.

    Why three projections and not one fused QKV? A fused
    ColumnParallelLinear(n_embd, 3*n_embd) splits contiguously as [Q | K | V], so
    rank 0 would get [all of Q | half of K], i.e. not whole heads (checked: rank
    0's "K" is really Q's later heads). Megatron keeps the fused GEMM but stores
    the weights interleaved [head, 3, head_dim] so the slice stays head-aligned.
    Three projections is the same number of all-reduces and far clearer, so I
    skip the single-GEMM micro-opt.

    Attention runs on local heads, fully independent per rank. out_proj is
    RowParallel, so the block costs exactly one all-reduce.
    """

    def __init__(self, cfg):
        super().__init__()
        tp_size = get_tp_world_size()
        tp_rank = get_tp_rank()

        assert cfg.n_head % tp_size == 0, \
            f"n_head ({cfg.n_head}) must be divisible by tp_size ({tp_size})"

        self.n_head       = cfg.n_head
        self.n_embd       = cfg.n_embd
        self.n_head_local = cfg.n_head // tp_size  # heads on this rank
        self.hd           = cfg.n_embd // cfg.n_head  # head_dim (global)
        self.scale        = self.hd ** -0.5

        # three ColumnParallel(gather=False) projections, one per Q/K/V. A
        # contiguous column split of an (n_embd, n_embd) matrix is head-aligned.
        # copy_to_region=False: the shared input goes through _CopyToTpRegionFn
        # once in forward, not three times, so we keep one backward all-reduce
        # per block (same as fused QKV would).
        self.q_proj   = ColumnParallelLinear(cfg.n_embd, cfg.n_embd, bias=False,
                                             gather_output=False, copy_to_region=False)
        self.k_proj   = ColumnParallelLinear(cfg.n_embd, cfg.n_embd, bias=False,
                                             gather_output=False, copy_to_region=False)
        self.v_proj   = ColumnParallelLinear(cfg.n_embd, cfg.n_embd, bias=False,
                                             gather_output=False, copy_to_region=False)
        # RowParallel: the all-reduce lands here
        self.out_proj = RowParallelLinear(cfg.n_embd, cfg.n_embd, bias=False)

        self.attn_drop  = nn.Dropout(cfg.dropout)
        self.resid_drop = nn.Dropout(cfg.dropout)

        self.register_buffer(
            "mask",
            torch.tril(torch.ones(cfg.context_len, cfg.context_len))
                  .view(1, 1, cfg.context_len, cfg.context_len),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, C = x.shape
        C_local = self.n_head_local * self.hd  # n_embd on this rank

        # shared `f` for all three projections: identity forward, one all-reduce
        # backward instead of three. q/k/v then reuse this copied input.
        x = _CopyToTpRegionFn.apply(x)

        # each is (..., C_local), only this rank's heads
        q = self.q_proj(x)
        k = self.k_proj(x)
        v = self.v_proj(x)

        # reshape to local heads
        q = q.view(B, T, self.n_head_local, self.hd).transpose(1, 2)
        k = k.view(B, T, self.n_head_local, self.hd).transpose(1, 2)
        v = v.view(B, T, self.n_head_local, self.hd).transpose(1, 2)

        # plain causal attention, local, no comm
        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = attn.masked_fill(self.mask[:, :, :T, :T] == 0, float("-inf"))
        attn = fused_softmax(attn)
        attn = self.attn_drop(attn)

        out = (attn @ v).transpose(1, 2).contiguous().view(B, T, C_local)

        # RowParallel + all-reduce gives the full output on every rank
        return self.resid_drop(self.out_proj(out))


class ParallelMLP(nn.Module):
    """FFN as a column->row pair. fc1 is ColumnParallel(gather=False) so each
    rank computes 4*n_embd // tp_size activations with no comm; act + dropout are
    local on the sharded tensor; fc2 is RowParallel and does the all-reduce.

    One all-reduce for the whole MLP, one for attention, so 2 per block. Without
    TP you'd pay zero, that's the price of splitting the model.
    """

    def __init__(self, cfg):
        super().__init__()
        self.fc1  = ColumnParallelLinear(cfg.n_embd, 4 * cfg.n_embd, gather_output=False)
        self.fc2  = RowParallelLinear(4 * cfg.n_embd, cfg.n_embd)
        self.act  = nn.GELU()
        self.drop = nn.Dropout(cfg.dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # fc1 -> act -> drop stays sharded, fc2 does the all-reduce
        return self.drop(self.fc2(self.act(self.fc1(x))))
