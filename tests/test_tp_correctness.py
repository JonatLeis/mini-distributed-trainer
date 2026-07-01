"""
TP Correctness Test — verifies ParallelGPT (tp_size=2) produces the same
forward loss as the reference GPT when given identical weights and input.

Strategy:
  1. Create reference GPT on all ranks (broadcast weights from rank 0).
  2. Shard those weights into ParallelGPT:
       ColumnParallel  → slice weight along dim 0 (output axis)
       RowParallel     → slice weight along dim 1 (input axis)
       Replicated      → copy unchanged
  3. Run both models in eval mode (dropout=0) on the same batch.
  4. Assert |ref_loss − par_loss| < 1e-5 on every rank.

Run:
    torchrun --standalone --nproc_per_node=2 tests/test_tp_correctness.py
"""

import sys
import torch
import torch.distributed as dist
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from core.process_group import init_dist, get_tp_rank
from stage_01_baseline.model import GPT
from stage_01_baseline.model import GPTConfig as RefConfig
from stage_03_tensor_parallel.model import ParallelGPT
from stage_03_tensor_parallel.model import GPTConfig as ParConfig

# ── Helpers ──────────────────────────────────────────────────────────────────

ATOL = 1e-5   # absolute tolerance; float32 matmul accumulation at this size


def _shard_col(full: torch.Tensor, tp_rank: int, tp_size: int) -> torch.Tensor:
    """Return the tp_rank-th slice along dim 0 of a ColumnParallel weight."""
    rows_per_rank = full.shape[0] // tp_size
    return full[tp_rank * rows_per_rank : (tp_rank + 1) * rows_per_rank].clone()


def _shard_row(full: torch.Tensor, tp_rank: int, tp_size: int) -> torch.Tensor:
    """Return the tp_rank-th slice along dim 1 of a RowParallel weight."""
    cols_per_rank = full.shape[1] // tp_size
    return full[:, tp_rank * cols_per_rank : (tp_rank + 1) * cols_per_rank].clone()


def copy_ref_to_parallel(
    ref: GPT, par: ParallelGPT, tp_rank: int, tp_size: int
) -> None:
    """Copy and shard weights from reference GPT into ParallelGPT."""

    # ── Replicated: embedding, final norm, head (weight-tied, skip) ─────────
    par.tok_emb.weight.data.copy_(ref.tok_emb.weight.data)
    par.pos_emb.weight.data.copy_(ref.pos_emb.weight.data)
    par.ln_f.weight.data.copy_(ref.ln_f.weight.data)
    par.ln_f.bias.data.copy_(ref.ln_f.bias.data)

    for ref_blk, par_blk in zip(ref.blocks, par.blocks):
        n = ref_blk.attn.n_embd

        # LayerNorm — replicated
        par_blk.ln1.weight.data.copy_(ref_blk.ln1.weight.data)
        par_blk.ln1.bias.data.copy_(ref_blk.ln1.bias.data)
        par_blk.ln2.weight.data.copy_(ref_blk.ln2.weight.data)
        par_blk.ln2.bias.data.copy_(ref_blk.ln2.bias.data)

        # attn q/k/v → three ColumnParallel projections. The reference uses a fused
        # qkv weight (3*n_embd, n_embd) laid out as [Q | K | V]; split it back into
        # the three blocks, then column-shard each (head-aligned slice along dim 0).
        # This is exactly why the parallel model uses three projections: a contiguous
        # slice of the *fused* matrix would mix Q/K/V across heads (see layers.py).
        q_w, k_w, v_w = ref_blk.attn.qkv.weight.data.split(n, dim=0)
        par_blk.attn.q_proj.weight.data.copy_(_shard_col(q_w, tp_rank, tp_size))
        par_blk.attn.k_proj.weight.data.copy_(_shard_col(k_w, tp_rank, tp_size))
        par_blk.attn.v_proj.weight.data.copy_(_shard_col(v_w, tp_rank, tp_size))

        # attn.out_proj → RowParallel, weight (n_embd, n_embd//tp), no bias
        par_blk.attn.out_proj.weight.data.copy_(
            _shard_row(ref_blk.attn.out_proj.weight.data, tp_rank, tp_size)
        )

        # mlp.fc1 → ColumnParallel, weight (4*n_embd//tp, n_embd) + sharded bias
        par_blk.mlp.fc1.weight.data.copy_(
            _shard_col(ref_blk.mlp.fc1.weight.data, tp_rank, tp_size)
        )
        fc1_rows = 4 * n // tp_size
        par_blk.mlp.fc1.bias.data.copy_(
            ref_blk.mlp.fc1.bias.data[tp_rank * fc1_rows : (tp_rank + 1) * fc1_rows]
        )

        # mlp.fc2 → RowParallel, weight (n_embd, 4*n_embd//tp); bias replicated
        par_blk.mlp.fc2.weight.data.copy_(
            _shard_row(ref_blk.mlp.fc2.weight.data, tp_rank, tp_size)
        )
        par_blk.mlp.fc2.bias.data.copy_(ref_blk.mlp.fc2.bias.data)


# ── Main ─────────────────────────────────────────────────────────────────────

def main():
    rank, world_size = init_dist(backend="nccl", tp_size=2)
    assert world_size == 2, f"requires --nproc_per_node=2, got {world_size}"
    device   = torch.device(f"cuda:{rank}")
    tp_rank  = get_tp_rank()

    # Small model — dropout=0 so deterministic comparison is exact
    ref_cfg = RefConfig(vocab_size=65, context_len=32, n_embd=64, n_head=4,
                        n_layer=2, dropout=0.0)
    par_cfg = ParConfig(vocab_size=65, context_len=32, n_embd=64, n_head=4,
                        n_layer=2, dropout=0.0)

    torch.manual_seed(42)
    ref_model = GPT(ref_cfg).to(device)
    # Broadcast reference weights so both ranks start from the same point
    for p in ref_model.parameters():
        dist.broadcast(p.data, src=0)

    par_model = ParallelGPT(par_cfg).to(device)
    copy_ref_to_parallel(ref_model, par_model, tp_rank=tp_rank, tp_size=2)

    ref_model.eval()
    par_model.eval()

    # Identical input batch on all ranks
    torch.manual_seed(7)
    x = torch.randint(0, ref_cfg.vocab_size, (4, ref_cfg.context_len), device=device)
    y = torch.randint(0, ref_cfg.vocab_size, (4, ref_cfg.context_len), device=device)

    with torch.no_grad():
        _, ref_loss = ref_model(x, y)
        _, par_loss = par_model(x, y)

    diff = abs(ref_loss.item() - par_loss.item())
    ok   = diff < ATOL

    print(
        f"[rank {rank}]  ref={ref_loss.item():.8f}  par={par_loss.item():.8f}"
        f"  diff={diff:.2e}  {'PASSED' if ok else 'FAILED'}"
    )
    dist.barrier()

    dist.destroy_process_group()
    if not ok:
        sys.exit(1)


if __name__ == "__main__":
    main()
