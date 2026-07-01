"""
DP Correctness Test — verifies that manual gradient AllReduce (the technique
used in stage_02_data_parallel) produces gradients identical to a single-GPU
full-batch run.

Mathematical guarantee:
    With F.cross_entropy(reduction='mean'), loss = Σ_tokens / N_tokens.

    Full batch (2·B samples):  grad_full = dΣ_all / dW / (2·B·T)
    Per-rank batch (B samples): grad_rank = dΣ_rank / dW / (B·T)

    AllReduce(SUM) / world_size:
        = (grad_rank0 + grad_rank1) / 2
        = (dΣ_rank0 + dΣ_rank1) / dW / (2·B·T)
        = grad_full  ✓

Strategy:
  1. Create identical GPT on all ranks (broadcast weights from rank 0).
  2. Compute REFERENCE gradients on each rank using the FULL batch.
     (Same data, same model → same result on every rank.)
  3. Clear grads, compute per-rank (half) batch gradients, AllReduce.
  4. Assert max |dp_grad − ref_grad| < 1e-5 for every parameter.

Run:
    torchrun --standalone --nproc_per_node=2 tests/test_dp_correctness.py
"""

import sys
import torch
import torch.distributed as dist
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from stage_01_baseline.model import GPT, GPTConfig

ATOL = 1e-5


def main():
    dist.init_process_group(backend="nccl")
    rank       = dist.get_rank()
    world_size = dist.get_world_size()
    assert world_size == 2, f"requires --nproc_per_node=2, got {world_size}"
    device = torch.device(f"cuda:{rank}")

    B_per_rank, T = 4, 32

    cfg = GPTConfig(vocab_size=65, context_len=T, n_embd=64, n_head=4,
                    n_layer=2, dropout=0.0)

    torch.manual_seed(42)
    model = GPT(cfg).to(device)

    # Identical starting weights on all ranks
    for p in model.parameters():
        dist.broadcast(p.data, src=0)

    # Full batch — same data seen by all ranks (reproducible via fixed seed)
    torch.manual_seed(123)
    x_full = torch.randint(0, cfg.vocab_size,
                           (world_size * B_per_rank, T), device=device)
    y_full = torch.randint(0, cfg.vocab_size,
                           (world_size * B_per_rank, T), device=device)

    # ── Reference: full-batch gradients ──────────────────────────────────────
    model.train()
    model.zero_grad()
    _, loss_ref = model(x_full, y_full)
    loss_ref.backward()

    ref_grads = {
        name: p.grad.clone()
        for name, p in model.named_parameters()
        if p.grad is not None
    }

    # ── DP run: per-rank half batch → AllReduce ───────────────────────────────
    model.zero_grad()
    x_local = x_full[rank * B_per_rank : (rank + 1) * B_per_rank]
    y_local = y_full[rank * B_per_rank : (rank + 1) * B_per_rank]
    _, loss_dp = model(x_local, y_local)
    loss_dp.backward()

    for p in model.parameters():
        if p.grad is not None:
            dist.all_reduce(p.grad, op=dist.ReduceOp.SUM)
            p.grad.div_(world_size)

    # ── Compare on every rank ────────────────────────────────────────────────
    passed   = True
    max_err  = 0.0
    fail_log = []

    for name, p in model.named_parameters():
        if p.grad is None:
            continue
        err = (p.grad - ref_grads[name]).abs().max().item()
        max_err = max(max_err, err)
        if err > ATOL:
            fail_log.append(f"  {name}: max_err={err:.2e}")
            passed = False

    dist.barrier()

    result = "PASSED" if passed else "FAILED"
    print(f"[rank {rank}]  max_gradient_error={max_err:.2e}  {result}")
    for line in fail_log:
        print(line)

    dist.destroy_process_group()
    if not passed:
        sys.exit(1)


if __name__ == "__main__":
    main()
