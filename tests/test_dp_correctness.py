"""Checks that the manual gradient all-reduce from stage 2 gives exactly the
same grads as a single-GPU full-batch run.

The math: with cross_entropy(reduction='mean'), full-batch grad is
dSum_all/dW/(2*B*T) and a per-rank grad is dSum_rank/dW/(B*T), so
AllReduce(SUM)/world_size = (g0+g1)/2 = dSum_all/dW/(2*B*T) = the full-batch grad.

So: build the same GPT everywhere, take reference grads on the full batch (same
on every rank), then per-rank half-batch grads + all-reduce, and assert
max|dp_grad - ref_grad| < 1e-5 per param.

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

    # full batch, same data on every rank via the fixed seed
    torch.manual_seed(123)
    x_full = torch.randint(0, cfg.vocab_size,
                           (world_size * B_per_rank, T), device=device)
    y_full = torch.randint(0, cfg.vocab_size,
                           (world_size * B_per_rank, T), device=device)

    # reference: full-batch grads
    model.train()
    model.zero_grad()
    _, loss_ref = model(x_full, y_full)
    loss_ref.backward()

    ref_grads = {
        name: p.grad.clone()
        for name, p in model.named_parameters()
        if p.grad is not None
    }

    # DP run: per-rank half batch -> all-reduce
    model.zero_grad()
    x_local = x_full[rank * B_per_rank : (rank + 1) * B_per_rank]
    y_local = y_full[rank * B_per_rank : (rank + 1) * B_per_rank]
    _, loss_dp = model(x_local, y_local)
    loss_dp.backward()

    for p in model.parameters():
        if p.grad is not None:
            dist.all_reduce(p.grad, op=dist.ReduceOp.SUM)
            p.grad.div_(world_size)

    # compare on every rank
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
