"""
Stage 2 — Data Parallelism, two flavours:

  --mode manual   Gradient AllReduce per hand (Gradient-Hook auf jedem Parameter).
                  Zeigt was DDP intern tut.

  --mode ddp      nn.parallel.DistributedDataParallel — die Produktionsvariante.

Launch (z.B. 2 GPUs auf einer Node):
    torchrun --standalone --nproc_per_node=2 stage_02_data_parallel/train.py
    torchrun --standalone --nproc_per_node=2 stage_02_data_parallel/train.py --mode ddp
"""

import argparse
import sys
import time
from pathlib import Path

import torch
import torch.distributed as dist
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from stage_01_baseline.data  import CharDataset, get_batch
from stage_01_baseline.model import GPT, GPTConfig
from tools.profiler          import ProfilingContext, add_profiling_args


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def setup_dist() -> tuple[int, int]:
    dist.init_process_group(backend="nccl")
    rank       = dist.get_rank()
    world_size = dist.get_world_size()
    torch.cuda.set_device(rank)   # jeder Rank bekommt "seine" GPU
    return rank, world_size


def cleanup_dist():
    dist.destroy_process_group()


# ---------------------------------------------------------------------------
# Manual gradient sync
#
# Warum Hooks statt "average nach loss.backward()"?
# DDP überlappet die AllReduce-Kommunikation mit dem Backward-Pass:
# während der Gradient von Layer N noch berechnet wird, wird Layer N+1
# schon übertragen. Hooks auf die Parameter ermöglichen genau das.
# ---------------------------------------------------------------------------

def register_grad_sync_hooks(model: nn.Module, world_size: int) -> list:
    """Registriert einen AllReduce-Hook für jeden Parameter."""
    hooks = []

    def make_hook(param):
        def hook(grad):
            # AllReduce summiert die Gradienten aller Ranks;
            # Division durch world_size macht daraus den Durchschnitt.
            dist.all_reduce(grad, op=dist.ReduceOp.SUM)
            grad.div_(world_size)
            return grad
        return hook

    for param in model.parameters():
        if param.requires_grad:
            h = param.register_hook(make_hook(param))
            hooks.append(h)

    return hooks


def remove_hooks(hooks: list):
    for h in hooks:
        h.remove()


# ---------------------------------------------------------------------------
# Training loop (shared between manual and DDP mode)
# ---------------------------------------------------------------------------

def train_loop(model, optimizer, dataset, args, rank, world_size):
    model.train()
    device = next(model.parameters()).device
    t0     = time.perf_counter()

    with ProfilingContext(args, rank=rank) as prof:
        for step in range(1, args.max_iters + 1):
            prof.step_start(step)

            with prof.rng("data"):
                x, y = get_batch(dataset, args.batch_size, device)

            with prof.rng("forward"):
                _, loss = model(x, y)

            optimizer.zero_grad(set_to_none=True)
            with prof.rng("backward"):
                loss.backward()

            with prof.rng("optimizer"):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()

            prof.step_end(step)

            if rank == 0 and (step % args.eval_interval == 0 or step == 1):
                elapsed = time.perf_counter() - t0
                toks    = args.batch_size * args.context_len * args.eval_interval * world_size
                print(
                    f"step {step:5d}/{args.max_iters}"
                    f"  loss={loss.item():.4f}"
                    f"  {toks / elapsed:,.0f} tok/s  (across {world_size} GPUs)"
                )
                t0 = time.perf_counter()

            if prof.is_done(step):
                break


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--mode",          choices=["manual", "ddp"], default="manual")
    p.add_argument("--n_embd",        type=int,   default=256)
    p.add_argument("--n_head",        type=int,   default=8)
    p.add_argument("--n_layer",       type=int,   default=4)
    p.add_argument("--context_len",   type=int,   default=128)
    p.add_argument("--batch_size",    type=int,   default=32,
                   help="Batch size *per GPU*. Effective batch = batch_size * world_size.")
    p.add_argument("--lr",            type=float, default=3e-4)
    p.add_argument("--max_iters",     type=int,   default=2_000)
    p.add_argument("--eval_interval", type=int,   default=200)
    p.add_argument("--seed",          type=int,   default=42)
    add_profiling_args(p)
    return p.parse_args()


def main():
    args              = parse_args()
    rank, world_size  = setup_dist()
    device            = torch.device(f"cuda:{rank}")
    torch.manual_seed(args.seed + rank)   # verschiedene Samples pro Rank

    dataset = CharDataset(context_len=args.context_len)

    cfg = GPTConfig(
        vocab_size  = dataset.vocab_size,
        context_len = args.context_len,
        n_embd      = args.n_embd,
        n_head      = args.n_head,
        n_layer     = args.n_layer,
    )

    # Alle Ranks starten mit identischen Gewichten (same seed vor model init)
    torch.manual_seed(args.seed)
    model = GPT(cfg).to(device)

    if rank == 0:
        print(f"Mode     : {args.mode}")
        print(f"GPUs     : {world_size}")
        print(f"Model    : {model.num_params():,} parameters")
        print(f"Eff. batch: {args.batch_size * world_size}")

    # Broadcast der initialen Gewichte von Rank 0 an alle anderen Ranks.
    # Stellt sicher dass alle mit exakt denselben Parametern starten,
    # auch wenn Initialisierung nicht deterministisch war.
    for param in model.parameters():
        dist.broadcast(param.data, src=0)

    if args.mode == "manual":
        hooks     = register_grad_sync_hooks(model, world_size)
        optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.95))
        train_loop(model, optimizer, dataset, args, rank, world_size)
        remove_hooks(hooks)

    else:  # ddp
        # torch internal DDP wrapped model: registriert intern Gradient-Hooks + optimiert
        # Kommunikation (Bucketing, Overlap mit Backward).
        ddp_model = nn.parallel.DistributedDataParallel(model, device_ids=[rank])
        optimizer = torch.optim.AdamW(ddp_model.parameters(), lr=args.lr, betas=(0.9, 0.95))
        train_loop(ddp_model, optimizer, dataset, args, rank, world_size)

    cleanup_dist()


if __name__ == "__main__":
    main()
