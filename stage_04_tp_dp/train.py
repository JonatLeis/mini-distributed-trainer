"""
Stage 4 — Tensor Parallelism + Data Parallelism kombiniert.

Prozessgruppen-Layout (Megatron-LM):

  Beispiel: world_size=8, tp_size=2, dp_size=4

              tp_rank=0     tp_rank=1
  dp_rank=0 [ GPU  0   ] [ GPU  1   ]  ← TP-Gruppe [0,1]
  dp_rank=1 [ GPU  2   ] [ GPU  3   ]  ← TP-Gruppe [2,3]
  dp_rank=2 [ GPU  4   ] [ GPU  5   ]  ← TP-Gruppe [4,5]
  dp_rank=3 [ GPU  6   ] [ GPU  7   ]  ← TP-Gruppe [6,7]
                ↕             ↕
           DP-Gruppe      DP-Gruppe
           [0,2,4,6]      [1,3,5,7]

TP-Kommunikation: AllReduce innerhalb der Zeilen (gleicher Batch → Modell-Split).
DP-Kommunikation: AllReduce innerhalb der Spalten (gleicher Modell-Slice → Gradient-Sync).

Was anders ist als Stage 3:
  - Jede DP-Gruppe bekommt einen anderen Minibatch.
  - Nach backward(): Gradienten über DP-Gruppe allreducen.
  - Effektiver Batch = batch_size × dp_size.

Launch:
  8 GPUs, tp=2, dp=4:
    torchrun --standalone --nproc_per_node=8 stage_04_tp_dp/train.py --tp_size 2

  4 GPUs, tp=2, dp=2:
    torchrun --standalone --nproc_per_node=4 stage_04_tp_dp/train.py --tp_size 2

  4 GPUs, tp=4, dp=1 (= reines TP wie Stage 3):
    torchrun --standalone --nproc_per_node=4 stage_04_tp_dp/train.py --tp_size 4
"""

import argparse
import sys
import time
from pathlib import Path

import torch
import torch.distributed as dist
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from core import (
    init_dist, is_main_process,
    get_tp_rank, get_tp_world_size,
    get_dp_rank, get_dp_world_size,
    get_dp_group, tp_all_reduce, dp_all_reduce,
)
from stage_01_baseline.data          import CharDataset, get_batch
from stage_03_tensor_parallel.model  import ParallelGPT, GPTConfig
from tools.profiler                  import ProfilingContext, add_profiling_args


# ---------------------------------------------------------------------------
# Prozessgruppen-Layout visualisieren
# ---------------------------------------------------------------------------

def print_process_layout(world_size: int, tp_size: int):
    dp_size = world_size // tp_size
    w = 14 * tp_size + 2
    print()
    print("─" * w)
    print(f"  Process Group Layout  (world={world_size}, tp={tp_size}, dp={dp_size})")
    print("─" * w)

    header = "              " + "  ".join(f"tp_rank={r}" for r in range(tp_size))
    print(header)

    for dp_r in range(dp_size):
        tp_ranks = [dp_r * tp_size + tp_r for tp_r in range(tp_size)]
        cells    = "  ".join(f"[ GPU {r:2d}    ]" for r in tp_ranks)
        suffix   = f"  ← TP-Gruppe {tp_ranks}"
        print(f"  dp_rank={dp_r}   {cells}{suffix}")

    print()
    for tp_r in range(tp_size):
        dp_ranks = list(range(tp_r, world_size, tp_size))
        print(f"  tp_rank={tp_r}: DP-Gruppe = {dp_ranks}")

    print("─" * w)
    print()


# ---------------------------------------------------------------------------
# Gradient-Sync über DP-Gruppe
#
# Warum manuell statt nn.parallel.DistributedDataParallel?
# DDP kennt unsere TP-Partitionierung nicht — es würde versuchen
# alle Parameter mit AllReduce zu synchronisieren, auch über TP-Ranks,
# was falsch wäre (TP-Ranks haben verschiedene Gewicht-Slices).
# Wir müssen explizit nur über die DP-Gruppe synchen.
# ---------------------------------------------------------------------------

def register_dp_grad_hooks(model: nn.Module) -> list:
    """Registriert AllReduce-Hooks über die DP-Gruppe für alle Parameter."""
    dp_group  = get_dp_group()
    dp_size   = get_dp_world_size()
    hooks     = []

    if dp_size <= 1:
        return hooks  # kein DP → keine Synchronisation nötig

    def make_hook(p):
        def hook(grad):
            # AllReduce summiert Gradienten aller DP-Replikas.
            # dp_all_reduce ist NVTX-gewrappt ("comm/dp_allreduce") sodass
            # nsys den DP-Sync klar vom TP-Sync unterscheidet.
            # Division ergibt den Durchschnitt (entspricht mittlerem Batch-Gradient).
            dp_all_reduce(grad)
            grad.div_(dp_size)
            return grad
        return hook

    for param in model.parameters():
        if param.requires_grad:
            hooks.append(param.register_hook(make_hook(param)))

    return hooks


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--tp_size",       type=int,   required=True,
                   help="Tensor-Parallel Größe. DP-Größe = nproc_per_node // tp_size.")
    p.add_argument("--n_embd",        type=int,   default=256)
    p.add_argument("--n_head",        type=int,   default=8)
    p.add_argument("--n_layer",       type=int,   default=4)
    p.add_argument("--context_len",   type=int,   default=128)
    p.add_argument("--batch_size",    type=int,   default=16,
                   help="Batch-Größe pro GPU. Effektiv = batch_size × dp_size.")
    p.add_argument("--lr",            type=float, default=3e-4)
    p.add_argument("--max_iters",     type=int,   default=2_000)
    p.add_argument("--eval_interval", type=int,   default=200)
    p.add_argument("--seed",          type=int,   default=42)
    add_profiling_args(p)
    return p.parse_args()


def main():
    args             = parse_args()
    rank, world_size = init_dist(backend="nccl", tp_size=args.tp_size)
    device           = torch.device(f"cuda:{rank}")

    tp_size = get_tp_world_size()
    dp_size = get_dp_world_size()
    tp_rank = get_tp_rank()
    dp_rank = get_dp_rank()

    # Daten-Seed: verschieden pro DP-Rank → verschiedene Batches
    # Modell-Seed: gleich → identische Initialisierung
    torch.manual_seed(args.seed + dp_rank)
    dataset = CharDataset(context_len=args.context_len)

    if is_main_process():
        print_process_layout(world_size, tp_size)

    # Modell: alle Ranks identischer Seed für Initialisierung
    torch.manual_seed(args.seed)
    cfg = GPTConfig(
        vocab_size  = dataset.vocab_size,
        context_len = args.context_len,
        n_embd      = args.n_embd,
        n_head      = args.n_head,
        n_layer     = args.n_layer,
    )
    model = ParallelGPT(cfg).to(device)

    # Broadcast replizierter Parameter von Rank 0 an alle.
    # TP-Parameter (q/k/v_proj, out_proj, fc1, fc2) sind intentional verschieden
    # (jeder Rank hat seinen Slice).
    tp_param_keywords = ("q_proj", "k_proj", "v_proj", "out_proj", "fc1", "fc2")
    for name, param in model.named_parameters():
        if not any(kw in name for kw in tp_param_keywords):
            dist.broadcast(param.data, src=0)

    if is_main_process():
        print(f"Modell      : {model.num_params():,} params/rank")
        print(f"Eff. Batch  : {args.batch_size} × {dp_size} = {args.batch_size * dp_size}")
        print(f"TP AllReduce: {cfg.n_layer * 2}/step (innerhalb TP-Gruppe)")
        print(f"DP AllReduce: {sum(1 for _ in model.parameters())}/step (über DP-Gruppe)")
        print()

    # DP-Gradient-Hooks registrieren
    hooks     = register_dp_grad_hooks(model)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.95))

    model.train()
    t0 = time.perf_counter()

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

            if is_main_process() and (step % args.eval_interval == 0 or step == 1):
                elapsed  = time.perf_counter() - t0
                toks_eff = args.batch_size * args.context_len * args.eval_interval * dp_size
                print(f"step {step:5d}/{args.max_iters}  loss={loss.item():.4f}"
                      f"  {toks_eff/elapsed:,.0f} tok/s (eff., {dp_size} DP-Replikas)")
                t0 = time.perf_counter()

            if prof.is_done(step):
                break

    for h in hooks:
        h.remove()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
