"""
Stage 3 — Tensor Parallelism Training.

Launch (z.B. 4 GPUs, tp_size=4):
    torchrun --standalone --nproc_per_node=4 stage_03_tensor_parallel/train.py --tp_size 4

Launch (2 GPUs):
    torchrun --standalone --nproc_per_node=2 stage_03_tensor_parallel/train.py --tp_size 2

Was anders ist als Stage 1:
  - Jeder Rank hält nur einen SLICE der Attention-/MLP-Gewichte.
  - Alle Ranks bekommen den GLEICHEN Minibatch (kein Datasplit wie bei DDP).
  - 2 AllReduce pro Transformer-Block synchronisieren die partiellen Ergebnisse.
  - Effektiver Batch = batch_size (unverändert, da kein Data-Split).
"""

import argparse
import sys
import time
from pathlib import Path

import torch
import torch.distributed as dist

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from core            import init_dist, is_main_process, get_tp_rank, get_tp_world_size
from stage_01_baseline.data  import CharDataset, get_batch
from stage_03_tensor_parallel.model import ParallelGPT, GPTConfig
from tools.profiler  import ProfilingContext, add_profiling_args


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--tp_size",       type=int,   required=True,
                   help="Tensor-Parallel Größe (muss = nproc_per_node sein)")
    p.add_argument("--n_embd",        type=int,   default=256)
    p.add_argument("--n_head",        type=int,   default=8)
    p.add_argument("--n_layer",       type=int,   default=4)
    p.add_argument("--context_len",   type=int,   default=128)
    p.add_argument("--batch_size",    type=int,   default=32)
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
    torch.manual_seed(args.seed)

    dataset = CharDataset(context_len=args.context_len)

    cfg = GPTConfig(
        vocab_size  = dataset.vocab_size,
        context_len = args.context_len,
        n_embd      = args.n_embd,
        n_head      = args.n_head,
        n_layer     = args.n_layer,
    )

    # Alle Ranks initialisieren das Modell mit demselben Seed.
    # TP-Schichten (Column/Row) initialisieren nur ihren jeweiligen Slice.
    # Die replikierten Gewichte (Embedding, LN, Head) sind auf allen Ranks identisch.
    model = ParallelGPT(cfg).to(device)

    # Broadcast replizierter Parameter von Rank 0 (Embedding, LN, Head)
    # TP-Parameter sind korrekt initialisiert via seed, kein Broadcast nötig.
    for name, param in model.named_parameters():
        if any(tp_layer in name for tp_layer in ["q_proj", "k_proj", "v_proj", "out_proj", "fc1", "fc2"]):
            continue  # TP-Gewichte: jeder Rank hat seinen Slice, OK
        dist.broadcast(param.data, src=0)

    if is_main_process():
        tp_size = get_tp_world_size()
        params_per_rank = sum(
            p.numel() for p in model.parameters()
        )
        print(f"TP-Size          : {tp_size}")
        print(f"Params per rank  : {params_per_rank:,}")
        print(f"AllReduce/step   : {cfg.n_layer * 2} (2 per transformer block)")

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
                elapsed = time.perf_counter() - t0
                toks    = args.batch_size * args.context_len * args.eval_interval
                print(f"step {step:5d}/{args.max_iters}  loss={loss.item():.4f}"
                      f"  {toks / elapsed:,.0f} tok/s")
                t0 = time.perf_counter()

            if prof.is_done(step):
                break

    dist.destroy_process_group()


if __name__ == "__main__":
    main()
