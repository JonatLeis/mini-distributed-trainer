"""
Stage 1 — single-GPU training baseline.

Run:
    python stage_01_baseline/train.py
    python stage_01_baseline/train.py --device cuda:1 --n_layer 6
"""

import argparse
import sys
import time
from pathlib import Path

import torch

# Make project root importable when running this file directly
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from stage_01_baseline.data  import CharDataset, get_batch
from stage_01_baseline.model import GPT, GPTConfig
from tools.profiler          import ProfilingContext, add_profiling_args


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--device",        default=None,
                   help="cuda:N | mps | cpu  (auto-detected if not set)")
    p.add_argument("--n_embd",        type=int,   default=256)
    p.add_argument("--n_head",        type=int,   default=8)
    p.add_argument("--n_layer",       type=int,   default=4)
    p.add_argument("--context_len",   type=int,   default=128)
    p.add_argument("--batch_size",    type=int,   default=64)
    p.add_argument("--lr",            type=float, default=3e-4)
    p.add_argument("--max_iters",     type=int,   default=5_000)
    p.add_argument("--eval_interval", type=int,   default=500)
    p.add_argument("--seed",          type=int,   default=42)
    add_profiling_args(p)
    return p.parse_args()


def main():
    args = parse_args()

    if args.device is not None:
        device = torch.device(args.device)
    elif torch.cuda.is_available():
        device = torch.device("cuda:0")
    elif torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")

    print(f"Device   : {device}")
    torch.manual_seed(args.seed)

    # --- Dataset ---
    dataset = CharDataset(context_len=args.context_len)
    print(f"Dataset  : {len(dataset.data):,} chars  |  vocab_size={dataset.vocab_size}")

    # --- Model ---
    cfg = GPTConfig(
        vocab_size  = dataset.vocab_size,
        context_len = args.context_len,
        n_embd      = args.n_embd,
        n_head      = args.n_head,
        n_layer     = args.n_layer,
    )
    model = GPT(cfg).to(device)
    print(f"Model    : {model.num_params():,} parameters")

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.95))

    # --- Training loop ---
    model.train()
    t0 = time.perf_counter()

    with ProfilingContext(args, rank=0) as prof:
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

            if step % args.eval_interval == 0 or step == 1:
                elapsed = time.perf_counter() - t0
                toks_per_sec = args.batch_size * args.context_len * args.eval_interval / elapsed
                print(
                    f"step {step:5d}/{args.max_iters}"
                    f"  loss={loss.item():.4f}"
                    f"  {toks_per_sec:,.0f} tok/s"
                )
                t0 = time.perf_counter()

            if prof.is_done(step):
                print(f"Profiling abgeschlossen nach step {step}.")
                break

    # --- Quick generation sample ---
    model.eval()
    seed_text = "\n"
    seed_ids  = torch.tensor(
        [[dataset.stoi[c] for c in seed_text]], dtype=torch.long, device=device
    )
    gen = model.generate(seed_ids, max_new_tokens=200, temperature=0.8)
    print("\n--- sample ---")
    print(dataset.decode(gen[0].tolist()))


if __name__ == "__main__":
    main()
