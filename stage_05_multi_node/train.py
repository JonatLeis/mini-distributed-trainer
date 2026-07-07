"""Stage 5: multi-node training.

New vs stage 4: LOCAL_RANK (GPU index on this node) is not the global rank,
NCCL talks over the network (InfiniBand / RoCE / TCP), checkpointing has to
handle TP sharding, and gradient accumulation lets the batch outgrow one GPU.

torchrun rendezvous: node 0 is the master (master_addr:master_port), all ranks
connect at startup, barrier, then training starts. NCCL auto-picks the
transport: intra-node NVLink > NVSwitch > PCIe, inter-node IB (RDMA) > RoCE > TCP.

Key env vars (set in launch.sh):
  NCCL_IB_DISABLE=0        enable InfiniBand (0 = on)
  NCCL_SOCKET_IFNAME=eth0  interface for the TCP fallback
  NCCL_DEBUG=WARN          log level (INFO to debug)
  NCCL_NET_GDR_LEVEL=5     GPUDirect RDMA (GPU writes straight to the NIC)
  OMP_NUM_THREADS=1        stops the CPU thread explosion

    bash stage_05_multi_node/launch.sh <NODE_RANK>
    sbatch stage_05_multi_node/slurm.sh
"""

import argparse
import os
import sys
import time
from pathlib import Path

import torch
import torch.distributed as dist

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from core import (
    init_dist, is_main_process,
    get_tp_rank, get_tp_world_size,
    get_dp_rank, get_dp_world_size,
    get_dp_group, dp_all_reduce,
)
from stage_01_baseline.data         import CharDataset, get_batch
from stage_03_tensor_parallel.model import ParallelGPT, GPTConfig
from stage_04_tp_dp.train           import print_process_layout
from tools.profiler                 import ProfilingContext, add_profiling_args


# DP gradient sync, two paths depending on gradient accumulation.
#
# grad_accum == 1: per-param hooks overlap the DP all-reduce with backward,
#   each grad syncs the moment it's ready.
#
# grad_accum > 1: hooks are WRONG here. register_hook fires per backward() with
#   *this* micro-batch's grad, not the accumulated .grad, so it would only
#   average the last micro-batch over DP and leave the earlier k-1 unsynced:
#       final = sum_{i<k-1} g_local^i + mean_DP(g^{k-1})   (wrong)
#   Correct is mean_DP(sum_i g^i). So: hooks off, and reduce the fully
#   accumulated .grad once after the loop (reduce_grads_over_dp). No overlap,
#   but correct.

def register_dp_grad_hooks(model) -> list:
    """DP all-reduce hooks with backward overlap. Only correct for grad_accum == 1."""
    dp_size = get_dp_world_size()
    hooks   = []

    if dp_size <= 1:
        return hooks

    def make_hook(p):
        def hook(grad):
            # NVTX-wrapped ("comm/dp_allreduce"), keeps inter-node DP sync
            # separate from intra-node TP sync in the profile
            dp_all_reduce(grad)
            grad.div_(dp_size)
            return grad
        return hook

    for param in model.parameters():
        if param.requires_grad:
            hooks.append(param.register_hook(make_hook(param)))

    return hooks


def reduce_grads_over_dp(model) -> None:
    """Reduce the fully accumulated .grad once over the DP group. This is the
    correct sync path for grad_accum > 1: called after the loop, it averages
    sum_i g^i across the DP replicas."""
    dp_size = get_dp_world_size()
    if dp_size <= 1:
        return
    for p in model.parameters():
        if p.grad is not None:
            dp_all_reduce(p.grad)
            p.grad.div_(dp_size)


# Checkpointing. Each rank only holds its weight slice, so "rank 0 saves
# everything" would drop the TP params. Instead every rank saves its own file
# (ckpt_rank0000.pt, ckpt_rank0001.pt, ...) and loads its own back, slices
# intact. A merged single-file checkpoint would need an all-gather over the TP
# params; not implemented, but the idea is obvious.

def save_checkpoint(model, optimizer, step: int, args, rank: int):
    os.makedirs(args.ckpt_dir, exist_ok=True)
    path = os.path.join(args.ckpt_dir, f"ckpt_rank{rank:04d}.pt")
    torch.save({
        "step":            step,
        "model_state":     model.state_dict(),
        "optimizer_state": optimizer.state_dict(),
        "tp_rank":         get_tp_rank(),
        "dp_rank":         get_dp_rank(),
        "tp_size":         get_tp_world_size(),
        "args":            vars(args),
    }, path)
    if rank == 0:
        print(f"  [ckpt] step {step} → {args.ckpt_dir}/ckpt_rank*.pt")


def load_checkpoint(model, optimizer, rank: int, ckpt_dir: str,
                    device: torch.device | None = None) -> int:
    path = os.path.join(ckpt_dir, f"ckpt_rank{rank:04d}.pt")
    if not os.path.exists(path):
        return 0
    if device is None:
        device = next(model.parameters()).device
    ckpt = torch.load(path, map_location=device, weights_only=True)
    model.load_state_dict(ckpt["model_state"])
    optimizer.load_state_dict(ckpt["optimizer_state"])
    if rank == 0:
        print(f"  [ckpt] loaded: step {ckpt['step']}")
    return int(ckpt["step"])


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--tp_size",       type=int,   required=True)
    p.add_argument("--n_embd",        type=int,   default=256)
    p.add_argument("--n_head",        type=int,   default=8)
    p.add_argument("--n_layer",       type=int,   default=4)
    p.add_argument("--context_len",   type=int,   default=128)
    p.add_argument("--batch_size",    type=int,   default=16,
                   help="batch size per GPU.")
    p.add_argument("--grad_accum",    type=int,   default=1,
                   help="gradient accumulation steps.")
    p.add_argument("--lr",            type=float, default=3e-4)
    p.add_argument("--max_iters",     type=int,   default=2_000)
    p.add_argument("--eval_interval", type=int,   default=200)
    p.add_argument("--ckpt_interval", type=int,   default=500)
    p.add_argument("--ckpt_dir",      type=str,   default="checkpoints/stage5")
    p.add_argument("--resume",        action="store_true")
    p.add_argument("--seed",          type=int,   default=42)
    add_profiling_args(p)
    return p.parse_args()


def main():
    args = parse_args()

    # LOCAL_RANK = GPU index on this node (torchrun sets it); global rank
    # 0..world_size-1 is unique across all nodes
    local_rank       = int(os.environ.get("LOCAL_RANK", 0))
    rank, world_size = init_dist(backend="nccl", tp_size=args.tp_size)
    torch.cuda.set_device(local_rank)
    device = torch.device(f"cuda:{local_rank}")

    tp_size = get_tp_world_size()
    dp_size = get_dp_world_size()

    torch.manual_seed(args.seed + get_dp_rank())
    dataset = CharDataset(context_len=args.context_len)

    if is_main_process():
        print_process_layout(world_size, tp_size)
        gpus_per_node = int(os.environ.get("LOCAL_WORLD_SIZE", world_size))
        n_nodes       = world_size // gpus_per_node
        print(f"Nodes         : {n_nodes}  ({gpus_per_node} GPUs/Node)")
        print(f"Grad Accum    : {args.grad_accum}")
        eff = args.batch_size * dp_size * args.grad_accum
        print(f"Eff. Batch    : {args.batch_size} x {dp_size} DP x {args.grad_accum} accum = {eff}")
        print()

    torch.manual_seed(args.seed)
    cfg = GPTConfig(
        vocab_size  = dataset.vocab_size,
        context_len = args.context_len,
        n_embd      = args.n_embd,
        n_head      = args.n_head,
        n_layer     = args.n_layer,
    )
    model     = ParallelGPT(cfg).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.95))

    # broadcast the replicated params from rank 0
    tp_keywords = ("q_proj", "k_proj", "v_proj", "out_proj", "fc1", "fc2")
    for name, param in model.named_parameters():
        if not any(kw in name for kw in tp_keywords):
            dist.broadcast(param.data, src=0)

    # Resume
    start_step = 0
    if args.resume:
        start_step = load_checkpoint(model, optimizer, rank, args.ckpt_dir)
        t = torch.tensor(start_step, device=device)
        dist.broadcast(t, src=0)
        start_step = int(t.item())

    # overlap hooks only without accumulation; with grad_accum>1 we sync
    # explicitly after the loop (see docstrings above)
    use_grad_hooks = (args.grad_accum == 1 and dp_size > 1)
    hooks          = register_dp_grad_hooks(model) if use_grad_hooks else []
    model.train()
    t0 = time.perf_counter()

    with ProfilingContext(args, rank=rank) as prof:
        for step in range(start_step + 1, args.max_iters + 1):
            prof.step_start(step)
            optimizer.zero_grad(set_to_none=True)
            total_loss = 0.0

            for _ in range(args.grad_accum):
                with prof.rng("data"):
                    x, y = get_batch(dataset, args.batch_size, device)
                with prof.rng("forward"):
                    _, loss = model(x, y)
                with prof.rng("backward"):
                    (loss / args.grad_accum).backward()
                total_loss += loss.item() / args.grad_accum

            # with accumulation: explicit DP sync of the accumulated grad.
            # (without it, the hook already did this during backward.)
            if not use_grad_hooks and dp_size > 1:
                with prof.rng("comm/dp_grad_sync"):
                    reduce_grads_over_dp(model)

            with prof.rng("optimizer"):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()

            prof.step_end(step)

            if is_main_process() and (step % args.eval_interval == 0 or step == 1):
                elapsed  = time.perf_counter() - t0
                toks_eff = (args.batch_size * dp_size * args.grad_accum
                            * args.context_len * args.eval_interval)
                print(f"step {step:5d}/{args.max_iters}  loss={total_loss:.4f}"
                      f"  {toks_eff / elapsed:,.0f} tok/s")
                t0 = time.perf_counter()

            if step % args.ckpt_interval == 0:
                dist.barrier()
                save_checkpoint(model, optimizer, step, args, rank)

            if prof.is_done(step):
                break

    for h in hooks:
        h.remove()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
