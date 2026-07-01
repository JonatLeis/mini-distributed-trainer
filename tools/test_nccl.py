"""
Minimaler NCCL-Konnektivitätstest. Scheitert schnell (30s Timeout).

Verwendung (auf dem Cluster, interaktiv oder via srun):
    NCCL_DEBUG=INFO NCCL_IB_DISABLE=1 NCCL_SOCKET_IFNAME=eno1 \
      torchrun --standalone --nproc_per_node=4 tools/test_nccl.py

Mit P2P deaktiviert (wenn normaler Lauf hängt):
    NCCL_DEBUG=INFO NCCL_IB_DISABLE=1 NCCL_P2P_DISABLE=1 NCCL_SOCKET_IFNAME=eno1 \
      torchrun --standalone --nproc_per_node=4 tools/test_nccl.py
"""

import os
import torch
import torch.distributed as dist

def main():
    dist.init_process_group("nccl", timeout=__import__("datetime").timedelta(seconds=30))
    rank       = dist.get_rank()
    world_size = dist.get_world_size()
    device     = torch.device(f"cuda:{rank % torch.cuda.device_count()}")

    print(f"[rank {rank}/{world_size}] init OK | GPU: {torch.cuda.get_device_name(device)}", flush=True)

    # Test 1: all_reduce
    t = torch.ones(1024, device=device)
    dist.all_reduce(t)
    assert t[0].item() == world_size, f"all_reduce wrong: {t[0].item()} != {world_size}"
    print(f"[rank {rank}] all_reduce OK", flush=True)

    # Test 2: broadcast
    t2 = torch.zeros(1024, device=device)
    if rank == 0:
        t2.fill_(42.0)
    dist.broadcast(t2, src=0)
    assert t2[0].item() == 42.0, f"broadcast wrong: {t2[0].item()}"
    print(f"[rank {rank}] broadcast OK", flush=True)

    dist.barrier()
    if rank == 0:
        print(f"\nAlle {world_size} Ranks erfolgreich. NCCL funktioniert.\n", flush=True)

    dist.destroy_process_group()

if __name__ == "__main__":
    main()
