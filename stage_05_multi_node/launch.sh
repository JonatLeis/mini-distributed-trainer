#!/bin/bash
# Startet Multi-Node Training via torchrun.
#
# Auf jeder Node einzeln ausführen:
#   NODE 0:  bash stage_05_multi_node/launch.sh 0
#   NODE 1:  bash stage_05_multi_node/launch.sh 1
#
# Oder in einem SSH-Loop von Node 0:
#   for i in 0 1; do
#     ssh node$i "cd /path/to/repo && bash stage_05_multi_node/launch.sh $i" &
#   done; wait

set -euo pipefail

# ── Konfiguration ──────────────────────────────────────────────
NODE_RANK="${1:-0}"          # Wird als erstes Argument übergeben
NNODES="${NNODES:-2}"        # Anzahl Nodes
NPROC_PER_NODE="${NPROC_PER_NODE:-8}"   # GPUs pro Node
MASTER_ADDR="${MASTER_ADDR:-"10.0.0.1"}"  # IP/Hostname von Node 0
MASTER_PORT="${MASTER_PORT:-29500}"

# TP- und Modell-Konfiguration
TP_SIZE="${TP_SIZE:-2}"     # muss NPROC_PER_NODE teilen
N_EMBD="${N_EMBD:-1024}"
N_HEAD="${N_HEAD:-16}"
N_LAYER="${N_LAYER:-24}"
BATCH="${BATCH:-8}"
GRAD_ACCUM="${GRAD_ACCUM:-4}"

# ── NCCL-Tuning ────────────────────────────────────────────────
# NVLink für intra-node, InfiniBand für inter-node
export NCCL_IB_DISABLE=0          # InfiniBand aktivieren (0 = aktiviert)
export NCCL_NET_GDR_LEVEL=5       # GPU Direct RDMA: GPU schreibt direkt in NIC
export NCCL_SOCKET_IFNAME=eth0    # TCP-Fallback Interface (ggf. auf ib0 ändern)
export NCCL_DEBUG=WARN            # WARN | INFO (INFO für Debugging)
export NCCL_ASYNC_ERROR_HANDLING=1  # Fehler in eigenem Thread abfangen

# CPU-Thread-Kontrolle
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1

# PyTorch-Optimierungen
export TORCH_NCCL_AVOID_RECORD_STREAMS=1  # reduziert CUDA Memory-Fragmentierung

echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo "  Multi-Node Launch"
echo "  Node rank   : $NODE_RANK / $NNODES"
echo "  Master      : $MASTER_ADDR:$MASTER_PORT"
echo "  GPUs/Node   : $NPROC_PER_NODE"
echo "  Total GPUs  : $((NNODES * NPROC_PER_NODE))"
echo "  TP size     : $TP_SIZE"
echo "  DP size     : $(( NNODES * NPROC_PER_NODE / TP_SIZE ))"
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"

torchrun \
    --nnodes="$NNODES" \
    --nproc_per_node="$NPROC_PER_NODE" \
    --node_rank="$NODE_RANK" \
    --master_addr="$MASTER_ADDR" \
    --master_port="$MASTER_PORT" \
    --rdzv_backend=c10d \
    stage_05_multi_node/train.py \
        --tp_size "$TP_SIZE" \
        --n_embd "$N_EMBD" \
        --n_head "$N_HEAD" \
        --n_layer "$N_LAYER" \
        --batch_size "$BATCH" \
        --grad_accum "$GRAD_ACCUM" \
        --max_iters 10000 \
        --eval_interval 100 \
        --ckpt_interval 1000 \
        --ckpt_dir "checkpoints/stage5"
