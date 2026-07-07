#!/bin/bash
# Launch multi-node training via torchrun.
#
# Run on each node separately:
#   NODE 0:  bash stage_05_multi_node/launch.sh 0
#   NODE 1:  bash stage_05_multi_node/launch.sh 1
#
# Or in an SSH loop from node 0:
#   for i in 0 1; do
#     ssh node$i "cd /path/to/repo && bash stage_05_multi_node/launch.sh $i" &
#   done; wait

set -euo pipefail

# config
NODE_RANK="${1:-0}"          # passed as the first arg
NNODES="${NNODES:-2}"        # number of nodes
NPROC_PER_NODE="${NPROC_PER_NODE:-8}"   # GPUs per node
MASTER_ADDR="${MASTER_ADDR:-"10.0.0.1"}"  # IP/hostname of node 0
MASTER_PORT="${MASTER_PORT:-29500}"

# TP and model config
TP_SIZE="${TP_SIZE:-2}"     # must divide NPROC_PER_NODE
N_EMBD="${N_EMBD:-1024}"
N_HEAD="${N_HEAD:-16}"
N_LAYER="${N_LAYER:-24}"
BATCH="${BATCH:-8}"
GRAD_ACCUM="${GRAD_ACCUM:-4}"

# NCCL tuning: NVLink intra-node, InfiniBand inter-node
export NCCL_IB_DISABLE=0          # enable InfiniBand (0 = on)
export NCCL_NET_GDR_LEVEL=5       # GPUDirect RDMA: GPU writes straight to the NIC
export NCCL_SOCKET_IFNAME=eth0    # TCP fallback interface (switch to ib0 if needed)
export NCCL_DEBUG=WARN            # WARN | INFO (INFO to debug)
export NCCL_ASYNC_ERROR_HANDLING=1  # catch errors on their own thread

# CPU thread control
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1

# PyTorch tweaks
export TORCH_NCCL_AVOID_RECORD_STREAMS=1  # less CUDA memory fragmentation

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
