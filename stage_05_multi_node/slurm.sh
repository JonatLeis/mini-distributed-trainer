#!/bin/bash
# SLURM job script for multi-node training.
# Typical HPC cluster setup (Aleph Alpha, Juelich, NVIDIA DGX SuperPOD, ...).
#
#   sbatch stage_05_multi_node/slurm.sh
# Watch it: squeue -u $USER  /  tail -f logs/train_%j.log

# SLURM directives
#SBATCH --job-name=dist_train_tp_dp
#SBATCH --nodes=2                    # number of nodes
#SBATCH --ntasks-per-node=1          # 1 torchrun per node (spawns N GPUs itself)
#SBATCH --gres=gpu:8                 # 8 GPUs per node
#SBATCH --cpus-per-task=64           # CPU cores for DataLoader workers etc.
#SBATCH --mem=256G                   # RAM per node
#SBATCH --time=04:00:00              # wall limit HH:MM:SS
#SBATCH --partition=gpu              # partition (cluster-dependent)
#SBATCH --output=logs/train_%j.log   # stdout -> file (%j = job id)
#SBATCH --error=logs/train_%j.err    # stderr
#SBATCH --signal=SIGUSR1@90          # signal 90s before timeout (for checkpoint)

mkdir -p logs

# environment
module load cuda/12.1          # adjust as needed
module load nccl/2.18
source .venv/bin/activate

# NCCL tuning
export NCCL_IB_DISABLE=0
export NCCL_NET_GDR_LEVEL=5
export NCCL_SOCKET_IFNAME=ib0  # InfiniBand interface (on ethernet: eth0)
export NCCL_DEBUG=WARN
export NCCL_ASYNC_ERROR_HANDLING=1
export OMP_NUM_THREADS=1
export TORCH_NCCL_AVOID_RECORD_STREAMS=1

# node coordinates (set by SLURM)
# SLURM_NODELIST: "node[01-02]", SLURM_NODEID: 0 on node 0, 1 on node 1
MASTER_ADDR=$(scontrol show hostnames "$SLURM_NODELIST" | head -n 1)
MASTER_PORT=29500
NODE_RANK=$SLURM_NODEID
NNODES=$SLURM_NNODES
NPROC_PER_NODE=$(echo "$SLURM_GRES" | grep -oP 'gpu:\K[0-9]+')

echo "SLURM job id   : $SLURM_JOB_ID"
echo "Node           : $NODE_RANK / $NNODES"
echo "Master         : $MASTER_ADDR:$MASTER_PORT"
echo "GPUs/Node      : $NPROC_PER_NODE"

# graceful checkpoint on SIGUSR1 (the timeout warning). torchrun forwards the
# signal to all workers; train.py saves a checkpoint and exits cleanly.
handle_timeout() {
    echo "SIGUSR1 received, saving checkpoint..."
    # torchrun sends SIGTERM to the workers -> checkpoint logic in train.py kicks in
    kill -TERM "$TORCHRUN_PID"
    wait "$TORCHRUN_PID"
}
trap handle_timeout SIGUSR1

# start training
torchrun \
    --nnodes="$NNODES" \
    --nproc_per_node="$NPROC_PER_NODE" \
    --node_rank="$NODE_RANK" \
    --master_addr="$MASTER_ADDR" \
    --master_port="$MASTER_PORT" \
    --rdzv_backend=c10d \
    stage_05_multi_node/train.py \
        --tp_size 2 \
        --n_embd 1024 \
        --n_head 16 \
        --n_layer 24 \
        --batch_size 8 \
        --grad_accum 4 \
        --max_iters 50000 \
        --eval_interval 100 \
        --ckpt_interval 1000 \
        --ckpt_dir "checkpoints/stage5" \
        ${RESUME_FLAG:-} &

TORCHRUN_PID=$!
wait "$TORCHRUN_PID"
