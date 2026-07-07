#!/bin/bash
# Stage 5: multi-node training
#
#   sbatch slurm/run_stage05.sh                     # 2 nodes x 4 GPUs = 8, tp=2 dp=4
#   PROFILE_MODE=nsys sbatch slurm/run_stage05.sh   # only node 0, one file per node
#   RESUME=1 sbatch slurm/run_stage05.sh            # resume from checkpoint
#
# What the profiles show (multi-node vs single-node):
#   nsys: inter-node all-reduce latency vs NVLink all-reduce. Gaps between the
#         end of one forward and the start of the next show whether NCCL comm is
#         blocking the critical path. NCCL_DEBUG=INFO -> nccl.log for IB issues.

#SBATCH --job-name=stage05_multinode
#SBATCH --partition=rivulet
#SBATCH --nodes=2
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=32
#SBATCH --mem=128G
#SBATCH --time=01:00:00
#SBATCH --output=logs/stage05_%j.log
#SBATCH --error=logs/stage05_%j.err
# B: sends SIGUSR1 only to the batch shell, NOT the srun tasks. Without B:,
# torchrun would die with "User defined signal 1" before the handler below can
# shut srun down cleanly with SIGTERM.
#SBATCH --signal=B:SIGUSR1@90

mkdir -p logs checkpoints/stage5
source slurm/common.sh

NPROC_PER_NODE="${NPROC_PER_NODE:-4}"
TP_SIZE="${TP_SIZE:-2}"
MASTER_ADDR=$(scontrol show hostnames "$SLURM_NODELIST" | head -n 1)
MASTER_PORT="${MASTER_PORT:-29500}"

LAUNCH=$(build_launch_prefix)

PROFILE_ARGS=""
if [ "$PROFILE_MODE" != "none" ]; then
    PROFILE_ARGS="--profile_mode $PROFILE_MODE \
                  --profile_warmup $PROFILE_WARMUP \
                  --profile_steps  $PROFILE_STEPS"
fi

RESUME_FLAG=""
[ "${RESUME:-0}" = "1" ] && RESUME_FLAG="--resume"

# graceful shutdown on SIGUSR1 (the timeout warning)
handle_timeout() {
    echo "[stage05] SIGUSR1, saving checkpoint..."
    kill -TERM "$SRUN_PID" 2>/dev/null
    wait "$SRUN_PID"
}
trap handle_timeout SIGUSR1

# multi-node: srun launches torchrun on ALL nodes at once (1 task/node).
# --rdzv_endpoint instead of --master_addr + --node_rank: with the c10d backend
# each torchrun instance figures out its own node_rank from SLURM_PROCID.
# SLURM_JOB_ID as rdzv_id avoids collisions between parallel jobs.
srun torchrun \
    --nnodes="$SLURM_NNODES" \
    --nproc_per_node="$NPROC_PER_NODE" \
    --rdzv_id="$SLURM_JOB_ID" \
    --rdzv_backend=c10d \
    --rdzv_endpoint="${MASTER_ADDR}:${MASTER_PORT}" \
    stage_05_multi_node/train.py \
        --tp_size       "$TP_SIZE" \
        --n_embd        1024 \
        --n_head        16 \
        --n_layer       8 \
        --batch_size    8 \
        --grad_accum    2 \
        --max_iters     1000 \
        --eval_interval 100 \
        --ckpt_interval 500 \
        --ckpt_dir      checkpoints/stage5 \
        $RESUME_FLAG \
        $PROFILE_ARGS &

SRUN_PID=$!
wait "$SRUN_PID"
