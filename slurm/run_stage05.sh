#!/bin/bash
# Stage 5 — Multi-Node Training
#
# 2 Nodes × 4 GPUs = 8 GPUs (tp=2, dp=4):
#   sbatch slurm/run_stage05.sh
#
# Mit nsys (nur Node 0 profiliert — per-Node separate Dateien):
#   PROFILE_MODE=nsys sbatch slurm/run_stage05.sh
#
# Resume nach Checkpoint:
#   RESUME=1 sbatch slurm/run_stage05.sh
#
# Was man in den Profilen sieht (Multi-Node vs Single-Node):
#   nsys: inter-Node AllReduce-Latenz vs NVLink-AllReduce.
#         Lücken zwischen forward-Ende und nächstem forward-Start zeigen
#         ob NCCL-Kommunikation den kritischen Pfad blockiert.
#         NCCL_DEBUG=INFO → nccl.log für Diagnose von IB-Problemen.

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
# B: → SIGUSR1 nur an die Batch-Shell schicken, NICHT an die srun-Tasks selbst.
# Ohne B: würde torchrun direkt mit "User defined signal 1" sterben bevor der
# Handler unten den srun ordentlich mit SIGTERM herunterfahren kann.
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

# Graceful shutdown bei SIGUSR1 (Timeout-Warnung)
handle_timeout() {
    echo "[stage05] SIGUSR1 — Checkpoint wird gespeichert..."
    kill -TERM "$SRUN_PID" 2>/dev/null
    wait "$SRUN_PID"
}
trap handle_timeout SIGUSR1

# Multi-Node: srun startet torchrun auf ALLEN Nodes gleichzeitig (1 Task/Node).
# --rdzv_endpoint statt --master_addr + --node_rank: beim c10d-Backend
# ermittelt jede torchrun-Instanz ihre node_rank selbst über SLURM_PROCID.
# SLURM_JOB_ID als rdzv_id verhindert Kollisionen bei parallelen Jobs.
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
