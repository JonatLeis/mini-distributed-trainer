#!/bin/bash
# Stage 4 — Tensor Parallelism + Data Parallelism
#
# 4 GPUs (tp=2, dp=2):
#   sbatch slurm/run_stage04.sh
#
# 8 GPUs (tp=2, dp=4):
#   sbatch --gres=gpu:8 slurm/run_stage04.sh
#
# Mit nsys:
#   PROFILE_MODE=nsys TP_SIZE=2 sbatch --gres=gpu:8 slurm/run_stage04.sh
#
# Was man in den Profilen sieht:
#   nsys: zwei verschiedene AllReduce-Farben (wenn NVTX korrekt annotiert):
#         "comm/tp_allreduce"  →  klein (Aktivierungen, innerhalb Node)
#         "comm/dp_allreduce"  →  größer (Gradienten, über mehr Ranks)
#         Timing-Verhältnis zeigt welche Parallelisierungsart dominiert.

#SBATCH --job-name=stage04_tp_dp
#SBATCH --partition=rivulet
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=00:30:00
#SBATCH --output=logs/stage04_%j.log
#SBATCH --error=logs/stage04_%j.err

mkdir -p logs
source slurm/common.sh

NPROC=${SLURM_GPUS_ON_NODE:-4}
TP_SIZE="${TP_SIZE:-2}"          # dp_size = NPROC / TP_SIZE
LAUNCH=$(build_launch_prefix)

PROFILE_ARGS=""
if [ "$PROFILE_MODE" != "none" ]; then
    PROFILE_ARGS="--profile_mode $PROFILE_MODE \
                  --profile_warmup $PROFILE_WARMUP \
                  --profile_steps  $PROFILE_STEPS"
fi

$LAUNCH torchrun \
    --standalone \
    --nproc_per_node="$NPROC" \
    stage_04_tp_dp/train.py \
        --tp_size    "$TP_SIZE" \
        --n_embd     1024 \
        --n_head     16 \
        --n_layer    8 \
        --batch_size 8 \
        --max_iters  1000 \
        --eval_interval 100 \
        $PROFILE_ARGS
