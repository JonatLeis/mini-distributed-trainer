#!/bin/bash
# Stage 3 — Tensor Parallelism
#
# Normal (4 GPUs, tp_size=4):
#   sbatch slurm/run_stage03.sh
#
# Mit nsys:
#   PROFILE_MODE=nsys sbatch slurm/run_stage03.sh
#
# Was man in den Profilen sieht:
#   nsys: 2 AllReduce pro Transformer-Block (nach Attention + MLP).
#         NVTX-Ranges "comm/tp_allreduce" liegen direkt über den
#         ncclAllReduce-Kerneln.
#         Frage: Wie groß ist der AllReduce-Anteil an der Gesamtzeit?
#         Wenn er >20% ist → tp_size zu hoch für das Modell.
#   ncu:  ColumnParallelLinear matmul: kleiner als Baseline?
#         Roofline zeigt ob wir noch compute-bound sind.

#SBATCH --job-name=stage03_tp
#SBATCH --partition=rivulet
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=00:30:00
#SBATCH --output=logs/stage03_%j.log
#SBATCH --error=logs/stage03_%j.err

mkdir -p logs
source slurm/common.sh

NPROC=${SLURM_GPUS_ON_NODE:-4}
TP_SIZE="${TP_SIZE:-$NPROC}"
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
    stage_03_tensor_parallel/train.py \
        --tp_size    "$TP_SIZE" \
        --n_embd     1024 \
        --n_head     16 \
        --n_layer    8 \
        --batch_size 16 \
        --max_iters  1000 \
        --eval_interval 100 \
        $PROFILE_ARGS
