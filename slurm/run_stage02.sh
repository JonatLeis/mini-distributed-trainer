#!/bin/bash
# Stage 2 — Data Parallelism (DDP)
#
# Normal:
#   sbatch slurm/run_stage02.sh
#
# Mit nsys:
#   PROFILE_MODE=nsys sbatch slurm/run_stage02.sh
#
# Was man in den Profilen sieht:
#   nsys: AllReduce-Balken auf der NCCL-Zeile. Sieht man Overlap
#         zwischen NCCL und backward? DDP pipelined Bucket-AllReduce
#         mit dem Backward-Pass — das sollte sichtbar sein.
#   Vergleich manual vs ddp: bei manual feuert AllReduce seriell
#   pro Parameter, bei ddp in Buckets → weniger Kommunikations-Overhead.

#SBATCH --job-name=stage02_dp
#SBATCH --partition=rivulet
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=00:30:00
#SBATCH --output=logs/stage02_%j.log
#SBATCH --error=logs/stage02_%j.err

mkdir -p logs
source slurm/common.sh

NPROC=${SLURM_GPUS_ON_NODE:-4}
LAUNCH=$(build_launch_prefix)

PROFILE_ARGS=""
if [ "$PROFILE_MODE" != "none" ]; then
    PROFILE_ARGS="--profile_mode $PROFILE_MODE \
                  --profile_warmup $PROFILE_WARMUP \
                  --profile_steps  $PROFILE_STEPS"
fi

# Manual mode zeigt die nackten AllReduce-Hooks
$LAUNCH torchrun \
    --standalone \
    --nproc_per_node="$NPROC" \
    stage_02_data_parallel/train.py \
        --mode       manual \
        --n_embd     512 \
        --n_head     8 \
        --n_layer    6 \
        --batch_size 16 \
        --max_iters  1000 \
        --eval_interval 100 \
        $PROFILE_ARGS

# Zum Vergleich DDP:
# --mode ddp
