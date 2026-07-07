#!/bin/bash
# Stage 1: single-GPU baseline
#
#   sbatch slurm/run_stage01.sh
#   PROFILE_MODE=nsys sbatch slurm/run_stage01.sh
#   PROFILE_MODE=ncu  sbatch slurm/run_stage01.sh   # fused_softmax vs F.softmax
#
# What the profiles show:
#   nsys: kernel timeline, how long fwd/bwd/optimizer take, whether data loading
#         is a bottleneck (gaps between CUDA kernels).
#   ncu:  roofline of fused_softmax, is it near the memory-bandwidth limit? how
#         high is SM utilization?

#SBATCH --job-name=stage01_baseline
#SBATCH --partition=rivulet
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=00:30:00
#SBATCH --output=logs/stage01_%j.log
#SBATCH --error=logs/stage01_%j.err

mkdir -p logs
source slurm/common.sh

LAUNCH=$(build_launch_prefix)

PROFILE_ARGS=""
if [ "$PROFILE_MODE" != "none" ]; then
    PROFILE_ARGS="--profile_mode $PROFILE_MODE \
                  --profile_warmup $PROFILE_WARMUP \
                  --profile_steps  $PROFILE_STEPS"
fi

$LAUNCH python stage_01_baseline/train.py \
    --device    cuda:0 \
    --n_embd    512 \
    --n_head    8 \
    --n_layer   6 \
    --context_len 256 \
    --batch_size  32 \
    --max_iters   1000 \
    --eval_interval 100 \
    $PROFILE_ARGS
