#!/bin/bash
# Stage 2: data parallelism (DDP)
#
#   sbatch slurm/run_stage02.sh
#   PROFILE_MODE=nsys sbatch slurm/run_stage02.sh
#
# What the profiles show:
#   nsys: all-reduce bars on the NCCL row. Any overlap between NCCL and backward?
#         DDP pipelines its bucketed all-reduce with the backward pass, so it
#         should be visible.
#   manual vs ddp: manual fires all-reduce serially per param, ddp in buckets ->
#   less comm overhead.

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

# manual mode shows the bare all-reduce hooks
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

# for comparison, DDP:
# --mode ddp
