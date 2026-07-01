#!/bin/bash
# Correctness tests for TP and DP implementations.
#
# Submits both tests as separate SLURM jobs (1 node, 2 GPUs each).
#
# Usage:
#   bash tests/run_tests.sh
#   bash tests/run_tests.sh tp        # TP only
#   bash tests/run_tests.sh dp        # DP only
#   bash tests/run_tests.sh softmax   # fused-softmax kernel only (1 GPU)
#
# Logs: logs/test_<name>_<JOB_ID>.log
# Exit code from each job is propagated — non-zero means FAILED.

set -euo pipefail
mkdir -p logs

MODE="${1:-all}"

run_tp() {
    echo "Submitting TP correctness test..."
    sbatch --wait \
        --job-name=test_tp \
        --partition=rivulet \
        --nodes=1 \
        --ntasks=1 \
        --gres=gpu:2 \
        --cpus-per-task=8 \
        --mem=32G \
        --time=00:10:00 \
        --output=logs/test_tp_%j.log \
        --error=logs/test_tp_%j.err \
        --wrap="bash -c 'source slurm/common.sh && torchrun --standalone --nproc_per_node=2 tests/test_tp_correctness.py'"
    echo "TP test done — see logs/test_tp_*.log"
}

run_dp() {
    echo "Submitting DP correctness test..."
    sbatch --wait \
        --job-name=test_dp \
        --partition=rivulet \
        --nodes=1 \
        --ntasks=1 \
        --gres=gpu:2 \
        --cpus-per-task=8 \
        --mem=32G \
        --time=00:10:00 \
        --output=logs/test_dp_%j.log \
        --error=logs/test_dp_%j.err \
        --wrap="bash -c 'source slurm/common.sh && torchrun --standalone --nproc_per_node=2 tests/test_dp_correctness.py'"
    echo "DP test done — see logs/test_dp_*.log"
}

run_softmax() {
    echo "Submitting fused-softmax correctness test..."
    sbatch --wait \
        --job-name=test_softmax \
        --partition=rivulet \
        --nodes=1 \
        --ntasks=1 \
        --gres=gpu:1 \
        --cpus-per-task=4 \
        --mem=16G \
        --time=00:10:00 \
        --output=logs/test_softmax_%j.log \
        --error=logs/test_softmax_%j.err \
        --wrap="bash -c 'source slurm/common.sh && python tests/test_fused_softmax.py'"
    echo "Softmax test done — see logs/test_softmax_*.log"
}

case "$MODE" in
    tp)      run_tp ;;
    dp)      run_dp ;;
    softmax) run_softmax ;;
    all)     run_tp; run_dp; run_softmax ;;
    *)       echo "Usage: $0 [tp|dp|softmax|all]"; exit 1 ;;
esac

echo "All requested tests completed."
