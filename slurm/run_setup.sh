#!/bin/bash
# One-off setup job: builds .venv + the CUDA extension on the compute node.
#
#   sbatch slurm/run_setup.sh
# Logs: logs/setup_<JOB_ID>.log

#SBATCH --job-name=setup_env
#SBATCH --partition=rivulet
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:30:00
#SBATCH --output=logs/setup_%j.log
#SBATCH --error=logs/setup_%j.err

mkdir -p logs
cd "${SLURM_SUBMIT_DIR:?SLURM_SUBMIT_DIR is not set}"

# CUDA 12.1.1 from Spack (A30 = sm_80, matches the PyTorch cu121 wheel)
CUDA_HOME_SPACK="/opt/csg/spack/opt/spack/linux-debian13-x86_64/none-none/cuda-12.1.1-beg6qe6p7pavx42tum5gcukp2hx52hl6"
export CUDA_HOME="$CUDA_HOME_SPACK"
export PATH="$CUDA_HOME/bin:$PATH"
export LD_LIBRARY_PATH="$CUDA_HOME/lib64:${LD_LIBRARY_PATH:-}"
export CUDA_VERSION="12.1"

echo "Project root : $(pwd)"
echo "Python       : $(python3 --version 2>&1)"
echo "nvcc         : $(nvcc --version 2>&1 | grep release || echo 'not found')"

bash setup_cluster.sh
