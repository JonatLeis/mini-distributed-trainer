#!/bin/bash
# Einmaliger Setup-Job: baut .venv + CUDA-Extension auf dem Compute-Node.
#
# Ausführen:
#   sbatch slurm/run_setup.sh
#
# Logs:
#   logs/setup_<JOB_ID>.log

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
cd "${SLURM_SUBMIT_DIR:?SLURM_SUBMIT_DIR ist nicht gesetzt}"

# ── CUDA 12.1.1 aus Spack (A30 = sm_80, kompatibel mit PyTorch cu121-Wheel) ──
CUDA_HOME_SPACK="/opt/csg/spack/opt/spack/linux-debian13-x86_64/none-none/cuda-12.1.1-beg6qe6p7pavx42tum5gcukp2hx52hl6"
export CUDA_HOME="$CUDA_HOME_SPACK"
export PATH="$CUDA_HOME/bin:$PATH"
export LD_LIBRARY_PATH="$CUDA_HOME/lib64:${LD_LIBRARY_PATH:-}"
export CUDA_VERSION="12.1"

echo "Projekt-Root : $(pwd)"
echo "Python       : $(python3 --version 2>&1)"
echo "nvcc         : $(nvcc --version 2>&1 | grep release || echo 'nicht gefunden')"

bash setup_cluster.sh
