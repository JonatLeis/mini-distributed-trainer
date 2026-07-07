#!/bin/bash
# Builds the python env on the cluster without a module system.
#
# Run once inside a SLURM job (not on the login node):
#   sbatch slurm/run_setup.sh
# After that any job activates it via `source .venv/bin/activate`.
#
# Optional env vars:
#   PYTHON        python binary            (default: python3)
#   CUDA_VERSION  e.g. "12.4"              (default: detected from nvidia-smi)
#   TORCH_VERSION PyTorch version          (default: 2.4.0)
#   VENV_DIR      venv path                (default: .venv)
#
# Optional at runtime:
#   DIST_TRAIN_EXT_VERBOSE=1    show the nvcc JIT build log on first model import
#   CUDA_HOST_CXX=/path/g++-12  use an alternate host compiler for nvcc

set -euo pipefail

PYTHON="${PYTHON:-python3}"
VENV_DIR="${VENV_DIR:-.venv}"
TORCH_VERSION="${TORCH_VERSION:-2.4.0}"

# figure out the CUDA version from the driver
detect_cuda_version() {
    if [ -n "${CUDA_VERSION:-}" ]; then
        echo "$CUDA_VERSION"; return
    fi

    # no nvidia-smi means no GPU, so CPU build
    command -v nvidia-smi &>/dev/null || { echo ""; return; }

    # try 1: the structured query field, but some drivers return
    # "[Not Supported]" or nothing for cuda_version
    local ver
    ver=$(nvidia-smi --query-gpu=cuda_version --format=csv,noheader 2>/dev/null \
          | head -n1 | grep -oP '[0-9]+\.[0-9]+')
    [ -n "$ver" ] && { echo "$ver"; return; }

    # try 2: scrape the plain-text "CUDA Version: 12.x" header
    ver=$(nvidia-smi 2>/dev/null | grep -oP 'CUDA Version:\s*\K[0-9]+\.[0-9]+' | head -n1)
    [ -n "$ver" ] && { echo "$ver"; return; }

    # try 3: GPU present but version unreadable. NEVER silently fall to CPU,
    # that would drop NCCL from the build. Safe, broadly compatible default
    # (matches this cluster's Spack CUDA 12.1.1).
    echo "12.1"
}

# map CUDA version to a PyTorch wheel index
cuda_to_wheel_tag() {
    local ver="$1"
    # empty string means no CUDA found
    [ -z "$ver" ] && { echo "cpu"; return; }
    case "$ver" in
        12.4*|12.5*|12.6*|12.7*|12.8*|12.9*|13.*) echo "cu124" ;;
        12.1*|12.2*|12.3*)                          echo "cu121" ;;
        11.8*)                                      echo "cu118" ;;
        *)                                          echo "cu124" ;;  # fallback
    esac
}

CUDA_VER=$(detect_cuda_version)
WHEEL_TAG=$(cuda_to_wheel_tag "$CUDA_VER")
TORCH_INDEX="https://download.pytorch.org/whl/${WHEEL_TAG}"

# a CPU wheel has NO NCCL, so dist.init_process_group(backend="nccl") dies with
# "Distributed package doesn't have NCCL built in". Bail hard rather than build a
# useless env. Force it anyway with:
#   TORCH_INDEX_ALLOW_CPU=1 CUDA_VERSION=cpu bash setup_cluster.sh
if [ "$WHEEL_TAG" = "cpu" ] && [ "${TORCH_INDEX_ALLOW_CPU:-0}" != "1" ]; then
    echo "[setup] ERROR: wheel tag = cpu, no NCCL, GPU training impossible." >&2
    echo "        No GPU/CUDA detected. Run setup on a GPU node (SLURM job)"  >&2
    echo "        or force a CUDA version, e.g.:"                             >&2
    echo "            CUDA_VERSION=12.1 bash setup_cluster.sh"                >&2
    exit 1
fi

echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo "  Setup my_dist_training_framework"
echo "  Python      : $($PYTHON --version 2>&1)"
echo "  CUDA        : ${CUDA_VER:-not found}"
echo "  Wheel tag   : $WHEEL_TAG"
echo "  Torch       : $TORCH_VERSION"
echo "  Venv        : $VENV_DIR"
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"

# create the virtualenv
if [ ! -d "$VENV_DIR" ]; then
    echo "[1/5] Creating venv in $VENV_DIR ..."
    "$PYTHON" -m venv "$VENV_DIR"
else
    echo "[1/5] Venv $VENV_DIR already exists, skipping."
fi

source "$VENV_DIR/bin/activate"
pip install --upgrade pip --quiet

# install PyTorch
echo "[2/5] Installing PyTorch $TORCH_VERSION ($WHEEL_TAG) ..."
pip install \
    "torch==${TORCH_VERSION}" \
    --index-url "$TORCH_INDEX" \
    --quiet

# other deps. ninja is the build backend for torch.utils.cpp_extension.load();
# without it the fused_softmax JIT dies with "Ninja is required to load C++
# extensions".
echo "[3/5] Installing numpy + ninja ..."
pip install numpy ninja --quiet

# CUDA extension: JIT, not AOT. We don't build it here with setup.py build_ext;
# it gets JIT-compiled on first model import via cpp_extension.load() and cached
# in ~/.cache/torch_extensions/. So setup never dies on a compiler mismatch
# (Debian 13's g++-14 doesn't work with CUDA 12.1 and no g++-12 in PATH), the
# extension stays truly optional (build fails -> silent F.softmax fallback), and
# only the first run pays the ~10-30s build. See core/cuda_ext.py.
echo "[4/5] CUDA extension is JIT-compiled on first training run."
echo "      (see core/cuda_ext.py, auto-falls back to F.softmax on build error)"
echo "      Optional dry run: python -c 'from core.cuda_ext import try_load_ext; print(try_load_ext())'"

# quick smoke test
echo "[5/5] Smoke test ..."
python -c "
import torch
print(f'  torch {torch.__version__}')
print(f'  CUDA  {torch.version.cuda}')
print(f'  GPU   {torch.cuda.get_device_name(0)}' if torch.cuda.is_available() else '  GPU   (not available)')
print('  fused_softmax: JIT, built on first training run.')
"

echo ""
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo "  Setup done."
echo "  Activate: source $VENV_DIR/bin/activate"
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
