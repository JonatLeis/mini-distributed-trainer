#!/bin/bash
# Shared environment for all SLURM jobs. `source slurm/common.sh` in each job
# script.
#
# Cluster-specific vars have defaults, override via sbatch --export:
#   sbatch --export=ALL,CUDA_MODULE=cuda/12.4 slurm/run_stage01.sh

# CUDA paths (Spack, no module system on this cluster). CUDA 12.1.1 to match the
# installed PyTorch cu121 wheel. At runtime we only need the .so libs, not nvcc,
# but bin/ has to be on PATH so nsys/ncu/nvcc are findable for profiling.
_CUDA_SPACK="/opt/csg/spack/opt/spack/linux-debian13-x86_64/none-none/cuda-12.1.1-beg6qe6p7pavx42tum5gcukp2hx52hl6"
export LD_LIBRARY_PATH="${_CUDA_SPACK}/lib64:${LD_LIBRARY_PATH:-}"
export PATH="${_CUDA_SPACK}/bin:${PATH}"

# Host compiler for nvcc (the extension JIT). CUDA 12.1's nvcc frontend can't
# parse Debian 13's default g++-14 headers (C++23 bf16 literals, glibc _Float32
# types), it wants g++ <= 12. Debian ships gcc-12 but no g++-12; Spack has a full
# gcc-12. Without this override the fused_softmax build fails.
# Override with: CUDA_HOST_CXX=/path/g++ source slurm/common.sh
if [ -z "${CUDA_HOST_CXX:-}" ]; then
    for _gxx in \
        /opt/csg/spack/opt/spack/linux-debian13-x86_64/*/gcc-12.*/bin/g++ \
        /opt/csg/spack/opt/spack/linux-debian13-x86_64/*/gcc-11.*/bin/g++; do
        if [ -x "$_gxx" ]; then
            export CUDA_HOST_CXX="$_gxx"
            break
        fi
    done
fi

VENV_DIR="${VENV_DIR:-$(pwd)/.venv}"

if [ -f "$VENV_DIR/bin/activate" ]; then
    source "$VENV_DIR/bin/activate"
else
    echo "[common.sh] WARNING: $VENV_DIR not found."
    echo "            Run once: bash setup_cluster.sh"
    exit 1
fi

# NCCL tuning. Cluster-specific fixes for the VMware virtualization on rivulet:
#
# 1. disable PCIe P2P: can_device_access_peer returns true, but the P2P transfer
#    physically doesn't work under VMware, so NCCL hangs building the
#    communicator for ranks 2+3 (tested and confirmed). It falls back to host
#    shared memory, which works.
export NCCL_P2P_DISABLE="${NCCL_P2P_DISABLE:-1}"

# 2. disable IB RDMA: the libvmw_pvrdma driver is missing and causes timeouts.
export NCCL_IB_DISABLE="${NCCL_IB_DISABLE:-1}"

# 3. pin the TCP interface to eno1 (ethernet, 147.142.43.x). For stage 5
#    (multi-node) you may need to switch to ibp194s0 (IPoIB, 10.20.0.x).
export NCCL_SOCKET_IFNAME="${NCCL_SOCKET_IFNAME:-eno1}"

# WARN for normal runs, INFO to debug connection problems
export NCCL_DEBUG="${NCCL_DEBUG:-WARN}"

# catch errors on their own thread (renamed var since PyTorch 2.x)
export TORCH_NCCL_ASYNC_ERROR_HANDLING=1
# avoids memory fragmentation on long runs
export TORCH_NCCL_AVOID_RECORD_STREAMS=1

# CPU control
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-1}"

# profiling defaults, overridden by the job scripts when PROFILE_MODE is set
PROFILE_MODE="${PROFILE_MODE:-none}"   # none | nsys | ncu
PROFILE_WARMUP="${PROFILE_WARMUP:-5}"
PROFILE_STEPS="${PROFILE_STEPS:-5}"
PROFILE_RANK="${PROFILE_RANK:-0}"     # which rank ncu profiles

# where profiles land
PROFILE_DIR="${PROFILE_DIR:-profiles/${SLURM_JOB_ID:-local}}"
mkdir -p "$PROFILE_DIR"

# builds the torchrun prefix: "" | "nsys profile ..." | "ncu ..."
# usage: CMD=$(build_launch_prefix); $CMD torchrun ...
build_launch_prefix() {
    # full paths to nsys/ncu, robust against PATH changes in SLURM subshells.
    # default is the newer nsys from nvhpc-25.11 (nsys 13.0); the older one from
    # cuda-12.1.1 (nsys 2023.1.2) has a different flag set.
    # override via env: NSYS_BIN=/path PROFILE_MODE=nsys sbatch ...
    local _NSYS_NVHPC="/opt/csg/spack/opt/spack/linux-debian13-x86_64/none-none/nvhpc-25.11-52yjswzgowergs5zktuskguoiqpczpmp/Linux_x86_64/25.11/profilers/13.0/Nsight_Systems/target-linux-x64/nsys"
    local _NCU_NVHPC="/opt/csg/spack/opt/spack/linux-debian13-x86_64/none-none/nvhpc-25.11-52yjswzgowergs5zktuskguoiqpczpmp/Linux_x86_64/25.11/profilers/13.0/Nsight_Compute/ncu"
    local NSYS_BIN="${NSYS_BIN:-$_NSYS_NVHPC}"
    local NCU_BIN="${NCU_BIN:-$_NCU_NVHPC}"

    case "$PROFILE_MODE" in
    nsys)
        # hard-fail with a clear message instead of a silent fallback
        if [ ! -x "$NSYS_BIN" ]; then
            >&2 echo "[common.sh] ERROR: nsys not executable at '$NSYS_BIN'"
            >&2 echo "            Point NSYS_BIN at another binary, e.g.:"
            >&2 echo "            NSYS_BIN=${_CUDA_SPACK}/bin/nsys PROFILE_MODE=nsys sbatch ..."
            exit 1
        fi
        # debug: which version are we actually using?
        >&2 echo "[common.sh] nsys binary : $NSYS_BIN"
        >&2 "$NSYS_BIN" --version 2>&1 | head -n1 | sed 's/^/[common.sh]   /' >&2

        # --capture-range=cudaProfilerApi records only between
        #   cudaProfilerStart() and cudaProfilerStop().
        # child processes (torchrun workers) are profiled by default on every
        # nsys version, no --target-processes needed.
        # %q{SLURM_NODEID}: one file per node when run under srun.
        # --trace=cuda,nvtx,osrt catches NCCL calls via cuda+nvtx (since nsys
        #   2024+ 'nccl' isn't its own trace value; NCCL emits its own NVTX
        #   ranges that come along here automatically).
        echo "$NSYS_BIN profile \
            --trace=cuda,nvtx,osrt \
            --capture-range=cudaProfilerApi \
            --capture-range-end=stop \
            --force-overwrite=true \
            --output=${PROFILE_DIR}/nsys_%q{SLURM_JOB_ID}_node%q{SLURM_NODEID}"
        ;;
    ncu)
        if [ ! -x "$NCU_BIN" ]; then
            >&2 echo "[common.sh] ERROR: ncu not executable at '$NCU_BIN'"
            exit 1
        fi
        >&2 echo "[common.sh] ncu binary  : $NCU_BIN"
        # ncu replays each kernel several times (very slow!).
        # --set full: all metrics (slower than --set default).
        echo "$NCU_BIN \
            --set full \
            --capture-range=cudaProfilerApi \
            --force-overwrite=true \
            --output=${PROFILE_DIR}/ncu_%q{SLURM_JOB_ID}"
        ;;
    *)
        echo ""
        ;;
    esac
}

echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo "  Job-ID      : ${SLURM_JOB_ID:-local}"
echo "  Node        : $(hostname)"
echo "  PROFILE_MODE: $PROFILE_MODE"
[ "$PROFILE_MODE" != "none" ] && echo "  PROFILE_DIR : $PROFILE_DIR"
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
