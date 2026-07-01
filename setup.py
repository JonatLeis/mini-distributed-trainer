import os
import shutil
import sys
from setuptools import setup, find_packages
from torch.utils.cpp_extension import BuildExtension, CUDAExtension

# ── TMPDIR override (cluster /tmp is often full) ─────────────────────────────
# SLURM may pre-set TMPDIR=/tmp — we always override.
# nvcc, ptxas, gcc, g++, ld all respect the TMPDIR env var on Linux.
_tmpdir = os.path.join(os.path.expanduser("~"), "tmp")
os.makedirs(_tmpdir, exist_ok=True)
os.environ["TMPDIR"] = _tmpdir

# ── Host compiler selection for nvcc ─────────────────────────────────────────
# CUDA 12.1's nvcc cannot parse glibc 2.40 / GCC 14 system headers (Debian 13
# default). It needs g++ ≤ 12. We search for an older binary and pass it via
# -ccbin. Override-able via env: CUDA_HOST_CXX=/path/to/g++.
def _find_compat_gxx():
    env = os.environ.get("CUDA_HOST_CXX") or os.environ.get("HOST_CXX")
    if env and os.path.exists(env):
        return env
    # Versioned distro packages, newest compatible first
    for v in ("12", "11", "10", "9"):
        path = shutil.which(f"g++-{v}")
        if path:
            return path
    # Conda's compatibility toolchain (often ships with anaconda installs)
    for path in (
        "/opt/csg/anaconda/compiler_compat/g++",
        "/opt/csg/anaconda/compiler_compat/x86_64-conda-linux-gnu-g++",
        "/opt/csg/anaconda/compiler_compat/x86_64-conda_cos6-linux-gnu-g++",
    ):
        if os.path.exists(path):
            return path
    return None


_compat_gxx = _find_compat_gxx()
_nvcc_flags = [
    "-O3",
    "--use_fast_math",
    "-std=c++17",
    "-allow-unsupported-compiler",
    # BuildExtension auto-adds --expt-relaxed-constexpr and -c.
    # nvcc has no --tmpdir flag; TMPDIR env (set above) handles it.
]
if _compat_gxx:
    _nvcc_flags.append(f"-ccbin={_compat_gxx}")
    print(f"[setup.py] nvcc host compiler: {_compat_gxx}", file=sys.stderr)
else:
    print(
        "[setup.py] WARNING: no compatible g++ (≤ 12) found.\n"
        "  CUDA 12.1's nvcc cannot parse Debian 13's glibc/GCC-14 headers.\n"
        "  Install one of: g++-12, g++-11, g++-10\n"
        "  Or set CUDA_HOST_CXX=/path/to/older/g++ before running setup.",
        file=sys.stderr,
    )

setup(
    name="my_dist_training",
    version="0.1.0",
    packages=find_packages(),
    ext_modules=[
        CUDAExtension(
            name="dist_train_ext",
            sources=[
                "csrc/bindings.cpp",
                "csrc/fused_softmax.cu",
                "csrc/ring_allreduce.cu",
            ],
            extra_compile_args={
                # -Wno-dangling-reference suppresses spurious warnings from
                # PyTorch headers on g++ 13+.
                "cxx": ["-O3", "-std=c++17", "-Wno-dangling-reference"],
                "nvcc": _nvcc_flags,
            },
        )
    ],
    cmdclass={"build_ext": BuildExtension},
)
