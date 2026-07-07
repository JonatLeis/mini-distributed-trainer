"""Lazy JIT loader for the CUDA extension (fused softmax + ring all-reduce).

JIT, not AOT, so a broken toolchain never bricks the venv: the extension is
optional and training falls back to F.softmax. First call builds and caches
the .so (~10-30s), later imports are free. Same nvcc as AOT though, so if the
host compiler is incompatible it still fails, just at first use instead of at
install. Point CUDA_HOST_CXX at an older g++ to override.
DIST_TRAIN_EXT_VERBOSE=1 dumps the build log.
"""

from __future__ import annotations

import os
import sys
from functools import lru_cache
from pathlib import Path

_CSRC_DIR = Path(__file__).resolve().parent.parent / "csrc"


@lru_cache(maxsize=1)
def try_load_ext():
    """Build (or load from cache) the extension. None on failure, memoised."""
    try:
        from torch.utils.cpp_extension import load
    except ImportError:
        return None

    sources = [
        str(_CSRC_DIR / "bindings.cpp"),
        str(_CSRC_DIR / "fused_softmax.cu"),
        str(_CSRC_DIR / "ring_allreduce.cu"),
    ]

    nvcc_flags = [
        "-O3",
        "--use_fast_math",
        # CUDA 12.1 only blesses up to g++ 12; newer GCC needs this to skip the
        # version check (parser mismatches can still bite, see module docstring).
        "-allow-unsupported-compiler",
    ]

    # honor an explicit compatible host compiler if given
    host_cxx = os.environ.get("CUDA_HOST_CXX") or os.environ.get("HOST_CXX")
    if host_cxx and Path(host_cxx).exists():
        nvcc_flags.append(f"-ccbin={host_cxx}")

    verbose = bool(int(os.environ.get("DIST_TRAIN_EXT_VERBOSE", "0")))

    try:
        return load(
            name="dist_train_ext",
            sources=sources,
            extra_cuda_cflags=nvcc_flags,
            extra_cflags=["-O3", "-std=c++17", "-Wno-dangling-reference"],
            verbose=verbose,
        )
    except Exception as e:
        if verbose:
            print(f"[cuda_ext] JIT build failed: {e}", file=sys.stderr)
        return None
