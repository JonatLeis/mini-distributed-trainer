"""
Lazy JIT loader for the CUDA extension (fused softmax + ring all-reduce).

Why JIT instead of AOT (`python setup.py build_ext`)?
  - The setup phase never fails on toolchain incompatibility — the venv is
    always usable, even when nvcc can't build the extension on this host.
  - The extension is treated as truly optional: training works without it
    via the F.softmax fallback.
  - First call triggers a one-time build (~10-30 s) and caches the .so in
    ~/.cache/torch_extensions/; subsequent imports are instantaneous.

Caveat:
  JIT uses the SAME nvcc and the SAME system headers as AOT. If the host
  compiler is incompatible (e.g. CUDA 12.1's nvcc cannot parse Debian 13's
  glibc + g++-14 headers), JIT will fail too — just at first use instead of
  at install time. Set CUDA_HOST_CXX=/path/to/older/g++ to override.

Debug:
  DIST_TRAIN_EXT_VERBOSE=1  → print full ninja/nvcc build log
"""

from __future__ import annotations

import os
import sys
from functools import lru_cache
from pathlib import Path

_CSRC_DIR = Path(__file__).resolve().parent.parent / "csrc"


@lru_cache(maxsize=1)
def try_load_ext():
    """JIT-build (or load from cache) the CUDA extension.

    Returns the loaded module on success, or None if the build fails.
    Result is memoised so repeated calls don't re-attempt the build.
    """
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
        # CUDA 12.1 officially supports up to g++ 12; clusters running newer
        # GCC need this override (the version check is bypassed, but parser
        # incompatibilities may still cause failures — see module docstring).
        "-allow-unsupported-compiler",
    ]

    # If the user pointed us at a known-compatible host compiler, use it.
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
