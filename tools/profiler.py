"""Profiling helper for nsys and ncu.

nsys is the timeline: when kernels / NCCL ops / copies run, good for overlap,
idle time, all-reduce cost. ncu is per-kernel detail: roofline, occupancy,
bandwidth, good for asking whether a custom kernel actually beats PyTorch's.

We wrap the profiling window in cudaProfilerStart/Stop (ProfilingContext
__enter__/__exit__) and run with --capture-range=cudaProfilerApi, so nsys only
records the interesting steps, not warmup noise. ncu replays each kernel many
times, so profile just a few steps and only rank 0 (the rest would time out).

Usage:
    with ProfilingContext(args, rank=rank) as prof:
        for step in range(1, args.max_iters + 1):
            prof.step_start(step)
            with prof.rng("data"):     x, y = get_batch(...)
            with prof.rng("forward"):  _, loss = model(x, y)
            with prof.rng("backward"): loss.backward()
            with prof.rng("optimizer"): optimizer.step(); optimizer.zero_grad()
            prof.step_end(step)
"""

import argparse
import contextlib
import os
from typing import Generator

import torch

from tools.nvtx import rng as nvtx_rng


def add_profiling_args(parser: argparse.ArgumentParser) -> None:
    """Adds --profile_mode, --profile_warmup, --profile_steps to the parser."""
    g = parser.add_argument_group("profiling")
    g.add_argument(
        "--profile_mode", choices=["none", "nsys", "ncu"], default="none",
        help=(
            "none: off  |  "
            "nsys: cudaProfilerApi range for Nsight Systems  |  "
            "ncu: like nsys but rank 0 only (ncu replays kernels)"
        ),
    )
    g.add_argument(
        "--profile_warmup", type=int, default=5,
        help="warmup steps before profiling starts.",
    )
    g.add_argument(
        "--profile_steps", type=int, default=5,
        help="steps to record.",
    )


class ProfilingContext:
    """Wraps the profiling window in cudaProfilerStart/Stop and emits a per-step
    NVTX range. With profile_mode='ncu' only rank 0 is active (the others would
    time out on ncu's kernel replay)."""

    def __init__(self, args, rank: int = 0):
        self.mode     = getattr(args, "profile_mode", "none")
        self.warmup   = getattr(args, "profile_warmup", 5)
        self.n_steps  = getattr(args, "profile_steps", 5)
        self.rank     = rank
        self._active  = False
        self._started = False
        self._step    = 0

    @property
    def _should_profile(self) -> bool:
        if self.mode == "none":
            return False
        if self.mode == "ncu" and self.rank != 0:
            return False
        return True

    def __enter__(self):
        return self

    def __exit__(self, *args):
        if self._started:
            torch.cuda.cudart().cudaProfilerStop()
            self._started = False

    def step_start(self, step: int) -> None:
        self._step = step
        if not self._should_profile:
            return

        # open the window after warmup
        if step == self.warmup + 1 and not self._started:
            try:
                torch.cuda.cudart().cudaProfilerStart()
                self._started = True
                self._active  = True
            except Exception:
                # no CUDA build or no profiler around, don't crash
                self._active = False
                return

        # close the window
        if step == self.warmup + self.n_steps + 1 and self._started:
            try:
                torch.cuda.cudart().cudaProfilerStop()
            except Exception:
                pass
            self._started = False
            self._active  = False

        if self._active:
            torch.cuda.nvtx.range_push(f"step_{step}")

    def step_end(self, step: int) -> None:
        if self._active:
            torch.cuda.nvtx.range_pop()

    @contextlib.contextmanager
    def rng(self, name: str) -> Generator[None, None, None]:
        """NVTX range, no-op when profiling is off or CUDA isn't there."""
        if self._active:
            with nvtx_rng(name):
                yield
        else:
            yield

    def is_done(self, step: int) -> bool:
        """True once the profiling window is done, so training can bail early."""
        if not self._should_profile:
            return False
        return step >= self.warmup + self.n_steps + 1
