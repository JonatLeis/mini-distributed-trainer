"""
Training-Profiling-Utility für nsys und ncu.

Wie nsys und ncu zusammenspielen:
  nsys  → Zeitstrahl: wann laufen welche Kernel, NCCL-Ops, Memory-Copies.
           Gut für: Overlap-Analyse, Idle-Zeit, AllReduce-Kosten.
  ncu   → Pro-Kernel-Details: Roofline, Occupancy, Memory-Bandwidth.
           Gut für: Kernel-Effizienz, ob ein Custom-Kernel den PyTorch-
           Kernel schlägt.

Capture-Range-Mechanismus:
  nsys profile --capture-range=cudaProfilerApi ...
  → nsys nimmt NUR den Bereich auf zwischen
      cudaProfilerStart()  ←  ProfilingContext.__enter__
      cudaProfilerStop()   ←  ProfilingContext.__exit__
  Das spart riesige Trace-Dateien und vermeidet Warmup-Rauschen.

ncu-Replay-Mechanismus:
  ncu replayed jeden Kernel mehrfach um Metriken zu sammeln.
  Daher: NUR wenige Steps profilen (profile_steps=3 reicht).
  Bei distributed: nur Rank 0 profilen (andere würden timeouten).

Typische Verwendung in train.py:
    from tools.profiler import ProfilingContext, add_profiling_args

    parser = argparse.ArgumentParser()
    add_profiling_args(parser)
    args = parser.parse_args()

    with ProfilingContext(args, rank=rank) as prof:
        for step in range(1, args.max_iters + 1):
            prof.step_start(step)
            with prof.rng("data"):     x, y = get_batch(...)
            with prof.rng("forward"):  _, loss = model(x, y)
            with prof.rng("backward"): loss.backward()
            with prof.rng("optimizer"):
                optimizer.step()
                optimizer.zero_grad()
            prof.step_end(step)
"""

import argparse
import contextlib
import os
from typing import Generator

import torch

from tools.nvtx import rng as nvtx_rng


def add_profiling_args(parser: argparse.ArgumentParser) -> None:
    """Fügt --profile_mode, --profile_warmup, --profile_steps zu ArgumentParser."""
    g = parser.add_argument_group("profiling")
    g.add_argument(
        "--profile_mode", choices=["none", "nsys", "ncu"], default="none",
        help=(
            "none: kein Profiling  |  "
            "nsys: cudaProfilerApi-Range für Nsight Systems  |  "
            "ncu: wie nsys, aber nur Rank 0 (ncu replayed Kernel)"
        ),
    )
    g.add_argument(
        "--profile_warmup", type=int, default=5,
        help="Anzahl Warmup-Steps bevor Profiling beginnt.",
    )
    g.add_argument(
        "--profile_steps", type=int, default=5,
        help="Anzahl Steps die aufgezeichnet werden.",
    )


class ProfilingContext:
    """
    Context-Manager der cudaProfilerStart/Stop um das Profiling-Fenster legt
    und NVTX-Ranges pro Step emittiert.

    Wenn profile_mode='ncu': nur Rank 0 aktiv (andere würden durch das
    Kernel-Replay des ncu-Profilers timeouten).
    """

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

        # Profiling-Fenster starten (nach Warmup)
        if step == self.warmup + 1 and not self._started:
            try:
                torch.cuda.cudart().cudaProfilerStart()
                self._started = True
                self._active  = True
            except Exception:
                # Kein CUDA-Build oder kein Profiler verfügbar — kein crash
                self._active = False
                return

        # Fenster schließen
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
        """NVTX-Range — no-op wenn Profiling nicht aktiv oder CUDA nicht da."""
        if self._active:
            with nvtx_rng(name):
                yield
        else:
            yield

    def is_done(self, step: int) -> bool:
        """True wenn das Profiling-Fenster abgeschlossen ist — kann Training beenden."""
        if not self._should_profile:
            return False
        return step >= self.warmup + self.n_steps + 1
