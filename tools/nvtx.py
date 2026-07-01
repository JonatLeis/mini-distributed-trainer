"""
Dünner NVTX-Wrapper mit no-op Fallback wenn CUDA nicht verfügbar.

NVTX-Ranges erscheinen in Nsight Systems als farbige Balken auf der
"NVTX" Zeile — direkt über den CUDA-Kernel-Zeilen. Damit sieht man
sofort welcher Python-Codeabschnitt welche Kernel ausgelöst hat.

Verwendung:
    from tools.nvtx import rng

    with rng("forward"):
        logits, loss = model(x, y)

    with rng("allreduce/tp"):
        dist.all_reduce(tensor, group=tp_group)
"""

import contextlib
from typing import Generator

try:
    import torch
    # torch.cuda.nvtx ist importierbar, aber auf CPU-only-Builds
    # werfen range_push/range_pop zur Laufzeit eine RuntimeError.
    # Daher testen wir einen echten Push/Pop beim Import.
    torch.cuda.nvtx.range_push("_probe")
    torch.cuda.nvtx.range_pop()
    _push = torch.cuda.nvtx.range_push
    _pop  = torch.cuda.nvtx.range_pop
    _AVAILABLE = True
except Exception:
    _AVAILABLE = False


@contextlib.contextmanager
def rng(name: str) -> Generator[None, None, None]:
    """NVTX-Range als Context-Manager.  No-op wenn CUDA nicht verfügbar."""
    if _AVAILABLE:
        _push(name)
    try:
        yield
    finally:
        if _AVAILABLE:
            _pop()


def mark(name: str) -> None:
    """Einzelner NVTX-Marker (Punkt, keine Dauer)."""
    if _AVAILABLE:
        torch.cuda.nvtx.range_push(name)
        torch.cuda.nvtx.range_pop()
