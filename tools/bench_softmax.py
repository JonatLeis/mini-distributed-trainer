"""
Benchmark: fused_softmax (custom CUDA kernel) vs. torch.nn.functional.softmax

Measures bandwidth (GB/s) for the forward pass across typical attention sizes.
The fused kernel reduces 3 HBM passes (max, exp+sum, normalize) to 1 pass +
shared memory, which should show up as higher effective bandwidth.

Run on a GPU node:
    python tools/bench_softmax.py
    python tools/bench_softmax.py --no-fused   # skip custom kernel (no extension)

Output: a table ready to paste into the README.
"""

import argparse
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


# ── Try loading custom CUDA extension ────────────────────────────────────────

def _load_fused():
    # Route through the shared JIT loader so the extension is built on demand
    # (and cached), rather than requiring a prior build to already be importable.
    from core.cuda_ext import try_load_ext
    ext = try_load_ext()
    return ext.fused_softmax_forward if ext is not None else None


# ── Benchmark helper ─────────────────────────────────────────────────────────

def benchmark_fn(fn, x: torch.Tensor, warmup: int = 50, iters: int = 200) -> float:
    """Returns median latency in milliseconds."""
    # warmup
    for _ in range(warmup):
        out = fn(x)
    torch.cuda.synchronize()

    times = []
    for _ in range(iters):
        t0 = time.perf_counter()
        out = fn(x)
        torch.cuda.synchronize()
        times.append((time.perf_counter() - t0) * 1e3)

    times.sort()
    return times[len(times) // 2]   # median


def bandwidth_gb_s(n_rows: int, n_cols: int, latency_ms: float) -> float:
    """
    Effective HBM bandwidth consumed by softmax forward.
    Read: n_rows * n_cols float32  (input)
    Write: n_rows * n_cols float32 (output)
    The fused kernel's shared-memory fast path achieves a true 1 read + 1 write per
    row; a multi-pass softmax touches HBM several more times. We report bandwidth
    under the 1R+1W model (the ideal), so the number shows how close each kernel
    gets to that ideal relative to HBM peak.
    """
    bytes_rw = 2 * n_rows * n_cols * 4   # float32 = 4 bytes
    return bytes_rw / (latency_ms * 1e-3) / 1e9


# ── Attention-realistic sizes ─────────────────────────────────────────────────
# (n_rows, n_cols) = (batch * n_heads * seq_len, seq_len)
# Stage config: batch=32, heads=8, seq=[128,256]

SIZES = [
    ( 32 *  8 * 128,  128),  # stage1 model, seq=128
    ( 32 *  8 * 256,  256),  # stage1 model, seq=256
    ( 16 * 16 * 256,  256),  # stage3/4 model (1 TP rank of heads)
    ( 16 * 16 * 512,  512),  # larger sequence
    (  8 * 16 * 1024, 1024), # long sequence
]


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--no-fused", action="store_true", help="Skip custom kernel")
    p.add_argument("--warmup",   type=int, default=50)
    p.add_argument("--iters",    type=int, default=200)
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda":
        print("ERROR: No CUDA device found.")
        sys.exit(1)

    gpu_name = torch.cuda.get_device_name(0)
    print(f"\nGPU: {gpu_name}")
    print(f"Warmup: {args.warmup} iters, Measurement: {args.iters} iters\n")

    fused_fn = None if args.no_fused else _load_fused()
    if fused_fn is None:
        print("fused_softmax not available — comparing F.softmax only.\n")
        has_fused = False
    else:
        print("fused_softmax loaded OK.\n")
        has_fused = True

    eager_fn  = lambda x: F.softmax(x, dim=-1)
    kernel_fn = fused_fn if has_fused else None

    # ── Header ────────────────────────────────────────────────────────────────
    col1 = f"{'n_rows':>10}  {'n_cols':>6}"
    col2 = f"{'F.softmax ms':>14}  {'GB/s':>8}"
    col3 = f"{'fused ms':>12}  {'GB/s':>8}  {'speedup':>8}" if has_fused else ""
    print(f"{col1}   {col2}   {col3}")
    print("─" * (60 + (35 if has_fused else 0)))

    for n_rows, n_cols in SIZES:
        x = torch.randn(n_rows, n_cols, device=device)

        ms_eager = benchmark_fn(eager_fn, x, args.warmup, args.iters)
        bw_eager = bandwidth_gb_s(n_rows, n_cols, ms_eager)

        row = f"{n_rows:>10,}  {n_cols:>6,}   {ms_eager:>12.3f} ms  {bw_eager:>6.1f} GB/s"

        if has_fused:
            ms_fused = benchmark_fn(kernel_fn, x, args.warmup, args.iters)
            bw_fused = bandwidth_gb_s(n_rows, n_cols, ms_fused)
            speedup  = ms_eager / ms_fused
            row += f"   {ms_fused:>10.3f} ms  {bw_fused:>6.1f} GB/s  {speedup:>7.2f}×"

        print(row)

    print()
    # A30 HBM2 theoretical peak: 933 GB/s
    print("Reference: A30 HBM2 peak bandwidth = 933 GB/s")
    print("  (GB/s shows how much of peak each kernel uses for 1R+1W accounting)")


if __name__ == "__main__":
    main()
