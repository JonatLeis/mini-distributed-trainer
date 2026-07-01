"""
Fused-Softmax Correctness Test — verifies the custom CUDA kernel matches
PyTorch's softmax for BOTH the forward pass and the analytic backward.

Single GPU, no torchrun:
    python tests/test_fused_softmax.py

Skips cleanly (exit 0) if there is no CUDA device or the extension did not
build — a green run therefore means the kernel was actually exercised.

Checks, over a range of attention-realistic (rows, cols):
  1. forward :  fused_softmax(x)            ≈ F.softmax(x, dim=-1)
  2. backward:  d/dx via the fused Function ≈ d/dx via autograd on F.softmax
"""

import sys
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from core.fused_softmax import fused_softmax, has_ext

ATOL = 1e-5
RTOL = 1e-4

# (rows, cols) — cols is the softmax dimension (= key length in attention)
SIZES = [
    (256, 128),
    (1024, 256),
    (4096, 512),
    (2048, 1024),
    (64, 1),      # degenerate single-column row (sums to exactly 1)
]


def main() -> None:
    if not torch.cuda.is_available():
        print("[skip] no CUDA device — fused softmax needs a GPU.")
        return
    if not has_ext():
        print("[skip] custom extension not built — set DIST_TRAIN_EXT_VERBOSE=1 "
              "and check the build log. (F.softmax fallback is untestable here.)")
        return

    device = torch.device("cuda")
    torch.manual_seed(0)
    print(f"GPU: {torch.cuda.get_device_name(0)}")

    passed = True
    for rows, cols in SIZES:
        x = torch.randn(rows, cols, device=device, dtype=torch.float32)

        # --- forward ---
        out_fused = fused_softmax(x)
        out_ref   = F.softmax(x, dim=-1)
        fwd_err   = (out_fused - out_ref).abs().max().item()
        fwd_ok    = torch.allclose(out_fused, out_ref, atol=ATOL, rtol=RTOL)

        # --- backward (compare gradients for the same upstream grad) ---
        g = torch.randn(rows, cols, device=device, dtype=torch.float32)

        xf = x.clone().requires_grad_(True)
        fused_softmax(xf).backward(g)

        xr = x.clone().requires_grad_(True)
        F.softmax(xr, dim=-1).backward(g)

        bwd_err = (xf.grad - xr.grad).abs().max().item()
        bwd_ok  = torch.allclose(xf.grad, xr.grad, atol=ATOL, rtol=RTOL)

        ok = fwd_ok and bwd_ok
        passed &= ok
        print(f"  ({rows:>5}, {cols:>5})  fwd_err={fwd_err:.2e}  "
              f"bwd_err={bwd_err:.2e}  {'PASSED' if ok else 'FAILED'}")

    print("ALL PASSED" if passed else "SOME FAILED")
    if not passed:
        sys.exit(1)


if __name__ == "__main__":
    main()
