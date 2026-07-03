# My own distributed training framework — a playground for distributed training concepts & patterns

**A note on authorship and tooling.** The core functionality in this repository is written by me. The ideas and techniques come from my university coursework and from my own curiosity and independent research. I used AI only for the final step before publishing: the README and the code comments were written with AI assistance, and the repository was cleaned up and prepared for release under my review and correction. The substance is mine, and AI helped me present it clearly.

Im fully aware that there are many distributed training frameworks out there (DeepSpeed, FairScale, ColossalAI, …) and that this repo does not and probably wont ever compete with them. The goal of this repo is **not** to provide a perfectly engineered, production-ready distributed training framework, but to **demonstrate the core concepts of distributed training** and provide me with a playground to experiment with different communication patterns and their performance implications. The repo is therefore intentionally kept simple and educational, rather than feature-complete!

A five-stage progression from single-GPU baseline to multi-node Tensor + Data Parallelism,
built on raw PyTorch distributed primitives. Each stage isolates one concept so the
implementation cost of every communication pattern is measurable in isolation.

Debugged and verified on: NVIDIA A30 (sm\_80, 24 GB), SLURM cluster, PyTorch 2.4 / NCCL 2.20.
Disclaimer! Any values or measurements that might still be hidden somewhere in the repo were made in an incomplete state on the mentioned A30 gpus. However I lost access to the cluster and cannot reproduce or properly measure the results anymore. The repo is therefore committed as a **skeleton** with the measurement harness in place, but without any verified throughput or profiling numbers. I put _TBD_ placeholders in the tables below to indicate where the numbers will go once I can run the experiments again (most likely on a different cluster). The repo is therefore **not yet a complete, verified reference** — it is a work-in-progress that demonstrates the implementation and measurement methodology, but unfortunately without final measured numbers

---

> ### Measurement status
>
> **Correctness is verified on real 2×A30 hardware** — the tensor-parallel and
> data-parallel equivalence tests (`tests/`) pass on the cluster, and the
> fused-softmax CUDA kernel builds and matches PyTorch numerically.
>
> **Throughput and profiling numbers are not yet filled in.** The measurement
> harness (NVTX instrumentation, `nsys`/`ncu` plumbing, benchmark scripts) is
> complete and the tables below are deliberately left as `_TBD_` templates rather
> than populated with unverified figures. See the disclaimer above. TL;DR: the repo is a **skeleton** with the measurement harness in place, but without
> any verified throughput or profiling numbers due to me losing access to the original cluster right when my measurement jobs were in the queue :(

---

## Stages

| Stage | Description | GPUs | Config |
|-------|-------------|------|--------|
| 1 | Single-GPU baseline + fused-softmax CUDA kernel | 1 | n\_embd=512, n\_layer=6 |
| 2 | Data Parallelism — manual AllReduce hooks vs DDP | 4 | n\_embd=512, n\_layer=6 |
| 3 | Tensor Parallelism — Megatron-style Column/Row parallel | 4 | n\_embd=1024, n\_layer=8 |
| 4 | TP + DP combined — Megatron-LM rank layout | 4 | n\_embd=1024, n\_layer=8 |
| 5 | Multi-node TP + DP — srun + torchrun c10d rendezvous | 2×4 | n\_embd=1024, n\_layer=8 |

---

## Throughput (NVIDIA A30, rivulet cluster)

> ⚠️ **Status: measurement harness ready, numbers pending a reproducible run.**
> The table below is a **template to fill from real A30 runs** — left blank on
> purpose rather than populated with unverified figures. Each row is the `tok/s`
> line that the stage's `train.py` prints (`batch · seq · steps · replicas /
> elapsed`, total tokens/s across all GPUs).
> Stages 1–2 use a smaller model; stages 3–5 a larger one — only within-group
> comparisons are meaningful.

| Stage | GPUs | Config            | tok/s | Notes |
|-------|------|-------------------|-------|-------|
| 1 | 1   | baseline              | _TBD_ | n_embd=512, n_layer=6 |
| 2 | 4   | DP (manual hooks)     | _TBD_ | compare `--mode manual` vs `ddp` |
| 3 | 4   | TP tp=4               | _TBD_ | n_embd=1024, n_layer=8 |
| 4 | 4   | TP+DP tp=2 dp=2       | _TBD_ | halved TP ring, adds DP grad sync |
| 5 | 2×4 | TP+DP tp=2 dp=4       | _TBD_ | DP spans nodes over TCP |

```bash
sbatch slurm/run_stage01.sh   # ... through run_stage05.sh; read the printed tok/s
```

---

## Profiling methodology & analysis plan

> ⚠️ **The per-phase / per-kernel numbers are pending real captures.** What is
> implemented and ready: the NVTX instrumentation, the `ProfilingContext`
> capture-range (configurable warmup + captured steps), and the SLURM
> `PROFILE_MODE=nsys|ncu` plumbing. The tables below are the **analysis template**;
> the committed `.nsys-rep` / `.ncu-rep` will live under `profiles/<job_id>/`, and
> each blank is filled from that trace. The point of this section is to show *what*
> is measured and *how it is reasoned about* — not to assert figures that have not
> been captured.

Each stage is profiled with:
```bash
PROFILE_MODE=nsys sbatch slurm/run_stage0X.sh   # CUDA + NVTX timeline
PROFILE_MODE=ncu  sbatch slurm/run_stage01.sh   # per-kernel roofline (fused_softmax)
```

### Two NVTX layers (the core idea)

- **Python-level** ranges (`data`, `forward`, `backward`, `comm/tp_allreduce`, …)
  measure how long the *Python loop* spent **enqueuing** kernels — not the GPU work.
- **GPU-kernel-level** ranges (`ncclDevKernel_AllReduce_*`, `ampere_sgemm_*`) are the
  actual **on-device** duration.

Under async CUDA the Python range returns long before the kernel finishes, so a
collective that costs microseconds of *API* time can cost milliseconds of *GPU* time.
Reading both layers is what separates "the AllReduce call is cheap" from "the
AllReduce kernel is the bottleneck." Every stage table below captures both.

### Per-stage tables (to fill from the trace)

**Stage 1 — single GPU.** Per-phase Python time + top SGEMM kernels.

| Phase | Python time | Share |   | Top kernel | GPU time |
|-------|-------------|-------|---|------------|----------|
| `data` | _TBD_ | _TBD_ | | `ampere_sgemm_*` | _TBD_ |
| `forward` | _TBD_ | _TBD_ | | … | _TBD_ |
| `backward` | _TBD_ | _TBD_ | | | |
| `optimizer` | _TBD_ | _TBD_ | | | |

> *Watch-for:* the `data` range can look large while the tokenizer is trivial.
> `CharDataset` reads + tokenises the corpus **once** in `__init__` (kept as an
> in-memory `np.ndarray`); `get_batch()` only indexes it + does two ~64 KB H2D
> copies. A large `data` range is therefore the host **blocking on the synchronous
> pageable-H2D copy**, which drains the *previous* step's still-running async GPU
> work — a measurement-attribution effect, **not** a slow loader. Confirm against the
> kernel timeline, and note that pinned memory + `non_blocking=True` would move the
> wait out of `data`.

**Stage 3 — pure TP (tp=4).** Three-level cost of one TP AllReduce:

| Level | Per-AllReduce time |
|-------|--------------------|
| Python `comm/tp_allreduce` (enqueue) | _TBD_ |
| `ncclAllReduce` API call | _TBD_ |
| **GPU kernel (actual)** | _TBD_ |

> *Hypothesis to verify:* with `NCCL_P2P_DISABLE=1` on this VMware cluster, NCCL
> falls back to host shared-memory transfers, so the AllReduce **kernel** time should
> dominate device time even though the **API** call is cheap. Cross-check the
> AllReduce instance count: `n_layer × (2 fwd + 2 bwd)` per step per rank.

**Stage 4 — TP+DP (tp=2 dp=2).** Per-phase Python time + NCCL kernel breakdown.

> *Hypothesis:* halving `tp_size` 4→2 shrinks each TP ring (fewer send/recv hops per
> chunk) → smaller per-AllReduce kernel time; DP grad sync adds *many* smaller
> AllReduces. Compare net NCCL kernel time vs Stage 3, and check whether `data` or
> NCCL is now the per-step floor (the expected DP-vs-data crossover).

**Stage 5 — multi-node (tp=2 dp=4).**

> *Hypothesis:* TP stays intra-node (≈ Stage 4), but DP now spans nodes over TCP
> (`NCCL_IB_DISABLE=1`, `libvmw_pvrdma` missing) → DP becomes the dominant cost; the
> two nodes' traces should show DP AllReduce stalls aligning across nodes, with the
> slower node setting each step's duration.

### Reality-check (do this for every stage)

Sanity-check throughput against the config: `tok/s ≈ batch · seq · replicas /
step_time`. If the printed tok/s and the profile-derived step time disagree, the
measurement is wrong — fix it before drawing any conclusion.

---

## Key implementation details

### Tensor Parallelism (`stage_03_tensor_parallel/layers.py`)

Megatron-LM Column -> Row pattern: one AllReduce per layer instead of two.

```
X ─[ColumnParallel, gather=False]─▶ H_i ─[RowParallel]─▶ AllReduce ─▶ Y
```

Three custom `torch.autograd.Function` classes carry the correct gradients:

| Class | Forward | Backward |
|---|---|---|
| `_CopyToTpRegionFn` | identity | AllReduce (gather input grads) |
| `_AllReduceFn` | AllReduce | identity (grads already full) |
| `_AllGatherFn` | AllGather | ReduceScatter (dual of AllGather) |

Attention heads are split across TP ranks: each rank holds `n_head // tp_size` heads
and computes local QKV + attention. The output projection (RowParallel) folds the
partial sums into a single AllReduce.

### Process group layout (`core/process_group.py`)

Megatron-LM default layout for `world_size=8, tp_size=2`:

```
global ranks:  0  1  2  3  4  5  6  7
tp_rank:       0  1  0  1  0  1  0  1
dp_rank:       0  0  1  1  2  2  3  3

TP groups: [0,1] [2,3] [4,5] [6,7]   — consecutive, same batch, model-split
DP groups: [0,2,4,6] [1,3,5,7]       — stride tp_size, different batches, grad-sync
```

### Data Parallelism (`stage_02_data_parallel/train.py`)

The `--mode manual` path registers a per-parameter backward hook:

```python
def hook(grad):
    dist.all_reduce(grad, op=dist.ReduceOp.SUM)
    grad.div_(world_size)
    return grad
```

This replicates what DDP does internally, but fires AllReduces serially per parameter
instead of in bucketed batches. The `--mode ddp` path uses `DistributedDataParallel`
for comparison — it overlaps bucket AllReduce with the backward pass.

### Multi-node launch (`stage_05_multi_node/train.py`, `slurm/run_stage05.sh`)

`srun` starts one task per node; each task runs `torchrun` which spawns the GPU processes.
Rendezvous uses the c10d backend with `--rdzv_endpoint` (not `--master_addr`/`--node_rank`):
torchrun derives `node_rank` from `SLURM_PROCID` automatically.

```bash
srun torchrun \
    --nnodes="$SLURM_NNODES" \
    --nproc_per_node=4 \
    --rdzv_id="$SLURM_JOB_ID" \
    --rdzv_backend=c10d \
    --rdzv_endpoint="${MASTER_ADDR}:29500" \
    stage_05_multi_node/train.py ...
```

### Fused softmax CUDA kernel (`csrc/`)

Softmax in a single kernel launch: the row is staged into shared memory once, then
max / exp / sum / normalize all run from shared memory and the result is written once —
a true **1 HBM read + 1 HBM write** per row (rows larger than 48 KB fall back to a
re-reading kernel). A multi-pass softmax touches HBM several more times and materialises
intermediate tensors. The kernel is integrated via a custom autograd function in
`core/fused_softmax.py` (shared by the stage-1 reference model and the stage-3
tensor-parallel attention, so both use the same softmax path) and JIT-built on first
import via `core/cuda_ext.py`. Falls back to `F.softmax` if the build is unavailable.

**Toolchain note (rivulet cluster).** The cluster runs Debian 13 with g++ 14 and
CUDA 12.1, and CUDA 12.1's nvcc preprocessor cannot parse the glibc 2.40 / GCC-14
system headers (`_Float32`, `0.0bf16` literal, …) — a well-documented incompatibility
between CUDA ≤ 12.3 and GCC ≥ 13. Debian ships only `gcc-12` (C), not `g++-12`, but a
full Spack `gcc-12.5.0` is present, so `slurm/common.sh` **auto-detects a compatible
`g++ ≤ 12` and exports `CUDA_HOST_CXX`** for nvcc's `-ccbin`. With that, the kernel
builds cleanly; no manual flag is needed. Correctness is checked by
`tests/test_fused_softmax.py` (forward + analytic backward vs autograd);
`tools/bench_softmax.py` reports its bandwidth vs `F.softmax`.

Diagnostic / override environment variables:
```
DIST_TRAIN_EXT_VERBOSE=1   # show full ninja/nvcc build log on first import
CUDA_HOST_CXX=/path/g++    # override the auto-detected host compiler for nvcc -ccbin
```

---

## Setup

### Requirements

- SLURM cluster with NVIDIA GPUs (tested: A30, sm\_80)
- Python 3.10+, CUDA 12.x driver
- No module system required — environment is built into a local venv

### One-time cluster setup

```bash
sbatch slurm/run_setup.sh
```

This runs `setup_cluster.sh` on a compute node, which:
1. Creates `.venv` with PyTorch 2.4 (CUDA wheel auto-detected from `nvidia-smi`,
   with a text-header fallback and a hard error if it would resolve to a CPU-only
   wheel on a GPU node — a CPU build has no NCCL and cannot run distributed)
2. Installs numpy + ninja (ninja is required by the CUDA-extension JIT)

The CUDA extension is **not** built here — it's JIT-compiled lazily on first
model import (cached in `~/.cache/torch_extensions/`). This keeps the setup
phase free of toolchain-compatibility failures. See the "Fused softmax CUDA
kernel" section above for status and override flags.

### Running the stages

```bash
sbatch slurm/run_stage01.sh           # Stage 1 — single GPU
sbatch slurm/run_stage02.sh           # Stage 2 — 4 GPU DP
sbatch slurm/run_stage03.sh           # Stage 3 — 4 GPU TP (tp=4)
TP_SIZE=2 sbatch slurm/run_stage04.sh # Stage 4 — 4 GPU TP+DP (tp=2, dp=2)
sbatch slurm/run_stage05.sh           # Stage 5 — 2×4 GPU multi-node

# With nsys profiling:
PROFILE_MODE=nsys sbatch slurm/run_stage04.sh
```

### Correctness tests

```bash
bash tests/run_tests.sh          # TP + DP (2 GPUs) + fused-softmax (1 GPU)
bash tests/run_tests.sh tp       # TP only
bash tests/run_tests.sh dp       # DP only
bash tests/run_tests.sh softmax  # fused-softmax kernel only
```

Or directly:
```bash
torchrun --standalone --nproc_per_node=2 tests/test_tp_correctness.py
torchrun --standalone --nproc_per_node=2 tests/test_dp_correctness.py
python tests/test_fused_softmax.py     # single GPU, no torchrun
```

**TP test**: shards reference GPT weights into ParallelGPT (ColumnParallel = slice dim 0,
RowParallel = slice dim 1), runs both in eval mode, asserts |Δloss| < 1e-5. Because the
reference and parallel models share one softmax path (`core/fused_softmax.py`), this is a
like-for-like comparison whether or not the CUDA kernel is active.

**DP test**: verifies `AllReduce(SUM) / world_size` on per-rank gradients equals
full-batch single-GPU gradients. The identity holds exactly for `reduction='mean'`:
`(grad_rank0 + grad_rank1) / 2 = d(Σ_all) / (2·B·T)`.

**Fused-softmax test**: checks the custom CUDA kernel against `F.softmax` for both the
forward pass and the analytic backward; skips cleanly if no GPU / extension is present.


---

## Profiling

All stages support `nsys` and `ncu` profiling via `PROFILE_MODE`:

```bash
PROFILE_MODE=nsys sbatch slurm/run_stage04.sh
PROFILE_MODE=ncu  sbatch slurm/run_stage01.sh
```

The `ProfilingContext` in `tools/profiler.py` wraps `cudaProfilerStart/Stop` to limit
capture to a configurable warmup+steps window. NVTX ranges in `core/comm.py` annotate
every collective: `comm/tp_allreduce`, `comm/dp_allreduce`, `comm/tp_allgather` should appear
directly above the corresponding `ncclAllReduce` / `ncclAllGather` kernels in Nsight Systems.

In a Stage 4 profile you can see both communication types at different scales:
- `comm/tp_allreduce` — small tensors (~n\_embd × B × T), fires 2×/block on the forward path
- `comm/dp_allreduce` — gradient tensors (full model), fires once per backward pass

---

## Reproducing on a different cluster

It was quite the hustle to even get the A30 cluster to run NCCL correctly to even enable me debug the code, thats why the slurm scripts look very messy

Replace the Spack CUDA path in `slurm/common.sh` and `slurm/run_setup.sh` with your
local CUDA installation. The `cuda_to_wheel_tag` function in `setup_cluster.sh` maps
driver CUDA version to the correct PyTorch wheel index automatically.

If `NCCL_P2P_DISABLE` and `NCCL_IB_DISABLE` are not needed (bare-metal, real IB),
unset them or set to 0 — NCCL will choose faster transport automatically.

---

## Project layout

```
.
├── core/
│   ├── process_group.py   # init_dist(), TP/DP group creation, rank accessors
│   └── comm.py            # tp_all_reduce/gather, dp_all_reduce — all NVTX-annotated
│
├── stage_01_baseline/
│   ├── model.py           # GPT with optional fused-softmax CUDA kernel
│   ├── data.py            # CharDataset (tinyshakespeare)
│   └── train.py
│
├── stage_02_data_parallel/
│   └── train.py           # --mode manual (per-param AllReduce hooks) | ddp
│
├── stage_03_tensor_parallel/
│   ├── layers.py          # ColumnParallelLinear, RowParallelLinear, autograd fns
│   ├── model.py           # ParallelGPT
│   └── train.py
│
├── stage_04_tp_dp/
│   └── train.py           # combined TP+DP, dp_all_reduce on gradients
│
├── stage_05_multi_node/
│   └── train.py           # same as stage 4, launched via srun + c10d rendezvous
│
├── slurm/
│   ├── common.sh          # NCCL env vars, venv activation, build_launch_prefix()
│   ├── run_setup.sh       # one-time venv + CUDA extension build
│   └── run_stage0{1..5}.sh
│
├── tests/
│   ├── test_tp_correctness.py   # ParallelGPT loss == reference GPT loss
│   ├── test_dp_correctness.py   # manual AllReduce grads == full-batch grads
│   └── run_tests.sh
│
├── tools/
│   ├── test_nccl.py       # minimal NCCL connectivity test (30 s timeout)
│   ├── bench_softmax.py   # fused_softmax vs F.softmax bandwidth benchmark
│   ├── profiler.py        # nsys/ncu ProfilingContext wrapper
│   └── nvtx.py            # NVTX range helpers
│
├── csrc/                  # CUDA extension: fused online-softmax kernel
└── setup_cluster.sh       # builds venv + CUDA extension on compute node
```
