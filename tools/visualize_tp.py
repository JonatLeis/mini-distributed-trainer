"""
Visualisiert die Gewichtsverteilung im Tensor-Parallel-Modell.

Zeigt für jede tp_size:
  - Pro-Parameter-Tabelle: Full-Shape vs. GPU-Shape vs. Typ (repliziert / column / row)
  - GPU-Speicherbedarf mit ASCII-Balkendiagramm
  - ASCII-Diagramm des Column→Row-Splits für einen Transformer-Block
  - Kommunikationsaufwand pro Trainingsschritt

Läuft ohne GPU und ohne torch.distributed.

Usage:
    python tools/visualize_tp.py
    python tools/visualize_tp.py --n_embd 512 --n_head 8 --n_layer 4 --tp_sizes 1,2,4,8
"""

import argparse
import math
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

# ANSI Farben
_R  = "\033[0m"       # reset
_B  = "\033[1m"       # bold
_DIM = "\033[2m"      # dim
_CYAN   = "\033[36m"
_GREEN  = "\033[32m"
_YELLOW = "\033[33m"
_BLUE   = "\033[34m"
_RED    = "\033[31m"

TP_COLOR   = _CYAN    # Tensor-Parallel Gewichte
REP_COLOR  = _YELLOW  # Replizierte Gewichte
COMM_COLOR = _RED     # Kommunikationspunkte


# ---------------------------------------------------------------------------
# Modell-Beschreibung (ohne echtes torch.distributed)
# ---------------------------------------------------------------------------

@dataclass
class GPTConfig:
    vocab_size:  int = 65
    context_len: int = 128
    n_embd:      int = 256
    n_head:      int = 8
    n_layer:     int = 4


@dataclass
class ParamInfo:
    name:       str
    full_shape: tuple
    kind: Literal["replicated", "column_parallel", "row_parallel", "bias_replicated"]
    description: str = ""

    def gpu_shape(self, tp_size: int) -> tuple:
        if self.kind == "replicated" or self.kind == "bias_replicated":
            return self.full_shape
        if self.kind == "column_parallel":
            # Ausgabe-Dimension (dim 0) aufgeteilt
            return (self.full_shape[0] // tp_size,) + self.full_shape[1:]
        if self.kind == "row_parallel":
            # Eingabe-Dimension (dim 1) aufgeteilt
            return self.full_shape[:1] + (self.full_shape[1] // tp_size,) + self.full_shape[2:]
        return self.full_shape

    def num_params_gpu(self, tp_size: int) -> int:
        s = self.gpu_shape(tp_size)
        return math.prod(s)

    def num_params_full(self) -> int:
        return math.prod(self.full_shape)

    def memory_bytes_gpu(self, tp_size: int) -> int:
        return self.num_params_gpu(tp_size) * 4  # float32


def build_param_table(cfg: GPTConfig) -> list[ParamInfo]:
    """Listet alle Parameter des ParallelGPT mit ihren Shapes und Typen."""
    params = []

    params.append(ParamInfo("tok_emb.weight",
        (cfg.vocab_size, cfg.n_embd), "replicated",
        "Token-Embedding — repliziert (jeder Rank braucht alle Tokens)"))
    params.append(ParamInfo("pos_emb.weight",
        (cfg.context_len, cfg.n_embd), "replicated",
        "Positions-Embedding — repliziert"))

    for i in range(cfg.n_layer):
        b = f"blocks.{i}"
        hd = cfg.n_embd // cfg.n_head

        params.append(ParamInfo(f"{b}.ln1.weight", (cfg.n_embd,), "replicated",
            "LayerNorm γ — repliziert"))
        params.append(ParamInfo(f"{b}.ln1.bias",   (cfg.n_embd,), "replicated",
            "LayerNorm β — repliziert"))

        # Attention: q/k/v = drei separate ColumnParallel, out_proj = RowParallel
        for proj in ("q", "k", "v"):
            params.append(ParamInfo(f"{b}.attn.{proj}_proj.weight",
                (cfg.n_embd, cfg.n_embd), "column_parallel",
                f"{proj.upper()}-Projektion — spaltenweise geteilt "
                f"({cfg.n_head} Heads → je {cfg.n_head}//tp Heads/GPU)"))
        params.append(ParamInfo(f"{b}.attn.out_proj.weight",
            (cfg.n_embd, cfg.n_embd), "row_parallel",
            "Output-Projektion — zeilenweise geteilt → AllReduce"))

        params.append(ParamInfo(f"{b}.ln2.weight", (cfg.n_embd,), "replicated",
            "LayerNorm γ — repliziert"))
        params.append(ParamInfo(f"{b}.ln2.bias",   (cfg.n_embd,), "replicated",
            "LayerNorm β — repliziert"))

        # MLP: fc1 = ColumnParallel, fc2 = RowParallel
        params.append(ParamInfo(f"{b}.mlp.fc1.weight",
            (4 * cfg.n_embd, cfg.n_embd), "column_parallel",
            "MLP FC1 — spaltenweise geteilt (4·n_embd → je 4·n_embd//tp/GPU)"))
        params.append(ParamInfo(f"{b}.mlp.fc1.bias",
            (4 * cfg.n_embd,), "column_parallel",
            "MLP FC1 Bias — aufgeteilt"))
        params.append(ParamInfo(f"{b}.mlp.fc2.weight",
            (cfg.n_embd, 4 * cfg.n_embd), "row_parallel",
            "MLP FC2 — zeilenweise geteilt → AllReduce"))
        params.append(ParamInfo(f"{b}.mlp.fc2.bias",
            (cfg.n_embd,), "replicated",
            "MLP FC2 Bias — repliziert (nach AllReduce addiert)"))

    params.append(ParamInfo("ln_f.weight", (cfg.n_embd,), "replicated", "Final LN γ"))
    params.append(ParamInfo("ln_f.bias",   (cfg.n_embd,), "replicated", "Final LN β"))
    # head.weight ist weight-tied mit tok_emb, zählt daher nicht extra

    return params


# ---------------------------------------------------------------------------
# Darstellungs-Hilfsfunktionen
# ---------------------------------------------------------------------------

def fmt_shape(shape: tuple) -> str:
    return "(" + ", ".join(str(d) for d in shape) + ")"


def fmt_bytes(n: int) -> str:
    if n < 1024:       return f"{n} B"
    if n < 1024**2:    return f"{n/1024:.1f} KB"
    if n < 1024**3:    return f"{n/1024**2:.2f} MB"
    return               f"{n/1024**3:.2f} GB"


def bar(value: float, total: float, width: int = 30, char_full="█", char_empty="░") -> str:
    filled = round(value / total * width) if total > 0 else 0
    return char_full * filled + char_empty * (width - filled)


def kind_label(kind: str) -> str:
    if kind == "replicated":       return f"{REP_COLOR}replicated   {_R}"
    if kind == "column_parallel":  return f"{TP_COLOR}col-parallel {_R}"
    if kind == "row_parallel":     return f"{TP_COLOR}row-parallel {_R}"
    return f"{_DIM}bias         {_R}"


# ---------------------------------------------------------------------------
# Print-Funktionen
# ---------------------------------------------------------------------------

def print_header(cfg: GPTConfig, tp_size: int):
    w = 82
    print()
    print("━" * w)
    print(f"{_B}  Tensor-Parallelism Weight Layout{_R}"
          f"  │  n_embd={cfg.n_embd}  n_head={cfg.n_head}"
          f"  n_layer={cfg.n_layer}  vocab={cfg.vocab_size}"
          f"  {_B}tp_size={tp_size}{_R}")
    print("━" * w)


def print_param_table(params: list[ParamInfo], tp_size: int):
    print(f"\n{'Parameter':<42} {'Full Shape':<18} {'→ GPU Shape':<18} {'Type':<18}")
    print("─" * 96)

    for p in params:
        gpu_sh  = p.gpu_shape(tp_size)
        changed = gpu_sh != p.full_shape

        name_str  = p.name if len(p.name) <= 42 else "…" + p.name[-41:]
        full_str  = fmt_shape(p.full_shape)
        gpu_str   = fmt_shape(gpu_sh)

        if changed:
            gpu_display = f"{TP_COLOR}{gpu_str}{_R}"
        else:
            gpu_display = f"{REP_COLOR}{gpu_str}{_R}"

        print(f"  {name_str:<40} {full_str:<18} {gpu_display:<27} {kind_label(p.kind)}")


def print_memory_breakdown(params: list[ParamInfo], tp_size: int, cfg: GPTConfig):
    rep_bytes  = sum(p.memory_bytes_gpu(tp_size) for p in params if p.kind in ("replicated", "bias_replicated"))
    tp_bytes   = sum(p.memory_bytes_gpu(tp_size) for p in params if p.kind in ("column_parallel", "row_parallel"))
    total      = rep_bytes + tp_bytes
    full_total = sum(p.memory_bytes_gpu(1) for p in params)  # baseline tp_size=1

    print(f"\n{_B}GPU Memory per Rank{_R}  (float32, weights only, tp_size={tp_size})")
    print("─" * 60)

    for rank in range(tp_size):
        print(f"  GPU {rank}  {fmt_bytes(total):>9}  {bar(total, full_total, 35)}")

    print()
    print(f"  {REP_COLOR}▓{_R} Repliziert : {fmt_bytes(rep_bytes):>9}  "
          f"(identisch auf allen Ranks)")
    print(f"  {TP_COLOR}▓{_R} TP-Gewichte: {fmt_bytes(tp_bytes):>9}  "
          f"(1/{tp_size} der Vollgröße)")
    print(f"  {'─'*36}")
    print(f"  Total/Rank : {fmt_bytes(total):>9}  "
          f"vs {fmt_bytes(full_total)} ohne TP  "
          f"({100*total/full_total:.0f}%)")

    if tp_size > 1:
        tp_savings = full_total - total
        print(f"  Einsparung : {fmt_bytes(tp_savings):>9}  "
              f"pro GPU gegenüber tp_size=1")


def print_attention_split(cfg: GPTConfig, tp_size: int):
    """ASCII-Visualisierung des Column→Row Splits für einen Attention-Block."""
    C = cfg.n_embd
    H = cfg.n_head
    hl = H // tp_size   # Heads pro Rank
    hd = C // H         # head_dim

    print(f"\n{_B}Column→Row Split: blocks.0.attn (n_embd={C}, n_head={H}){_R}")
    print("─" * 72)

    # Q/K/V: drei separate (C, C) ColumnParallel-Projektionen
    proj_full = (C, C)
    proj_gpu  = (C // tp_size, C)
    print(f"\n  q/k/v_proj (je):  Full {fmt_shape(proj_full)} → {TP_COLOR}{fmt_shape(proj_gpu)} per GPU{_R}")
    print(f"  (kontiguierlicher Spalten-Split ist head-aligned: je {hl} Heads × {hd} dim/GPU)\n")

    col_w = max(8, (36 // tp_size) - 1)

    # Header
    head_cells = [f"GPU {r}" for r in range(tp_size)]
    print("  " + "  ".join(f"{c:^{col_w}}" for c in head_cells))
    print("  " + "  ".join("┌" + "─" * (col_w - 2) + "┐" for _ in range(tp_size)))

    for proj in ("Q", "K", "V"):
        rows = []
        for r in range(tp_size):
            h_start = r * hl
            h_end   = (r + 1) * hl - 1
            label   = f"{proj}[h{h_start}..h{h_end}]"
            rows.append(f"│{TP_COLOR}{label:^{col_w-2}}{_R}│")
        print("  " + "  ".join(rows))

    print("  " + "  ".join("└" + "─" * (col_w - 2) + "┘" for _ in range(tp_size)))

    print(f"\n            ↓  Attention (lokal, kein Kommunikations-Overhead)")
    print(f"            ↓  Ausgabe: (B, T, {C // tp_size}) pro GPU")
    print(f"\n  out_proj: Row-Parallel  {fmt_shape((C, C // tp_size))} per GPU")
    print(f"            ↓  {COMM_COLOR}AllReduce{_R}  → (B, T, {C}) vollständig auf allen GPUs")


def print_mlp_split(cfg: GPTConfig, tp_size: int):
    """ASCII-Visualisierung des Column→Row Splits für einen MLP-Block."""
    C    = cfg.n_embd
    C4   = 4 * C

    print(f"\n{_B}Column→Row Split: blocks.0.mlp (n_embd={C}){_R}")
    print("─" * 72)

    fc1_full = (C4, C)
    fc1_gpu  = (C4 // tp_size, C)
    fc2_full = (C, C4)
    fc2_gpu  = (C, C4 // tp_size)

    print(f"\n  Eingang: (B, T, {C}) — repliziert auf allen Ranks\n")

    col_w = max(8, (36 // tp_size) - 1)
    head_cells = [f"GPU {r}" for r in range(tp_size)]
    print("  " + "  ".join(f"{c:^{col_w}}" for c in head_cells))

    # fc1 boxes
    print("  " + "  ".join("┌" + "─" * (col_w - 2) + "┐" for _ in range(tp_size)))
    rows = []
    for r in range(tp_size):
        s = r * (C4 // tp_size)
        e = (r + 1) * (C4 // tp_size) - 1
        rows.append(f"│{TP_COLOR}fc1[{s}:{e}]{_R}{' ' * (col_w - 2 - len(f'fc1[{s}:{e}]'))}│")
    print("  " + "  ".join(rows))
    print("  " + "  ".join("│" + f"{_DIM} GELU+Drop {_R}".center(col_w + 6) + "│" for _ in range(tp_size)))
    print("  " + "  ".join("└" + "─" * (col_w - 2) + "┘" for _ in range(tp_size)))

    print(f"             ↓  kein Kommunikations-Overhead (Column→Row direkt)")

    print("  " + "  ".join("┌" + "─" * (col_w - 2) + "┐" for _ in range(tp_size)))
    rows2 = []
    for r in range(tp_size):
        s = r * (C4 // tp_size)
        e = (r + 1) * (C4 // tp_size) - 1
        rows2.append(f"│{TP_COLOR}fc2[:,{s}:{e}]{_R}{' ' * max(0, col_w - 2 - len(f'fc2[:,{s}:{e}]'))}│")
    print("  " + "  ".join(rows2))
    print("  " + "  ".join("└" + "─" * (col_w - 2) + "┘" for _ in range(tp_size)))

    print(f"             ↓  {COMM_COLOR}AllReduce{_R}  → (B, T, {C}) + Bias vollständig")


def print_comm_summary(cfg: GPTConfig, tp_size: int):
    allreduce_per_block = 2  # 1 Attention + 1 MLP
    allreduce_total     = cfg.n_layer * allreduce_per_block
    tensor_size_bytes   = 0  # wird unten berechnet

    # AllReduce überträgt den Aktivierungs-Tensor (B, T, C) * 2 Richtungen
    # Für ein typisches B=32, T=128
    B, T = 32, cfg.context_len
    act_bytes = B * T * cfg.n_embd * 4  # float32
    total_comm = allreduce_total * act_bytes * 2 * (tp_size - 1) / tp_size  # Ring-Formel

    print(f"\n{_B}Kommunikation pro Forward+Backward Pass{_R}")
    print("─" * 60)
    print(f"  AllReduce-Operationen: {allreduce_total}  ({cfg.n_layer} Blöcke × 2)")
    print(f"  Tensor-Größe/AllReduce: {fmt_bytes(act_bytes)}  (B={B}, T={T}, C={cfg.n_embd})")
    print(f"  Ring-Volumen (senden): {fmt_bytes(total_comm)}  ≈ 2·(N-1)/N · data")
    if tp_size > 1:
        naive_vol = allreduce_total * act_bytes * 2 * (tp_size - 1)
        print(f"  {_DIM}Naiv (Reduce→Rank0+Bcast): {fmt_bytes(naive_vol)}  "
              f"({100*naive_vol/total_comm:.0f}% mehr){_R}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--vocab_size",  type=int, default=65)
    p.add_argument("--context_len", type=int, default=128)
    p.add_argument("--n_embd",      type=int, default=256)
    p.add_argument("--n_head",      type=int, default=8)
    p.add_argument("--n_layer",     type=int, default=4)
    p.add_argument("--tp_sizes",    type=str, default="1,2,4",
                   help="Komma-getrennte Liste von tp_sizes, z.B. '1,2,4,8'")
    p.add_argument("--no_splits",   action="store_true",
                   help="Nur Tabelle und Memory-Stats, keine Matrixsplit-Diagramme")
    return p.parse_args()


def visualize(cfg: GPTConfig, tp_size: int, show_splits: bool = True):
    params = build_param_table(cfg)

    print_header(cfg, tp_size)
    print_param_table(params, tp_size)
    print_memory_breakdown(params, tp_size, cfg)

    if show_splits and tp_size > 1:
        print_attention_split(cfg, tp_size)
        print_mlp_split(cfg, tp_size)

    print_comm_summary(cfg, tp_size)


def main():
    args     = parse_args()
    tp_sizes = [int(x) for x in args.tp_sizes.split(",")]
    cfg      = GPTConfig(
        vocab_size  = args.vocab_size,
        context_len = args.context_len,
        n_embd      = args.n_embd,
        n_head      = args.n_head,
        n_layer     = args.n_layer,
    )

    for tp in tp_sizes:
        if cfg.n_head % tp != 0:
            print(f"  [skip tp_size={tp}: n_head={cfg.n_head} nicht teilbar]")
            continue
        visualize(cfg, tp_size=tp, show_splits=not args.no_splits)
        print()


if __name__ == "__main__":
    main()
