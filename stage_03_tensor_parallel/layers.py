"""
Tensor-Parallel Layer-Bausteine (Megatron-LM Stil, Shoeybi et al. 2019).

Zwei Grundformen:

  ColumnParallelLinear  — teilt W spaltenweise auf
  RowParallelLinear     — teilt W zeilenweise auf

Zusammen bilden sie ein Column→Row-Paar bei dem nur EIN AllReduce nötig ist:

  X  ──[ColParallel, gather=False]──▶  H_i  ──[RowParallel]──▶  AllReduce ──▶  Y

Kommunikation: 0 im Forward bis zum Row-Ende, 1× AllReduce am Ausgang.
               1× AllReduce im Backward (dual zur Forward-Kommunikation).
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from core import get_tp_rank, get_tp_world_size, tp_all_reduce, tp_all_gather
# Shared softmax path: uses the custom CUDA kernel when available (same as the
# stage-1 reference model), else falls back to F.softmax. Keeping both models on
# the same path makes the TP correctness test a like-for-like comparison.
from core.fused_softmax import fused_softmax


# ---------------------------------------------------------------------------
# Autograd-Funktionen für korrekte Gradient-Weitergabe
# ---------------------------------------------------------------------------

class _AllReduceFn(torch.autograd.Function):
    """
    Forward:  AllReduce (summiert partielle Ausgaben aller TP-Ranks).
    Backward: Identity (Gradient wird 1:1 weitergeleitet — jeder Rank
              hat denselben Gradienten nach dem Forward-AllReduce).
    """
    @staticmethod
    def forward(ctx, x: torch.Tensor) -> torch.Tensor:
        tp_all_reduce(x)
        return x

    @staticmethod
    def backward(ctx, grad: torch.Tensor) -> torch.Tensor:
        return grad   # kein AllReduce nötig: Gradient ist bereits vollständig


class _AllGatherFn(torch.autograd.Function):
    """
    Forward:  AllGather entlang letzter Dimension.
    Backward: ReduceScatter (dual zu AllGather).
              Jeder Rank bekommt seinen Gradienten-Slice zurück.
    """
    @staticmethod
    def forward(ctx, x: torch.Tensor) -> torch.Tensor:
        return tp_all_gather(x)

    @staticmethod
    def backward(ctx, grad: torch.Tensor) -> torch.Tensor:
        # Reduce-Scatter: jeder Rank summiert und behält seinen Slice
        tp_all_reduce(grad)
        tp_size = get_tp_world_size()
        tp_rank = get_tp_rank()
        chunk   = grad.size(-1) // tp_size
        return grad[..., tp_rank * chunk : (tp_rank + 1) * chunk].contiguous()


class _CopyToTpRegionFn(torch.autograd.Function):
    """
    Forward:  Identity (jeder Rank bekommt die vollständige Eingabe).
    Backward: AllReduce (Gradienten aus TP-Region zusammenfassen).

    Wird am Eingang einer ColumnParallel-Schicht verwendet.
    Sorgt dafür dass der Gradient korrekt akkumuliert wird.
    """
    @staticmethod
    def forward(ctx, x: torch.Tensor) -> torch.Tensor:
        return x

    @staticmethod
    def backward(ctx, grad: torch.Tensor) -> torch.Tensor:
        tp_all_reduce(grad)
        return grad


# ---------------------------------------------------------------------------
# ColumnParallelLinear
# ---------------------------------------------------------------------------

class ColumnParallelLinear(nn.Module):
    """
    Y = X @ W^T + b   mit W aufgeteilt spaltenweise.

    Jeder Rank hält W_i  der Form (out_features // tp_size, in_features).
    Forward: Y_i = X @ W_i^T  — kein AllReduce, Ausgabe bleibt aufgeteilt.

    gather_output=True  → AllGather → Y der Form (..., out_features)
    gather_output=False → Ausgabe bleibt (..., out_features // tp_size)
                          (direkte Eingabe für RowParallelLinear)

    Warum kein AllReduce im Column-Forward?
    Jeder Rank berechnet unabhängig seinen Ausgabe-Slice.
    Das AllReduce kommt erst am Ende der Row-Schicht.

    copy_to_region=True  → die Schicht wickelt ihre Eingabe in _CopyToTpRegionFn
                           (Megatrons `f`-Operator: Identity vorwärts, AllReduce im
                           Backward). Default für eine eigenständige Column-Schicht.
    copy_to_region=False → der Aufrufer hat _CopyToTpRegionFn bereits auf die
                           gemeinsame Eingabe angewandt. Nötig, wenn mehrere
                           Column-Schichten DIESELBE Eingabe teilen (q/k/v in
                           Attention) — sonst gäbe es einen redundanten Backward-
                           AllReduce pro Projektion statt einem gemeinsamen.
    """

    def __init__(self, in_features: int, out_features: int,
                 bias: bool = True, gather_output: bool = True,
                 copy_to_region: bool = True):
        super().__init__()
        tp_size = get_tp_world_size()
        tp_rank = get_tp_rank()

        assert out_features % tp_size == 0, \
            f"out_features ({out_features}) must be divisible by tp_size ({tp_size})"

        self.in_features    = in_features
        self.out_features   = out_features
        self.out_per_rank   = out_features // tp_size
        self.gather_output  = gather_output
        self.copy_to_region = copy_to_region

        # "Initialize full, then partition": initialise the FULL (out, in) matrix
        # deterministically and keep only this rank's row-slice. Every rank runs
        # identical construction with the same RNG state, so all ranks draw the
        # SAME full matrix and each takes a different slice — the shards differ AND
        # their concatenation equals a single-GPU init (Megatron-style semantics).
        # (Initialising only the local slice with the same seed would make every
        #  rank's shard identical → a degenerate [W; W] effective weight.)
        full = torch.empty(out_features, in_features)
        nn.init.normal_(full, std=math.sqrt(2.0 / (in_features + out_features)))
        rows = slice(tp_rank * self.out_per_rank, (tp_rank + 1) * self.out_per_rank)
        self.weight = nn.Parameter(full[rows].contiguous())
        self.bias   = nn.Parameter(torch.zeros(self.out_per_rank)) if bias else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Eingabe durch TP-Region kopieren (korrekte Backward-Gradients).
        # Übersprungen, wenn der Aufrufer das bereits getan hat (shared input).
        if self.copy_to_region:
            x = _CopyToTpRegionFn.apply(x)

        # Lokale Matrix-Multiplikation — jeder Rank berechnet seinen Slice
        out = F.linear(x, self.weight, self.bias)

        if self.gather_output:
            out = _AllGatherFn.apply(out)

        return out

    def extra_repr(self) -> str:
        return (f"in={self.in_features}, out={self.out_features}, "
                f"out_per_rank={self.out_per_rank}, gather={self.gather_output}")


# ---------------------------------------------------------------------------
# RowParallelLinear
# ---------------------------------------------------------------------------

class RowParallelLinear(nn.Module):
    """
    Y = X @ W^T + b   mit W aufgeteilt zeilenweise.

    Eingabe X muss bereits aufgeteilt sein: jeder Rank hält (..., in_features // tp_size).
    Jeder Rank hält W_i  der Form (out_features, in_features // tp_size).

    Forward:
      Y_i = X_i @ W_i^T          (partielles Ergebnis)
      Y   = AllReduce(Y_i)        (vollständiges Ergebnis auf allen Ranks)
      Y   = Y + bias              (Bias wird nach AllReduce addiert)

    Warum AllReduce und nicht AllGather?
    Jeder Rank hat eine *Teilsumme* des gleichen Ausgabevektors.
    AllReduce (SUM) ergibt die korrekte Gesamtsumme auf allen Ranks.
    """

    def __init__(self, in_features: int, out_features: int, bias: bool = True):
        super().__init__()
        tp_size = get_tp_world_size()
        tp_rank = get_tp_rank()

        assert in_features % tp_size == 0, \
            f"in_features ({in_features}) must be divisible by tp_size ({tp_size})"

        self.in_features  = in_features
        self.out_features = out_features
        self.in_per_rank  = in_features // tp_size

        # "Initialize full, then partition" — same rationale as ColumnParallelLinear,
        # but the input dimension (columns) is sharded here.
        full = torch.empty(out_features, in_features)
        nn.init.normal_(full, std=math.sqrt(2.0 / (in_features + out_features)))
        cols = slice(tp_rank * self.in_per_rank, (tp_rank + 1) * self.in_per_rank)
        self.weight = nn.Parameter(full[:, cols].contiguous())
        # Bias wird nach AllReduce auf allen Ranks gleich addiert → korrekt
        self.bias   = nn.Parameter(torch.zeros(out_features)) if bias else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x hat Form (..., in_per_rank) — bereits aufgeteilt
        out = F.linear(x, self.weight)          # partielle Summe, noch kein Bias

        # AllReduce summiert alle partiellen Ergebnisse
        out = _AllReduceFn.apply(out)

        if self.bias is not None:
            out = out + self.bias

        return out

    def extra_repr(self) -> str:
        return f"in={self.in_features}, out={self.out_features}, in_per_rank={self.in_per_rank}"


# ---------------------------------------------------------------------------
# Parallel Causal Self-Attention
# ---------------------------------------------------------------------------

class ParallelCausalSelfAttention(nn.Module):
    """
    Multi-Head Attention mit Heads aufgeteilt über TP-Ranks.

    n_head_local = n_head // tp_size  Heads pro Rank.

    Q/K/V-Projektion  →  drei separate ColumnParallel(gather=False).
      Jeder Rank berechnet Q,K,V für seine n_head_local Heads.
      Kein AllGather — Ausgabe bleibt aufgeteilt.

      Warum drei statt einer fused QKV-Matrix? Eine fused
      ColumnParallelLinear(n_embd, 3*n_embd) würde kontiguierlich als
      [Q | K | V] geteilt → Rank 0 bekäme [Q_komplett | K_halb], also KEINE
      vollständigen Heads (verifiziert: Rank 0s "K" ist in Wahrheit Q's spätere
      Heads). Megatron behält die fused-Matmul, speichert die Gewichte aber im
      interleaved [head, 3, head_dim]-Layout, damit der Slice head-aligned ist.
      Wir nehmen drei Projektionen: Korrektheit + Klarheit statt der
      Single-GEMM-Mikrooptimierung (gleiche Anzahl AllReduces).

    Attention-Berechnung auf lokalen Heads (komplett unabhängig pro Rank).

    Output-Projektion  →  RowParallel
      Partielles Ergebnis → AllReduce → vollständige Ausgabe.

    Kommunikation pro Block: 1× AllReduce (am Ausgang der Output-Projektion).
    """

    def __init__(self, cfg):
        super().__init__()
        tp_size = get_tp_world_size()
        tp_rank = get_tp_rank()

        assert cfg.n_head % tp_size == 0, \
            f"n_head ({cfg.n_head}) must be divisible by tp_size ({tp_size})"

        self.n_head       = cfg.n_head
        self.n_embd       = cfg.n_embd
        self.n_head_local = cfg.n_head // tp_size  # Heads auf diesem Rank
        self.hd           = cfg.n_embd // cfg.n_head  # head_dim (global)
        self.scale        = self.hd ** -0.5

        # Drei separate ColumnParallel-Projektionen (gather=False): jeder Rank
        # berechnet Q/K/V nur für seine n_head_local Heads. Kontiguierlicher
        # Spalten-Split einer (n_embd, n_embd)-Matrix ist head-aligned → korrekt.
        # copy_to_region=False: die gemeinsame Eingabe wird im forward EINMAL durch
        # _CopyToTpRegionFn geschickt, nicht dreimal — so bleibt es bei einem
        # Backward-AllReduce pro Attention-Block (wie bei fused QKV).
        self.q_proj   = ColumnParallelLinear(cfg.n_embd, cfg.n_embd, bias=False,
                                             gather_output=False, copy_to_region=False)
        self.k_proj   = ColumnParallelLinear(cfg.n_embd, cfg.n_embd, bias=False,
                                             gather_output=False, copy_to_region=False)
        self.v_proj   = ColumnParallelLinear(cfg.n_embd, cfg.n_embd, bias=False,
                                             gather_output=False, copy_to_region=False)
        # RowParallel: AllReduce am Ende
        self.out_proj = RowParallelLinear(cfg.n_embd, cfg.n_embd, bias=False)

        self.attn_drop  = nn.Dropout(cfg.dropout)
        self.resid_drop = nn.Dropout(cfg.dropout)

        self.register_buffer(
            "mask",
            torch.tril(torch.ones(cfg.context_len, cfg.context_len))
                  .view(1, 1, cfg.context_len, cfg.context_len),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, C = x.shape
        C_local = self.n_head_local * self.hd  # n_embd auf diesem Rank

        # Gemeinsamer `f`-Operator für alle drei Projektionen: Identity im Forward,
        # EIN AllReduce im Backward (statt drei). Danach teilen sich q/k/v dieselbe
        # bereits "kopierte" Eingabe.
        x = _CopyToTpRegionFn.apply(x)

        # Q/K/V-Projektion: je (..., C_local) — nur die Heads dieses Ranks
        q = self.q_proj(x)
        k = self.k_proj(x)
        v = self.v_proj(x)

        # Reshape für Multi-Head (nur lokale Heads)
        q = q.view(B, T, self.n_head_local, self.hd).transpose(1, 2)
        k = k.view(B, T, self.n_head_local, self.hd).transpose(1, 2)
        v = v.view(B, T, self.n_head_local, self.hd).transpose(1, 2)

        # Standard Causal Attention (lokal, kein Kommunikations-Overhead)
        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = attn.masked_fill(self.mask[:, :, :T, :T] == 0, float("-inf"))
        attn = fused_softmax(attn)
        attn = self.attn_drop(attn)

        out = (attn @ v).transpose(1, 2).contiguous().view(B, T, C_local)

        # RowParallel + AllReduce: vollständige Ausgabe auf allen Ranks
        return self.resid_drop(self.out_proj(out))


# ---------------------------------------------------------------------------
# Parallel MLP
# ---------------------------------------------------------------------------

class ParallelMLP(nn.Module):
    """
    Feed-Forward mit Column→Row-Paar.

    fc1: ColumnParallel(gather=False)
      Jeder Rank berechnet 4*n_embd // tp_size Aktivierungen.
      Keine Kommunikation.

    Activation + Dropout: lokal auf dem geteilten Tensor.

    fc2: RowParallel
      AllReduce am Ende.

    Resultat: ein AllReduce für das gesamte MLP.
    Naiv (ohne TP) hätte man 0 AllReduce — hier zahlt man also 1×
    für das gesamte MLP (und 1× für Attention) = 2× pro Transformer-Block.
    """

    def __init__(self, cfg):
        super().__init__()
        self.fc1  = ColumnParallelLinear(cfg.n_embd, 4 * cfg.n_embd, gather_output=False)
        self.fc2  = RowParallelLinear(4 * cfg.n_embd, cfg.n_embd)
        self.act  = nn.GELU()
        self.drop = nn.Dropout(cfg.dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # fc1 → act → drop: kein AllReduce (Tensor bleibt aufgeteilt)
        # fc2: AllReduce am Ausgang
        return self.drop(self.fc2(self.act(self.fc1(x))))
