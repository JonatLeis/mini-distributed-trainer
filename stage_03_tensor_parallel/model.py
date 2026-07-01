"""
ParallelGPT — tensor-parallele Version des GPT aus Stage 1.

Änderungen gegenüber dem Baseline-Modell:
  - CausalSelfAttention  →  ParallelCausalSelfAttention
  - MLP                  →  ParallelMLP
  - Embedding + Head bleiben repliziert (kein TP — relativ klein)

Kommunikation pro Forward-Pass:
  n_layer × 2 AllReduce-Operationen (je 1 nach Attention, 1 nach MLP).
"""

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from stage_03_tensor_parallel.layers import ParallelCausalSelfAttention, ParallelMLP


@dataclass
class GPTConfig:
    vocab_size:  int   = 65
    context_len: int   = 128
    n_embd:      int   = 256
    n_head:      int   = 8
    n_layer:     int   = 4
    dropout:     float = 0.1


class ParallelTransformerBlock(nn.Module):
    def __init__(self, cfg: GPTConfig):
        super().__init__()
        self.ln1  = nn.LayerNorm(cfg.n_embd)
        self.attn = ParallelCausalSelfAttention(cfg)
        self.ln2  = nn.LayerNorm(cfg.n_embd)
        self.mlp  = ParallelMLP(cfg)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.ln1(x))   # 1× AllReduce (in out_proj)
        x = x + self.mlp(self.ln2(x))    # 1× AllReduce (in fc2)
        return x


class ParallelGPT(nn.Module):
    def __init__(self, cfg: GPTConfig):
        super().__init__()
        self.cfg = cfg

        # Embedding: repliziert auf allen Ranks (klein, kein TP nötig)
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.n_embd)
        self.pos_emb = nn.Embedding(cfg.context_len, cfg.n_embd)
        self.drop    = nn.Dropout(cfg.dropout)

        self.blocks = nn.ModuleList([
            ParallelTransformerBlock(cfg) for _ in range(cfg.n_layer)
        ])
        self.ln_f = nn.LayerNorm(cfg.n_embd)

        # LM-Head: repliziert, weight-tied mit tok_emb
        self.head        = nn.Linear(cfg.n_embd, cfg.vocab_size, bias=False)
        self.head.weight = self.tok_emb.weight

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, std=0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Embedding):
                nn.init.normal_(m.weight, std=0.02)

    def forward(
        self,
        idx: torch.Tensor,
        targets: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        B, T = idx.shape
        pos  = torch.arange(T, device=idx.device).unsqueeze(0)
        x    = self.drop(self.tok_emb(idx) + self.pos_emb(pos))

        for block in self.blocks:
            x = block(x)

        x      = self.ln_f(x)
        logits = self.head(x)

        loss = None
        if targets is not None:
            loss = F.cross_entropy(
                logits.view(-1, logits.size(-1)),
                targets.view(-1),
            )

        return logits, loss

    def num_params(self) -> int:
        return sum(p.numel() for p in self.parameters())
