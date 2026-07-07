"""GPT-tiny, single-GPU baseline. Pre-norm decoder, same as GPT-2.

Written to be easy to shard in stage 3: attention splits QKV by head,
MLP becomes column-parallel fc1 + row-parallel fc2.
"""

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

# shared softmax path with stage-3 TP attention (custom kernel or F.softmax
# fallback), so both models run the exact same code. See core/fused_softmax.
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from core.fused_softmax import fused_softmax as _softmax


@dataclass
class GPTConfig:
    vocab_size:  int   = 65      # tinyshakespeare has ~65 unique chars
    context_len: int   = 128
    n_embd:      int   = 256
    n_head:      int   = 8       # has to divide n_embd
    n_layer:     int   = 4
    dropout:     float = 0.1


class CausalSelfAttention(nn.Module):
    """Multi-head causal self-attention. Stage 3 swaps this for a TP version
    that splits n_head across GPUs."""

    def __init__(self, cfg: GPTConfig):
        super().__init__()
        assert cfg.n_embd % cfg.n_head == 0
        self.n_head  = cfg.n_head
        self.n_embd  = cfg.n_embd
        self.hd      = cfg.n_embd // cfg.n_head   # head_dim
        self.scale   = self.hd ** -0.5

        # fused QKV: one matmul instead of three
        self.qkv      = nn.Linear(cfg.n_embd, 3 * cfg.n_embd, bias=False)
        self.out_proj = nn.Linear(cfg.n_embd, cfg.n_embd,     bias=False)
        self.attn_drop  = nn.Dropout(cfg.dropout)
        self.resid_drop = nn.Dropout(cfg.dropout)

        # lower-triangular causal mask, buffer so it follows .to(device)
        self.register_buffer(
            "mask",
            torch.tril(torch.ones(cfg.context_len, cfg.context_len))
                  .view(1, 1, cfg.context_len, cfg.context_len),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, C = x.shape

        # (B, T, 3C) -> three (B, T, C)
        q, k, v = self.qkv(x).split(self.n_embd, dim=-1)

        # (B, n_head, T, head_dim) for the batched matmul
        def _split_heads(t):
            return t.view(B, T, self.n_head, self.hd).transpose(1, 2)

        q, k, v = _split_heads(q), _split_heads(k), _split_heads(v)

        # scaled dot-product attention, causal
        attn = (q @ k.transpose(-2, -1)) * self.scale          # (B, nh, T, T)
        attn = attn.masked_fill(self.mask[:, :, :T, :T] == 0, float("-inf"))
        attn = _softmax(attn)
        attn = self.attn_drop(attn)

        out = (attn @ v).transpose(1, 2).contiguous().view(B, T, C)
        return self.resid_drop(self.out_proj(out))


class MLP(nn.Module):
    """Position-wise FFN, hidden = 4*n_embd. Stage 3: fc1 -> ColumnParallel,
    fc2 -> RowParallel."""

    def __init__(self, cfg: GPTConfig):
        super().__init__()
        self.fc1  = nn.Linear(cfg.n_embd, 4 * cfg.n_embd)
        self.fc2  = nn.Linear(4 * cfg.n_embd, cfg.n_embd)
        self.act  = nn.GELU()
        self.drop = nn.Dropout(cfg.dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.drop(self.fc2(self.act(self.fc1(x))))


class TransformerBlock(nn.Module):
    def __init__(self, cfg: GPTConfig):
        super().__init__()
        self.ln1  = nn.LayerNorm(cfg.n_embd)
        self.attn = CausalSelfAttention(cfg)
        self.ln2  = nn.LayerNorm(cfg.n_embd)
        self.mlp  = MLP(cfg)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.ln1(x))   # pre-norm attn + residual
        x = x + self.mlp(self.ln2(x))    # pre-norm MLP + residual
        return x


class GPT(nn.Module):
    def __init__(self, cfg: GPTConfig):
        super().__init__()
        self.cfg = cfg

        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.n_embd)
        self.pos_emb = nn.Embedding(cfg.context_len, cfg.n_embd)
        self.drop    = nn.Dropout(cfg.dropout)

        self.blocks = nn.ModuleList([TransformerBlock(cfg) for _ in range(cfg.n_layer)])
        self.ln_f   = nn.LayerNorm(cfg.n_embd)

        # LM head, weight-tied with the token embedding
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
        assert T <= self.cfg.context_len, f"Sequence too long: {T} > {self.cfg.context_len}"

        positions = torch.arange(T, device=idx.device).unsqueeze(0)  # (1, T)
        x = self.drop(self.tok_emb(idx) + self.pos_emb(positions))

        for block in self.blocks:
            x = block(x)

        x      = self.ln_f(x)
        logits = self.head(x)   # (B, T, vocab_size)

        loss = None
        if targets is not None:
            loss = F.cross_entropy(
                logits.view(-1, logits.size(-1)),
                targets.view(-1),
            )

        return logits, loss

    def num_params(self) -> int:
        return sum(p.numel() for p in self.parameters())

    @torch.no_grad()
    def generate(self, idx: torch.Tensor, max_new_tokens: int, temperature: float = 1.0) -> torch.Tensor:
        for _ in range(max_new_tokens):
            ctx = idx[:, -self.cfg.context_len:]
            logits, _ = self(ctx)
            logits = logits[:, -1, :] / temperature
            probs  = F.softmax(logits, dim=-1)
            next_tok = torch.multinomial(probs, num_samples=1)
            idx = torch.cat([idx, next_tok], dim=1)
        return idx
