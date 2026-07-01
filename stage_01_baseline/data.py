"""
Character-level dataset (tinyshakespeare).

Downloads ~1 MB on first run, then caches locally.
"""

import os
import urllib.request
import numpy as np
import torch

_URL = "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"


class CharDataset:
    def __init__(self, context_len: int = 128, cache_dir: str | None = None):
        if cache_dir is None:
            cache_dir = os.path.join(os.path.dirname(__file__), ".data")
        os.makedirs(cache_dir, exist_ok=True)

        path = os.path.join(cache_dir, "shakespeare.txt")
        if not os.path.exists(path):
            print("Downloading tinyshakespeare (~1 MB) ...")
            urllib.request.urlretrieve(_URL, path)

        text = open(path, encoding="utf-8").read()

        chars = sorted(set(text))
        self.vocab_size = len(chars)
        self.stoi = {c: i for i, c in enumerate(chars)}
        self.itos = {i: c for i, c in enumerate(chars)}
        self.data = np.array([self.stoi[c] for c in text], dtype=np.int64)
        self.context_len = context_len

    def decode(self, ids) -> str:
        return "".join(self.itos[i] for i in ids)


def get_batch(
    dataset: CharDataset,
    batch_size: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Sample random (x, y) pairs where y = x shifted by one token."""
    n = len(dataset.data) - dataset.context_len - 1
    offsets = np.random.randint(0, n, size=batch_size)

    x = torch.stack([
        torch.from_numpy(dataset.data[i : i + dataset.context_len].copy())
        for i in offsets
    ]).to(device)

    y = torch.stack([
        torch.from_numpy(dataset.data[i + 1 : i + 1 + dataset.context_len].copy())
        for i in offsets
    ]).to(device)

    return x, y
