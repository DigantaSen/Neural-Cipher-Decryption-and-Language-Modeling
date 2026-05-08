from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import torch
from torch.utils.data import Dataset


PAD_TOKEN = "<PAD>"
UNK_TOKEN = "<UNK>"
MASK_TOKEN = "<MASK>"


@dataclass
class WordVocab:
    stoi: dict[str, int]
    itos: list[str]

    @classmethod
    def build(cls, words: list[str], min_freq: int) -> "WordVocab":
        freq = Counter(words)
        vocab_words = [PAD_TOKEN, UNK_TOKEN, MASK_TOKEN]
        vocab_words.extend(sorted(w for w, c in freq.items() if c >= min_freq))
        stoi = {w: i for i, w in enumerate(vocab_words)}
        return cls(stoi=stoi, itos=vocab_words)

    def encode(self, words: list[str]) -> list[int]:
        unk_id = self.stoi[UNK_TOKEN]
        return [self.stoi.get(w, unk_id) for w in words]

    @property
    def pad_id(self) -> int:
        return self.stoi[PAD_TOKEN]

    @property
    def mask_id(self) -> int:
        return self.stoi[MASK_TOKEN]


class NWPDataset(Dataset):
    """Returns (x[t:t+seq_len], y[t+1:t+seq_len+1]) pairs."""

    def __init__(self, ids: torch.Tensor, seq_len: int, stride: int = 1) -> None:
        self.ids = ids
        self.seq_len = seq_len
        self.starts = list(range(0, max(len(ids) - seq_len, 0), max(stride, 1)))

    def __len__(self) -> int:
        return len(self.starts)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        i = self.starts[idx]
        x = self.ids[i : i + self.seq_len]
        y = self.ids[i + 1 : i + self.seq_len + 1]
        return x, y


class MLMDataset(Dataset):
    """Creates (masked_input, labels) where labels=-100 for non-masked tokens."""

    def __init__(
        self,
        ids: torch.Tensor,
        seq_len: int,
        mask_ratio: float,
        mask_id: int,
        pad_id: int,
        stride: int | None = None,
        seed: int = 42,
    ) -> None:
        step = seq_len if stride is None else max(stride, 1)
        self.chunks = [ids[i : i + seq_len] for i in range(0, max(len(ids) - seq_len, 0), step)]
        self.mask_ratio = mask_ratio
        self.mask_id = mask_id
        self.pad_id = pad_id
        self.seed = seed

    def __len__(self) -> int:
        return len(self.chunks)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        chunk = self.chunks[idx].clone()
        labels = torch.full_like(chunk, -100)

        gen = torch.Generator()
        gen.manual_seed(self.seed + idx)

        is_real = chunk != self.pad_id
        prob_mask = torch.rand(len(chunk), generator=gen) < self.mask_ratio
        mask = is_real & prob_mask

        labels[mask] = chunk[mask]
        chunk[mask] = self.mask_id
        return chunk, labels


def load_word_corpus(path: str | Path, max_words: int | None = None) -> list[str]:
    raw_text = Path(path).read_text(encoding="utf-8")
    words = raw_text.lower().split()
    if max_words is not None:
        words = words[:max_words]
    return words


def split_ids(ids: torch.Tensor, train_split: float) -> tuple[torch.Tensor, torch.Tensor]:
    cut = int(len(ids) * train_split)
    return ids[:cut], ids[cut:]
