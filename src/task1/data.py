from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import torch
from torch.utils.data import TensorDataset


PAD_TOKEN = "<pad>"


@dataclass
class CharVocab:
    stoi: dict
    itos: list
    pad_token: str = PAD_TOKEN

    @classmethod
    def build(cls, texts: Iterable[str], pad_token: str = PAD_TOKEN) -> "CharVocab":
        syms = sorted({c for t in texts for c in t})
        itos = [pad_token] + syms
        stoi = {c: i for i, c in enumerate(itos)}
        return cls(stoi=stoi, itos=itos, pad_token=pad_token)

    def encode(self, text: str) -> list[int]:
        return [self.stoi[c] for c in text]

    def decode(self, ids: Iterable[int]) -> str:
        return "".join(self.itos[i] for i in ids if self.itos[i] != self.pad_token)

    @property
    def pad_id(self) -> int:
        return self.stoi[self.pad_token]

    @classmethod
    def from_itos(cls, itos: list[str], pad_token: str = PAD_TOKEN) -> "CharVocab":
        if not itos or itos[0] != pad_token:
            itos = [pad_token] + list(itos)
        stoi = {c: i for i, c in enumerate(itos)}
        return cls(stoi=stoi, itos=itos, pad_token=pad_token)


class TokenVocab:
    def __init__(self, tokens: Iterable[str], pad_token: str = PAD_TOKEN) -> None:
        uniq = sorted(set(tokens))
        self.itos = [pad_token] + uniq
        self.stoi = {t: i for i, t in enumerate(self.itos)}
        self.pad_token = pad_token

    def encode(self, tokens: Iterable[str]) -> list[int]:
        return [self.stoi[t] for t in tokens]

    @property
    def pad_id(self) -> int:
        return self.stoi[self.pad_token]

    @classmethod
    def from_itos(cls, itos: list[str], pad_token: str = PAD_TOKEN) -> "TokenVocab":
        if not itos or itos[0] != pad_token:
            itos = [pad_token] + list(itos)
        obj = cls([], pad_token=pad_token)
        obj.itos = list(itos)
        obj.stoi = {t: i for i, t in enumerate(obj.itos)}
        return obj


def clean_text_lines(lines: Iterable[str]) -> list[str]:
    out = []
    for x in lines:
        x = "" if x is None else str(x)
        out.append(x.replace("\t", " ").strip())
    return out


def read_lines(path: str | Path, max_lines: int | None = None) -> list[str]:
    text = Path(path).read_text(encoding="utf-8").splitlines()
    if max_lines is not None:
        text = text[:max_lines]
    return clean_text_lines(text)


def cipher_to_pair_tokens(cipher: str) -> list[str]:
    """Convert a cipher string into bigram tokens; spaces become '<sp>'."""
    out = []
    i = 0
    while i < len(cipher):
        if cipher[i] == " ":
            out.append("<sp>")
            i += 1
        else:
            out.append(cipher[i : i + 2] if i + 1 < len(cipher) else cipher[i])
            i += 2
    return out


def build_task1_windows(
    ciphers: list[str],
    plains: list[str],
    pair_vocab: TokenVocab,
    out_vocab: CharVocab,
    seq_len: int,
    stride: int,
) -> list[tuple[list[int], list[int]]]:
    windows: list[tuple[list[int], list[int]]] = []
    for c_text, p_text in zip(ciphers, plains):
        c_tokens = cipher_to_pair_tokens(c_text)
        x_full = pair_vocab.encode(c_tokens)
        y_full = out_vocab.encode(p_text)
        min_len = min(len(x_full), len(y_full))
        x_full = x_full[:min_len]
        y_full = y_full[:min_len]
        for i in range(0, min_len, stride):
            x_win = x_full[i : i + seq_len]
            y_win = y_full[i : i + seq_len]
            if x_win:
                windows.append((x_win, y_win))
    return windows


def prepare_tensor_data(
    ciphers: list[str],
    plains: list[str],
    pair_vocab: TokenVocab,
    out_vocab: CharVocab,
    seq_len: int,
    stride: int,
) -> TensorDataset:
    windows = build_task1_windows(ciphers, plains, pair_vocab, out_vocab, seq_len, stride)
    all_x = [torch.tensor(wx, dtype=torch.long) for wx, _ in windows]
    all_y = [torch.tensor(wy, dtype=torch.long) for _, wy in windows]
    x_pad = torch.nn.utils.rnn.pad_sequence(
        all_x, batch_first=True, padding_value=pair_vocab.pad_id
    )
    y_pad = torch.nn.utils.rnn.pad_sequence(
        all_y, batch_first=True, padding_value=out_vocab.pad_id
    )
    mask = y_pad != out_vocab.pad_id
    return TensorDataset(x_pad, y_pad, mask)
