from __future__ import annotations

import random
from typing import Iterable

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from .data import CharVocab, TokenVocab, cipher_to_pair_tokens


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def select_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def train_one_epoch(
    model: torch.nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    label_smoothing: float = 0.0,
    grad_clip: float | None = None,
    log_every: int = 50,
    step_offset: int = 0,
    log_fn: callable | None = None,
) -> tuple[float, int]:
    model.train()
    running = 0.0
    step = step_offset
    for batch_idx, (x, y, m) in enumerate(loader, 1):
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        m = m.to(device, non_blocking=True)
        optimizer.zero_grad()
        logits = model(x)
        loss = F.cross_entropy(logits[m], y[m], label_smoothing=label_smoothing)
        loss.backward()
        if grad_clip and grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        optimizer.step()
        running += loss.item()
        step += 1
        if log_every and batch_idx % log_every == 0:
            avg_loss = running / batch_idx
            if log_fn:
                log_fn({"train_loss": avg_loss}, step)
            print(f"train step {batch_idx}/{len(loader)} loss {avg_loss:.4f}")
    return running / max(len(loader), 1), step


def evaluate_loss(
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
    label_smoothing: float = 0.0,
    log_fn: callable | None = None,
    step: int | None = None,
) -> float:
    model.eval()
    running = 0.0
    with torch.no_grad():
        for x, y, m in loader:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            m = m.to(device, non_blocking=True)
            logits = model(x)
            loss = F.cross_entropy(logits[m], y[m], label_smoothing=label_smoothing)
            running += loss.item()
    avg = running / max(len(loader), 1)
    if log_fn:
        log_fn({"val_loss": avg}, step)
    return avg


def predict_lines(
    model: torch.nn.Module,
    lines: Iterable[str],
    pair_vocab: TokenVocab,
    out_vocab: CharVocab,
    seq_len: int,
    stride: int,
    device: torch.device,
) -> list[str]:
    model.eval()
    all_preds: list[str] = []
    with torch.no_grad():
        for line in lines:
            c_tokens = cipher_to_pair_tokens(line)
            x_full = pair_vocab.encode(c_tokens)
            length = len(x_full)
            if length == 0:
                all_preds.append("")
                continue
            logits_sum = torch.zeros((length, len(out_vocab.itos)), device=device)
            counts = torch.zeros((length, 1), device=device)
            for i in range(0, length, stride):
                x_chunk = x_full[i : i + seq_len]
                if not x_chunk:
                    break
                x_tensor = torch.tensor([x_chunk], dtype=torch.long, device=device)
                logits = model(x_tensor)[0]
                chunk_len = logits.shape[0]
                logits_sum[i : i + chunk_len] += logits
                counts[i : i + chunk_len] += 1
            avg_logits = logits_sum / counts.clamp(min=1)
            pred_ids = torch.argmax(avg_logits, dim=-1).cpu().tolist()
            all_preds.append(out_vocab.decode(pred_ids))
    return all_preds
