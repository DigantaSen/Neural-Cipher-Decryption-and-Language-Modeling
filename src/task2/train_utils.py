from __future__ import annotations

import logging
import math
import random

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader


def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def select_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def evaluate_ppl(model: torch.nn.Module, loader: DataLoader, device: torch.device, mask_only: bool = False) -> float:
    model.eval()
    total_loss = 0.0
    total_toks = 0
    with torch.no_grad():
        for x, y in loader:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            logits = model(x)
            batch_size, seq_len, vocab_size = logits.shape
            if mask_only:
                mask = y != -100
                if mask.sum() == 0:
                    continue
                loss = F.cross_entropy(logits[mask], y[mask], reduction="sum")
                total_toks += int(mask.sum().item())
            else:
                loss = F.cross_entropy(logits.view(batch_size * seq_len, vocab_size), y.view(batch_size * seq_len), reduction="sum")
                total_toks += batch_size * seq_len
            total_loss += float(loss.item())
    return math.exp(total_loss / max(total_toks, 1))


def train_model(
    model: torch.nn.Module,
    train_dl: DataLoader,
    val_dl: DataLoader,
    cfg: dict,
    device: torch.device,
    mask_only: bool = False,
    tag: str = "model",
    log_fn: callable | None = None,
    logger: logging.Logger | None = None,
) -> tuple[dict, float, list[dict]]:
    opt = torch.optim.Adam(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(
        opt,
        mode="min",
        factor=0.5,
        patience=cfg["lr_patience"],
        min_lr=cfg["min_lr"],
    )

    best_ppl = float("inf")
    best_state = None
    no_improve = 0
    step = 0
    history: list[dict] = []

    for epoch in range(1, cfg["epochs"] + 1):
        model.train()
        run_loss = 0.0
        run_toks = 0
        for batch_idx, (x, y) in enumerate(train_dl, 1):
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)

            opt.zero_grad()
            logits = model(x)
            batch_size, seq_len, vocab_size = logits.shape

            if mask_only:
                mask = y != -100
                if mask.sum() == 0:
                    continue
                loss = F.cross_entropy(logits[mask], y[mask], label_smoothing=cfg["label_smoothing"])
                tok_count = int(mask.sum().item())
            else:
                loss = F.cross_entropy(
                    logits.view(batch_size * seq_len, vocab_size),
                    y.view(batch_size * seq_len),
                    label_smoothing=cfg["label_smoothing"],
                )
                tok_count = batch_size * seq_len

            loss.backward()
            if cfg["grad_clip"] > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["grad_clip"])
            opt.step()

            run_loss += float(loss.item()) * tok_count
            run_toks += tok_count
            step += 1

            if cfg["log_every"] and batch_idx % cfg["log_every"] == 0:
                avg_loss = run_loss / max(run_toks, 1)
                print(f"[{tag}] epoch={epoch} step={batch_idx}/{len(train_dl)} loss={avg_loss:.4f}")
                if logger:
                    logger.info("[%s] epoch=%s step=%s/%s loss=%.4f", tag, epoch, batch_idx, len(train_dl), avg_loss)
                if log_fn:
                    log_fn({f"{tag}_train_loss": avg_loss}, step)

        val_ppl = evaluate_ppl(model, val_dl, device=device, mask_only=mask_only)
        train_loss_epoch = run_loss / max(run_toks, 1)
        history.append(
            {
                "epoch": epoch,
                "train_loss": float(train_loss_epoch),
                "val_ppl": float(val_ppl),
            }
        )
        sched.step(val_ppl)
        print(f"[{tag}] epoch={epoch} val_ppl={val_ppl:.2f}")
        if logger:
            logger.info("[%s] epoch=%s train_loss=%.4f val_ppl=%.2f", tag, epoch, train_loss_epoch, val_ppl)
        if log_fn:
            log_fn({f"{tag}_val_ppl": val_ppl, "epoch": epoch}, step)

        if val_ppl < best_ppl:
            best_ppl = val_ppl
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            no_improve = 0
        else:
            no_improve += 1

        if no_improve >= cfg["early_stop_patience"]:
            print(f"[{tag}] early stop at epoch {epoch}, best_val_ppl={best_ppl:.2f}")
            if logger:
                logger.info("[%s] early stop at epoch %s best_val_ppl=%.2f", tag, epoch, best_ppl)
            break

    if best_state is None:
        best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        best_ppl = evaluate_ppl(model, val_dl, device=device, mask_only=mask_only)

    return best_state, best_ppl, history
