from __future__ import annotations

import json
import logging
from pathlib import Path

import matplotlib.pyplot as plt
import torch
from torch.utils.data import DataLoader
from ..utils.hf_wandb import init_wandb, log_wandb, finish_wandb, push_to_hub, pull_from_hub
from .config import load_config
from .data import CharVocab, TokenVocab, read_lines, prepare_tensor_data, cipher_to_pair_tokens
from .metrics import corpus_decrypt_metrics
from .models import DigitToCharRNN, DigitToCharLSTM
from .train_utils import (
    evaluate_loss,
    predict_lines,
    select_device,
    set_seed,
    train_one_epoch,
)


def _resolve_outputs(cfg: dict) -> dict:
    output_dir = Path(cfg["runtime"]["output_dir"])
    checkpoints_dir = Path(cfg["runtime"]["checkpoints_dir"])
    results_dir = Path(cfg["runtime"]["results_dir"])
    logs_dir = output_dir / "logs"
    plots_dir = output_dir / "plots"
    output_dir.mkdir(parents=True, exist_ok=True)
    checkpoints_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)
    logs_dir.mkdir(parents=True, exist_ok=True)
    plots_dir.mkdir(parents=True, exist_ok=True)
    return {
        "output_dir": output_dir,
        "checkpoints_dir": checkpoints_dir,
        "results_dir": results_dir,
        "logs_dir": logs_dir,
        "plots_dir": plots_dir,
    }


def _result_txt_name(cfg: dict) -> str:
    stem = Path(cfg["runtime"]["checkpoint_name"]).stem
    return f"{stem}.txt"


def _write_result_text(results_dir: Path, txt_name: str, metrics: dict) -> Path:
    lines = [
        f"char_accuracy: {metrics['char_accuracy']:.6f}",
        f"word_accuracy: {metrics['word_accuracy']:.6f}",
        f"avg_levenshtein: {metrics['avg_levenshtein']:.6f}",
    ]
    out_path = results_dir / txt_name
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out_path


def _setup_logger(logs_dir: Path, model_type: str) -> logging.Logger:
    logger = logging.getLogger(f"task1_{model_type}")
    logger.setLevel(logging.INFO)
    logger.propagate = False
    if logger.handlers:
        logger.handlers.clear()
    handler = logging.FileHandler(logs_dir / f"task1_{model_type}.log", mode="a", encoding="utf-8")
    handler.setFormatter(logging.Formatter("%(asctime)s | %(levelname)s | %(message)s"))
    logger.addHandler(handler)
    return logger


def _log(logger: logging.Logger, message: str) -> None:
    print(message)
    logger.info(message)


def _plot_task1_curves(plots_dir: Path, model_type: str, history: list[dict]) -> None:
    if not history:
        return

    epochs = [x["epoch"] for x in history]
    train_loss = [x["train_loss"] for x in history]
    val_loss = [x["val_loss"] for x in history]
    char_acc = [x["char_accuracy"] for x in history]
    word_acc = [x["word_accuracy"] for x in history]

    plt.figure(figsize=(8, 5))
    plt.plot(epochs, train_loss, marker="o", label="train_loss")
    plt.plot(epochs, val_loss, marker="o", label="val_loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title(f"Task1 {model_type.upper()} Loss Curves")
    plt.grid(alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(plots_dir / f"task1_{model_type}_loss.png", dpi=150)
    plt.close()

    plt.figure(figsize=(8, 5))
    plt.plot(epochs, char_acc, marker="o", label="char_accuracy")
    plt.plot(epochs, word_acc, marker="o", label="word_accuracy")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.title(f"Task1 {model_type.upper()} Accuracy Curves")
    plt.grid(alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(plots_dir / f"task1_{model_type}_accuracy.png", dpi=150)
    plt.close()


def _plot_task1_eval(plots_dir: Path, model_type: str, metrics: dict) -> None:
    labels = ["char_accuracy", "word_accuracy"]
    values = [metrics["char_accuracy"], metrics["word_accuracy"]]
    plt.figure(figsize=(7, 4))
    plt.bar(labels, values)
    plt.ylim(0.0, 1.0)
    plt.title(f"Task1 {model_type.upper()} Evaluation Accuracy")
    plt.tight_layout()
    plt.savefig(plots_dir / f"task1_{model_type}_eval_accuracy.png", dpi=150)
    plt.close()


def _build_model(model_type: str, cfg: dict, in_vocab: int, out_vocab: int) -> torch.nn.Module:
    if model_type == "rnn":
        return DigitToCharRNN(
            in_vocab,
            out_vocab,
            cfg["model"]["embed_dim"],
            cfg["model"]["hidden_dim"],
            cfg["model"]["num_layers"],
            cfg["model"]["dropout"],
        )
    return DigitToCharLSTM(
        in_vocab,
        out_vocab,
        cfg["model"]["embed_dim"],
        cfg["model"]["hidden_dim"],
        cfg["model"]["num_layers"],
        cfg["model"]["dropout"],
    )


def _split_data(cipher_lines: list[str], plain_lines: list[str], cfg: dict) -> dict:
    max_lines = cfg["data"]["max_lines"]
    n = min(max_lines, len(cipher_lines), len(plain_lines))
    cipher_used = cipher_lines[:n]
    plain_used = plain_lines[:n]
    rng = torch.Generator().manual_seed(cfg["data"]["seed"])
    perm = torch.randperm(n, generator=rng).tolist()
    cut = int((1.0 - cfg["data"]["val_ratio"]) * n)
    train_idx, val_idx = perm[:cut], perm[cut:]
    train_cipher = [cipher_used[i] for i in train_idx]
    train_plain = [plain_used[i] for i in train_idx]
    val_cipher = [cipher_used[i] for i in val_idx]
    val_plain = [plain_used[i] for i in val_idx]
    return {
        "train_cipher": train_cipher,
        "train_plain": train_plain,
        "val_cipher": val_cipher,
        "val_plain": val_plain,
        "all_cipher": cipher_used,
        "all_plain": plain_used,
    }


def _log_samples(
    cipher_lines: list[str],
    pred_lines: list[str],
    plain_lines: list[str],
    sample_count: int,
    max_preview_chars: int,
) -> None:
    print("\nSample predictions:")
    for i in range(min(sample_count, len(cipher_lines))):
        print(f"[{i}] cipher: {cipher_lines[i][:max_preview_chars]}")
        print(f"[{i}] pred  : {pred_lines[i][:max_preview_chars]}")
        print(f"[{i}] gold  : {plain_lines[i][:max_preview_chars]}\n")


def run_task1(model_type: str, config_path: str, mode: str) -> None:
    cfg = load_config(config_path)
    set_seed(cfg["data"]["seed"])
    device = select_device()

    cipher_lines = read_lines(cfg["data"]["cipher_path"], cfg["data"]["max_lines"])
    plain_lines = read_lines(cfg["data"]["plain_path"], cfg["data"]["max_lines"])
    data_split = _split_data(cipher_lines, plain_lines, cfg)

    pair_tokens = []
    for line in data_split["all_cipher"]:
        pair_tokens.extend(cipher_to_pair_tokens(line))

    pair_vocab = TokenVocab(pair_tokens)
    out_vocab = CharVocab.build(data_split["all_plain"])

    outputs = _resolve_outputs(cfg)
    logger = _setup_logger(outputs["logs_dir"], model_type)
    ckpt_name = cfg["runtime"]["checkpoint_name"]
    ckpt_path = outputs["checkpoints_dir"] / ckpt_name
    logger.info("starting task1 run mode=%s config=%s", mode, config_path)

    model = _build_model(model_type, cfg, len(pair_vocab.itos), len(out_vocab.itos)).to(device)
    optimizer = torch.optim.Adam(
        model.parameters(), lr=cfg["train"]["lr"], weight_decay=cfg["train"]["weight_decay"]
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="max",
        factor=0.5,
        patience=cfg["train"]["lr_patience"],
        min_lr=cfg["train"]["min_lr"],
    )

    wandb_run = None
    if cfg["runtime"]["use_wandb"]:
        wandb_run = init_wandb(
            project=cfg["runtime"]["wandb_project"],
            config=cfg,
            name=cfg["runtime"]["wandb_name"],
        )

    if mode in {"train", "both"}:
        train_dataset = prepare_tensor_data(
            data_split["train_cipher"],
            data_split["train_plain"],
            pair_vocab,
            out_vocab,
            cfg["train"]["seq_len"],
            cfg["train"]["stride"],
        )
        val_dataset = prepare_tensor_data(
            data_split["val_cipher"],
            data_split["val_plain"],
            pair_vocab,
            out_vocab,
            cfg["train"]["seq_len"],
            cfg["train"]["stride"],
        )
        train_loader = DataLoader(
            train_dataset,
            batch_size=cfg["train"]["batch_size"],
            shuffle=True,
            num_workers=cfg["train"]["num_workers"],
            pin_memory=True,
        )
        val_loader = DataLoader(
            val_dataset,
            batch_size=cfg["train"]["batch_size"],
            shuffle=False,
            num_workers=cfg["train"]["num_workers"],
            pin_memory=True,
        )

        best_char = -1.0
        best_state = None
        no_improve = 0
        global_step = 0
        history: list[dict] = []

        for epoch in range(1, cfg["train"]["epochs"] + 1):
            train_loss, global_step = train_one_epoch(
                model,
                train_loader,
                optimizer,
                device,
                label_smoothing=cfg["train"]["label_smoothing"],
                grad_clip=cfg["train"]["grad_clip"],
                log_every=cfg["train"]["log_every"],
                step_offset=global_step,
                log_fn=log_wandb if wandb_run else None,
            )
            val_loss = evaluate_loss(
                model,
                val_loader,
                device,
                label_smoothing=cfg["train"]["label_smoothing"],
                log_fn=log_wandb if wandb_run else None,
                step=global_step,
            )
            preds = predict_lines(
                model,
                data_split["val_cipher"],
                pair_vocab,
                out_vocab,
                cfg["train"]["seq_len"],
                cfg["train"]["infer_stride"],
                device,
            )
            metrics = corpus_decrypt_metrics(preds, data_split["val_plain"])
            _log(
                logger,
                f"epoch {epoch} train_loss {train_loss:.4f} val_loss {val_loss:.4f} "
                f"char_acc {metrics['char_accuracy']:.4f} word_acc {metrics['word_accuracy']:.4f} "
                f"lev {metrics['avg_levenshtein']:.2f}",
            )
            history.append(
                {
                    "epoch": epoch,
                    "train_loss": float(train_loss),
                    "val_loss": float(val_loss),
                    "char_accuracy": float(metrics["char_accuracy"]),
                    "word_accuracy": float(metrics["word_accuracy"]),
                }
            )
            if wandb_run:
                log_wandb(
                    {
                        "epoch": epoch,
                        "train_loss": train_loss,
                        "val_loss": val_loss,
                        "char_accuracy": metrics["char_accuracy"],
                        "word_accuracy": metrics["word_accuracy"],
                        "avg_levenshtein": metrics["avg_levenshtein"],
                    },
                    step=global_step,
                )

            scheduler.step(metrics["char_accuracy"])

            if metrics["char_accuracy"] > best_char:
                best_char = metrics["char_accuracy"]
                best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
                no_improve = 0
            else:
                no_improve += 1
            if no_improve >= cfg["train"]["early_stop_patience"]:
                _log(logger, f"early stop at epoch {epoch}")
                break

        if best_state is not None:
            model.load_state_dict(best_state)

        checkpoint_payload = {
            "model_state_dict": model.state_dict(),
            "pair_vocab_stoi": pair_vocab.stoi,
            "pair_vocab_itos": pair_vocab.itos,
            "out_vocab_stoi": out_vocab.stoi,
            "out_vocab_itos": out_vocab.itos,
            "config": cfg,
            "metrics": metrics,
        }
        torch.save(checkpoint_payload, ckpt_path)
        _log(logger, f"saved checkpoint: {ckpt_path}")

        metrics_path = outputs["results_dir"] / cfg["runtime"]["metrics_name"]
        metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
        _write_result_text(outputs["results_dir"], _result_txt_name(cfg), metrics)

        _log_samples(
            data_split["val_cipher"],
            preds,
            data_split["val_plain"],
            cfg["eval"]["sample_count"],
            cfg["eval"]["max_preview_chars"],
        )
        _plot_task1_curves(outputs["plots_dir"], model_type, history)
        logger.info("saved plots: %s and %s", outputs["plots_dir"] / f"task1_{model_type}_loss.png", outputs["plots_dir"] / f"task1_{model_type}_accuracy.png")

        if cfg["runtime"].get("hf_repo_id"):
            push_to_hub(
                str(ckpt_path),
                repo_id=cfg["runtime"]["hf_repo_id"],
                path_in_repo=ckpt_name,
            )

    if mode in {"evaluate", "both"}:
        if not ckpt_path.exists():
            if cfg["runtime"].get("hf_repo_id"):
                downloaded = pull_from_hub(
                    repo_id=cfg["runtime"]["hf_repo_id"],
                    filename=ckpt_name,
                    local_dir=str(outputs["checkpoints_dir"])
                )
                ckpt_path = Path(downloaded)
            else:
                raise FileNotFoundError(f"Checkpoint not found at {ckpt_path}")
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
        pair_vocab = TokenVocab.from_itos(ckpt["pair_vocab_itos"])
        out_vocab = CharVocab.from_itos(ckpt["out_vocab_itos"])
        model.load_state_dict(ckpt["model_state_dict"])
        model.eval()
        preds = predict_lines(
            model,
            data_split["val_cipher"],
            pair_vocab,
            out_vocab,
            cfg["train"]["seq_len"],
            cfg["train"]["infer_stride"],
            device,
        )
        metrics = corpus_decrypt_metrics(preds, data_split["val_plain"])
        _log(logger, f"evaluation metrics: {metrics}")
        _log_samples(
            data_split["val_cipher"],
            preds,
            data_split["val_plain"],
            cfg["eval"]["sample_count"],
            cfg["eval"]["max_preview_chars"],
        )

        metrics_path = outputs["results_dir"] / cfg["runtime"]["metrics_name"]
        metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
        _write_result_text(outputs["results_dir"], _result_txt_name(cfg), metrics)
        _plot_task1_eval(outputs["plots_dir"], model_type, metrics)
        logger.info("saved plot: %s", outputs["plots_dir"] / f"task1_{model_type}_eval_accuracy.png")

    if wandb_run:
        finish_wandb()
    logger.info("finished task1 run")
