from __future__ import annotations

import json
import logging
from pathlib import Path

import matplotlib.pyplot as plt
import torch
from torch.utils.data import DataLoader

from ..utils.hf_wandb import finish_wandb, init_wandb, log_wandb, push_to_hub, pull_from_hub
from .config import load_config
from .data import MLMDataset, NWPDataset, WordVocab, load_word_corpus, split_ids
from .models import BiLSTMMLM, SSMLanguageModel
from .train_utils import evaluate_ppl, select_device, set_seed, train_model


def _resolve_outputs(cfg: dict) -> dict[str, Path]:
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


def _build_model(model_type: str, cfg: dict, vocab_size: int, pad_id: int) -> torch.nn.Module:
    if model_type == "ssm":
        return SSMLanguageModel(
            vocab_size=vocab_size,
            embed_dim=cfg["model"]["embed_dim"],
            d_state=cfg["model"]["d_state"],
            num_layers=cfg["model"]["num_layers"],
            dropout=cfg["model"]["dropout"],
            pad_id=pad_id,
        )
    return BiLSTMMLM(
        vocab_size=vocab_size,
        embed_dim=cfg["model"]["embed_dim"],
        hidden_dim=cfg["model"]["hidden_dim"],
        num_layers=cfg["model"]["num_layers"],
        dropout=cfg["model"]["dropout"],
        pad_id=pad_id,
    )


def _build_loaders(model_type: str, cfg: dict, train_ids: torch.Tensor, val_ids: torch.Tensor, mask_id: int, pad_id: int, cuda_available: bool) -> tuple[DataLoader, DataLoader, bool]:
    if model_type == "ssm":
        train_ds = NWPDataset(
            train_ids,
            seq_len=cfg["train"]["seq_len"],
            stride=cfg["train"]["nwp_stride"],
        )
        val_ds = NWPDataset(
            val_ids,
            seq_len=cfg["train"]["seq_len"],
            stride=cfg["train"]["nwp_stride"],
        )
        mask_only = False
    else:
        train_ds = MLMDataset(
            train_ids,
            seq_len=cfg["train"]["seq_len"],
            mask_ratio=cfg["train"]["mask_ratio"],
            mask_id=mask_id,
            pad_id=pad_id,
            stride=cfg["train"]["mlm_stride"],
            seed=cfg["data"]["seed"],
        )
        val_ds = MLMDataset(
            val_ids,
            seq_len=cfg["train"]["seq_len"],
            mask_ratio=cfg["train"]["mask_ratio"],
            mask_id=mask_id,
            pad_id=pad_id,
            stride=cfg["train"]["mlm_stride"],
            seed=cfg["data"]["seed"] + 1,
        )
        mask_only = True

    train_dl = DataLoader(
        train_ds,
        batch_size=cfg["train"]["batch_size"],
        shuffle=True,
        num_workers=cfg["train"]["num_workers"],
        pin_memory=cuda_available,
    )
    val_dl = DataLoader(
        val_ds,
        batch_size=cfg["train"]["batch_size"],
        shuffle=False,
        num_workers=cfg["train"]["num_workers"],
        pin_memory=cuda_available,
    )
    return train_dl, val_dl, mask_only


def _save_metrics(results_dir: Path, metrics_name: str, val_ppl: float) -> Path:
    metrics_path = results_dir / metrics_name
    metrics_path.write_text(json.dumps({"val_ppl": float(val_ppl)}, indent=2), encoding="utf-8")
    return metrics_path


def _save_result_text(results_dir: Path, txt_name: str, val_ppl: float) -> Path:
    out_path = results_dir / txt_name
    out_path.write_text(f"val_ppl: {float(val_ppl):.6f}\n", encoding="utf-8")
    return out_path


def _setup_logger(logs_dir: Path, model_type: str) -> logging.Logger:
    logger = logging.getLogger(f"task2_{model_type}")
    logger.setLevel(logging.INFO)
    logger.propagate = False
    if logger.handlers:
        logger.handlers.clear()
    handler = logging.FileHandler(logs_dir / f"task2_{model_type}.log", mode="a", encoding="utf-8")
    handler.setFormatter(logging.Formatter("%(asctime)s | %(levelname)s | %(message)s"))
    logger.addHandler(handler)
    return logger


def _plot_task2_train(plots_dir: Path, model_type: str, history: list[dict]) -> None:
    if not history:
        return
    epochs = [x["epoch"] for x in history]
    train_loss = [x["train_loss"] for x in history]
    val_ppl = [x["val_ppl"] for x in history]

    plt.figure(figsize=(8, 5))
    plt.plot(epochs, train_loss, marker="o")
    plt.xlabel("Epoch")
    plt.ylabel("Train Loss")
    plt.title(f"Task2 {model_type.upper()} Train Loss")
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(plots_dir / f"task2_{model_type}_train_loss.png", dpi=150)
    plt.close()

    plt.figure(figsize=(8, 5))
    plt.plot(epochs, val_ppl, marker="o")
    plt.xlabel("Epoch")
    plt.ylabel("Validation Perplexity")
    plt.title(f"Task2 {model_type.upper()} Validation Perplexity")
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(plots_dir / f"task2_{model_type}_val_ppl.png", dpi=150)
    plt.close()


def _plot_task2_eval(plots_dir: Path, model_type: str, val_ppl: float) -> None:
    plt.figure(figsize=(6, 4))
    plt.bar([f"task2_{model_type}"], [val_ppl])
    plt.ylabel("Validation Perplexity")
    plt.title(f"Task2 {model_type.upper()} Eval Perplexity")
    plt.tight_layout()
    plt.savefig(plots_dir / f"task2_{model_type}_eval_ppl.png", dpi=150)
    plt.close()


def _plot_task2_comparison(results_dir: Path, plots_dir: Path) -> None:
    ssm_path = results_dir / "task2_ssm_metrics.json"
    bilstm_path = results_dir / "task2_bilstm_metrics.json"
    if not ssm_path.exists() or not bilstm_path.exists():
        return

    ssm_ppl = json.loads(ssm_path.read_text(encoding="utf-8"))["val_ppl"]
    bilstm_ppl = json.loads(bilstm_path.read_text(encoding="utf-8"))["val_ppl"]
    plt.figure(figsize=(6, 4))
    plt.bar(["SSM", "BiLSTM"], [ssm_ppl, bilstm_ppl])
    plt.ylabel("Validation Perplexity")
    plt.title("Task2 Model Comparison")
    plt.tight_layout()
    plt.savefig(plots_dir / "task2_model_comparison.png", dpi=150)
    plt.close()


def _maybe_print_comparison(results_dir: Path, current_type: str) -> None:
    ssm_path = results_dir / "task2_ssm_metrics.json"
    bilstm_path = results_dir / "task2_bilstm_metrics.json"
    if not ssm_path.exists() or not bilstm_path.exists():
        return

    ssm_ppl = json.loads(ssm_path.read_text(encoding="utf-8"))["val_ppl"]
    bilstm_ppl = json.loads(bilstm_path.read_text(encoding="utf-8"))["val_ppl"]
    print("\nTask 2 comparison (lower is better):")
    print(f"- SSM (NWP) val perplexity:    {ssm_ppl:.2f}")
    print(f"- BiLSTM (MLM) val perplexity: {bilstm_ppl:.2f}")
    better = "SSM (NWP)" if ssm_ppl < bilstm_ppl else "BiLSTM (MLM)"
    print(f"- Better perplexity in this setup: {better}")
    if current_type == "ssm":
        print("- Note: NWP and MLM perplexities are task-dependent and not directly equivalent.")


def run_task2(model_type: str, config_path: str, mode: str) -> None:
    cfg = load_config(config_path)
    set_seed(cfg["data"]["seed"])

    device = select_device()
    cuda_available = torch.cuda.is_available()

    words = load_word_corpus(cfg["data"]["plain_path"], cfg["data"]["max_words"])
    vocab = WordVocab.build(words, min_freq=cfg["data"]["min_freq"])
    token_ids = torch.tensor(vocab.encode(words), dtype=torch.long)
    train_ids, val_ids = split_ids(token_ids, train_split=cfg["data"]["train_split"])

    print(f"Task2[{model_type}] words={len(words):,} vocab={len(vocab.itos):,} train_tokens={len(train_ids):,} val_tokens={len(val_ids):,}")

    train_dl, val_dl, mask_only = _build_loaders(
        model_type=model_type,
        cfg=cfg,
        train_ids=train_ids,
        val_ids=val_ids,
        mask_id=vocab.mask_id,
        pad_id=vocab.pad_id,
        cuda_available=cuda_available,
    )

    model = _build_model(model_type, cfg, vocab_size=len(vocab.itos), pad_id=vocab.pad_id).to(device)

    outputs = _resolve_outputs(cfg)
    logger = _setup_logger(outputs["logs_dir"], model_type)
    ckpt_path = outputs["checkpoints_dir"] / cfg["runtime"]["checkpoint_name"]
    logger.info("starting task2 run mode=%s config=%s", mode, config_path)

    wandb_run = None
    if cfg["runtime"].get("use_wandb", False):
        wandb_run = init_wandb(
            project=cfg["runtime"]["wandb_project"],
            config=cfg,
            name=cfg["runtime"].get("wandb_name"),
        )

    if mode in {"train", "both"}:
        best_state, best_ppl, history = train_model(
            model=model,
            train_dl=train_dl,
            val_dl=val_dl,
            cfg=cfg["train"],
            device=device,
            mask_only=mask_only,
            tag=model_type.upper(),
            log_fn=log_wandb if wandb_run else None,
            logger=logger,
        )
        model.load_state_dict(best_state)

        torch.save(
            {
                "model_state_dict": model.state_dict(),
                "vocab_itos": vocab.itos,
                "config": cfg,
                "task": model_type,
                "best_val_ppl": float(best_ppl),
            },
            ckpt_path,
        )
        print(f"saved checkpoint: {ckpt_path}")
        logger.info("saved checkpoint: %s", ckpt_path)

        _save_metrics(outputs["results_dir"], cfg["runtime"]["metrics_name"], best_ppl)
        _save_result_text(outputs["results_dir"], _result_txt_name(cfg), best_ppl)
        _plot_task2_train(outputs["plots_dir"], model_type, history)
        _plot_task2_eval(outputs["plots_dir"], model_type, best_ppl)

        if cfg["runtime"].get("hf_repo_id"):
            push_to_hub(
                path=str(ckpt_path),
                repo_id=cfg["runtime"]["hf_repo_id"],
                path_in_repo=cfg["runtime"]["checkpoint_name"],
            )

    if mode in {"evaluate", "both"}:
        if not ckpt_path.exists():
            if cfg["runtime"].get("hf_repo_id"):
                downloaded = pull_from_hub(
                    repo_id=cfg["runtime"]["hf_repo_id"],
                    filename=cfg["runtime"]["checkpoint_name"],
                    local_dir=str(outputs["checkpoints_dir"])
                )
                ckpt_path = Path(downloaded)
            else:
                raise FileNotFoundError(f"Checkpoint not found at {ckpt_path}")

        ckpt = torch.load(ckpt_path, map_location=device)
        model.load_state_dict(ckpt["model_state_dict"])
        model.eval()

        val_ppl = evaluate_ppl(model, val_dl, device=device, mask_only=mask_only)
        print(f"evaluation perplexity: {val_ppl:.2f}")
        logger.info("evaluation perplexity: %.2f", val_ppl)
        _save_metrics(outputs["results_dir"], cfg["runtime"]["metrics_name"], val_ppl)
        _save_result_text(outputs["results_dir"], _result_txt_name(cfg), val_ppl)
        _plot_task2_eval(outputs["plots_dir"], model_type, val_ppl)
        if wandb_run:
            log_wandb({"eval_val_ppl": val_ppl})

    _maybe_print_comparison(outputs["results_dir"], current_type=model_type)
    _plot_task2_comparison(outputs["results_dir"], outputs["plots_dir"])

    if wandb_run:
        finish_wandb()
    logger.info("finished task2 run")
