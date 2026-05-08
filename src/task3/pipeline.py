from __future__ import annotations

import json
import logging
import math
from collections import Counter
from pathlib import Path

import matplotlib.pyplot as plt
import torch

from ..task1.data import CharVocab, TokenVocab, cipher_to_pair_tokens, read_lines
from ..task1.metrics import corpus_decrypt_metrics, levenshtein
from ..task1.models import DigitToCharLSTM, DigitToCharRNN
from ..task1.train_utils import select_device, set_seed
from ..task2.models import BiLSTMMLM, SSMLanguageModel
from ..utils.hf_wandb import finish_wandb, init_wandb, log_wandb, pull_from_hub
from .config import load_config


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
	metrics_name = cfg["runtime"]["metrics_name"]
	if metrics_name.endswith("_metrics.json"):
		return f"{metrics_name[:-13]}.txt"
	return f"{Path(metrics_name).stem}.txt"


def _write_result_text(results_dir: Path, txt_name: str, results: dict) -> Path:
	lines = [
		f"decryption_model: {results['setup']['decryption_model']}",
		"",
	]
	for noise_name, noise_metrics in results["noise_levels"].items():
		lines.append(f"[{noise_name}]")
		for variant_name, metric_dict in noise_metrics.items():
			lines.append(f"{variant_name}:")
			for key, value in metric_dict.items():
				if isinstance(value, float):
					lines.append(f"  {key}: {value:.6f}")
				else:
					lines.append(f"  {key}: {value}")
		lines.append("")
	out_path = results_dir / txt_name
	out_path.write_text("\n".join(lines).rstrip() + "\n", encoding="utf-8")
	return out_path


def _setup_logger(logs_dir: Path, metrics_name: str) -> logging.Logger:
	stem = Path(metrics_name).stem.replace("_metrics", "")
	logger = logging.getLogger(f"task3_{stem}")
	logger.setLevel(logging.INFO)
	logger.propagate = False
	if logger.handlers:
		logger.handlers.clear()
	handler = logging.FileHandler(logs_dir / f"{stem}.log", mode="a", encoding="utf-8")
	handler.setFormatter(logging.Formatter("%(asctime)s | %(levelname)s | %(message)s"))
	logger.addHandler(handler)
	return logger


def _plot_task3_metrics(plots_dir: Path, stem: str, results: dict) -> None:
	noise_names = list(results["noise_levels"].keys())
	if not noise_names:
		return

	metric_names = ["char_accuracy", "word_accuracy", "bleu", "rouge_l"]
	variants = list(results["noise_levels"][noise_names[0]].keys())

	for metric in metric_names:
		plt.figure(figsize=(9, 5))
		for variant in variants:
			values = []
			for noise in noise_names:
				values.append(results["noise_levels"][noise][variant].get(metric, float("nan")))
			plt.plot(noise_names, values, marker="o", label=variant)
		plt.xlabel("Noise File")
		plt.ylabel(metric)
		plt.title(f"Task3 {stem} {metric} Across Noise Levels")
		plt.xticks(rotation=25)
		plt.grid(alpha=0.3)
		plt.legend()
		plt.tight_layout()
		plt.savefig(plots_dir / f"{stem}_{metric}.png", dpi=150)
		plt.close()

	ppl_metrics = ["ssm_ppl", "bilstm_pseudo_ppl"]
	for ppl_metric in ppl_metrics:
		present = any(
			ppl_metric in results["noise_levels"][noise][variant]
			for noise in noise_names
			for variant in variants
		)
		if not present:
			continue

		plt.figure(figsize=(9, 5))
		for variant in variants:
			values = []
			for noise in noise_names:
				values.append(results["noise_levels"][noise][variant].get(ppl_metric, float("nan")))
			plt.plot(noise_names, values, marker="o", label=variant)
		plt.xlabel("Noise File")
		plt.ylabel(ppl_metric)
		plt.title(f"Task3 {stem} {ppl_metric} Across Noise Levels")
		plt.xticks(rotation=25)
		plt.grid(alpha=0.3)
		plt.legend()
		plt.tight_layout()
		plt.savefig(plots_dir / f"{stem}_{ppl_metric}.png", dpi=150)
		plt.close()


def _to_words(text: str) -> list[str]:
	return text.lower().split()


def _ngrams(tokens: list[str], n: int) -> Counter:
	if len(tokens) < n:
		return Counter()
	return Counter(tuple(tokens[i : i + n]) for i in range(len(tokens) - n + 1))


def corpus_bleu(preds: list[str], refs: list[str], max_n: int = 4) -> float:
	p_num = [0] * max_n
	p_den = [0] * max_n
	pred_len = 0
	ref_len = 0

	for pred, ref in zip(preds, refs):
		p_tok = _to_words(pred)
		r_tok = _to_words(ref)
		pred_len += len(p_tok)
		ref_len += len(r_tok)
		for n in range(1, max_n + 1):
			p_ngr = _ngrams(p_tok, n)
			r_ngr = _ngrams(r_tok, n)
			p_num[n - 1] += sum((p_ngr & r_ngr).values())
			p_den[n - 1] += max(sum(p_ngr.values()), 0)

	if pred_len == 0:
		return 0.0

	precisions = []
	for num, den in zip(p_num, p_den):
		precisions.append((num + 1.0) / (den + 1.0))

	bp = 1.0 if pred_len > ref_len else math.exp(1.0 - (ref_len / max(pred_len, 1)))
	return float(bp * math.exp(sum(math.log(p) for p in precisions) / max_n))


def _lcs_len(a: list[str], b: list[str]) -> int:
	if not a or not b:
		return 0
	prev = [0] * (len(b) + 1)
	for i in range(1, len(a) + 1):
		cur = [0]
		for j in range(1, len(b) + 1):
			if a[i - 1] == b[j - 1]:
				cur.append(prev[j - 1] + 1)
			else:
				cur.append(max(cur[-1], prev[j]))
		prev = cur
	return prev[-1]


def corpus_rouge_l(preds: list[str], refs: list[str]) -> float:
	scores = []
	for pred, ref in zip(preds, refs):
		p_tok = _to_words(pred)
		r_tok = _to_words(ref)
		if not p_tok or not r_tok:
			scores.append(0.0)
			continue
		lcs = _lcs_len(p_tok, r_tok)
		prec = lcs / len(p_tok)
		rec = lcs / len(r_tok)
		if prec + rec == 0:
			scores.append(0.0)
		else:
			scores.append(2 * prec * rec / (prec + rec))
	return float(sum(scores) / max(len(scores), 1))


def _load_checkpoint_file(outputs: dict[str, Path], local_path: str, hf_repo_id: str, hf_filename: str) -> Path:
	path = Path(local_path)
	if path.exists():
		return path
	if hf_repo_id and hf_filename:
		downloaded = pull_from_hub(
			repo_id=hf_repo_id,
			filename=hf_filename,
			local_dir=str(outputs["checkpoints_dir"]),
		)
		return Path(downloaded)
	raise FileNotFoundError(f"Checkpoint not found locally ({local_path}) and no HuggingFace fallback configured")


def _load_decryptor(cfg: dict, outputs: dict[str, Path], device: torch.device) -> tuple[torch.nn.Module, TokenVocab, CharVocab, dict]:
	dec_cfg = cfg["decryption"]
	ckpt_path = _load_checkpoint_file(
		outputs,
		local_path=dec_cfg["checkpoint_path"],
		hf_repo_id=dec_cfg.get("hf_repo_id", ""),
		hf_filename=dec_cfg.get("hf_filename", ""),
	)

	ckpt = torch.load(ckpt_path, map_location=device)
	ckpt_cfg = ckpt["config"]

	model_type = dec_cfg.get("model_type", "lstm").lower()
	in_vocab = len(ckpt["pair_vocab_itos"])
	out_vocab = len(ckpt["out_vocab_itos"])
	if model_type == "rnn":
		model = DigitToCharRNN(
			in_vocab,
			out_vocab,
			ckpt_cfg["model"]["embed_dim"],
			ckpt_cfg["model"]["hidden_dim"],
			ckpt_cfg["model"]["num_layers"],
			ckpt_cfg["model"]["dropout"],
		).to(device)
	else:
		model = DigitToCharLSTM(
			in_vocab,
			out_vocab,
			ckpt_cfg["model"]["embed_dim"],
			ckpt_cfg["model"]["hidden_dim"],
			ckpt_cfg["model"]["num_layers"],
			ckpt_cfg["model"]["dropout"],
		).to(device)

	model.load_state_dict(ckpt["model_state_dict"])
	model.eval()

	pair_vocab = TokenVocab.from_itos(ckpt["pair_vocab_itos"])
	out_vocab_obj = CharVocab.from_itos(ckpt["out_vocab_itos"])
	return model, pair_vocab, out_vocab_obj, ckpt_cfg


def _load_lm_checkpoint(lm_cfg: dict, outputs: dict[str, Path], device: torch.device) -> dict:
	ckpt_path = _load_checkpoint_file(
		outputs,
		local_path=lm_cfg["checkpoint_path"],
		hf_repo_id=lm_cfg.get("hf_repo_id", ""),
		hf_filename=lm_cfg.get("hf_filename", ""),
	)
	ckpt = torch.load(ckpt_path, map_location=device)
	vocab_itos = ckpt["vocab_itos"]
	stoi = {w: i for i, w in enumerate(vocab_itos)}

	lm_type = lm_cfg["type"].lower()
	if lm_type == "ssm":
		model = SSMLanguageModel(
			vocab_size=len(vocab_itos),
			embed_dim=ckpt["config"]["model"]["embed_dim"],
			d_state=ckpt["config"]["model"]["d_state"],
			num_layers=ckpt["config"]["model"]["num_layers"],
			dropout=ckpt["config"]["model"]["dropout"],
			pad_id=stoi["<PAD>"],
		).to(device)
	else:
		model = BiLSTMMLM(
			vocab_size=len(vocab_itos),
			embed_dim=ckpt["config"]["model"]["embed_dim"],
			hidden_dim=ckpt["config"]["model"]["hidden_dim"],
			num_layers=ckpt["config"]["model"]["num_layers"],
			dropout=ckpt["config"]["model"]["dropout"],
			pad_id=stoi["<PAD>"],
		).to(device)

	model.load_state_dict(ckpt["model_state_dict"])
	model.eval()

	return {
		"type": lm_type,
		"model": model,
		"stoi": stoi,
		"itos": vocab_itos,
		"pad_id": stoi["<PAD>"],
		"unk_id": stoi["<UNK>"],
		"mask_id": stoi["<MASK>"],
	}


def _encode_words(words: list[str], lm: dict) -> list[int]:
	unk = lm["unk_id"]
	return [lm["stoi"].get(w, unk) for w in words]


def _safe_candidate_ids(ids: list[int], lm: dict, topk_ids: list[int]) -> list[int]:
	blocked = {lm["pad_id"], lm["mask_id"]}
	uniq = []
	seen = set()
	for idx in ids + topk_ids:
		if idx in blocked:
			continue
		if idx not in seen:
			seen.add(idx)
			uniq.append(idx)
	return uniq


def _score_with_edit_penalty(orig_word: str, cand_word: str, logprob: float, edit_penalty: float) -> float:
	if not orig_word:
		return logprob
	lev = levenshtein(orig_word, cand_word) / max(len(orig_word), len(cand_word), 1)
	return logprob - edit_penalty * lev


def _can_replace_token(
	orig_word: str,
	cand_word: str,
	orig_score: float,
	cand_score: float,
	corr_cfg: dict,
) -> bool:
	min_gain = float(corr_cfg.get("min_gain", 0.0))
	if cand_score - orig_score < min_gain:
		return False
	max_edit_ratio = float(corr_cfg.get("max_edit_ratio", 1.0))
	edit_ratio = levenshtein(orig_word, cand_word) / max(len(orig_word), len(cand_word), 1)
	if edit_ratio > max_edit_ratio:
		return False
	return True


def _correct_line_with_ssm(text: str, lm: dict, corr_cfg: dict, device: torch.device) -> str:
	words = _to_words(text)
	if len(words) < 2:
		return text

	ids = _encode_words(words, lm)
	model = lm["model"]

	for i in range(1, len(ids)):
		orig_id = ids[i]
		if corr_cfg.get("only_correct_unk", False) and orig_id != lm["unk_id"]:
			continue

		prefix = torch.tensor([ids[:i]], dtype=torch.long, device=device)
		with torch.no_grad():
			logits = model(prefix)[0, -1]
			probs = torch.softmax(logits, dim=-1)
			conf, _ = torch.max(probs, dim=-1)

		if conf.item() >= corr_cfg["low_conf_threshold"] and orig_id != lm["unk_id"]:
			continue

		topk_ids = torch.topk(logits, k=corr_cfg["top_k"]).indices.detach().cpu().tolist()
		cand_ids = _safe_candidate_ids([orig_id], lm, topk_ids)

		orig_logprob = float(torch.log_softmax(logits, dim=-1)[orig_id].item())
		orig_word_vocab = lm["itos"][orig_id]
		orig_score = _score_with_edit_penalty(
			orig_word=words[i],
			cand_word=orig_word_vocab,
			logprob=orig_logprob,
			edit_penalty=corr_cfg["edit_penalty"],
		)

		best_id = orig_id
		best_score = -1e18
		for cand in cand_ids:
			score = _score_with_edit_penalty(
				orig_word=words[i],
				cand_word=lm["itos"][cand],
				logprob=float(torch.log_softmax(logits, dim=-1)[cand].item()),
				edit_penalty=corr_cfg["edit_penalty"],
			)
			if score > best_score:
				best_score = score
				best_id = cand

		if best_id != orig_id and _can_replace_token(
			orig_word=words[i],
			cand_word=lm["itos"][best_id],
			orig_score=orig_score,
			cand_score=best_score,
			corr_cfg=corr_cfg,
		):
			ids[i] = best_id

	return " ".join(lm["itos"][idx] for idx in ids)


def _correct_line_with_bilstm(text: str, lm: dict, corr_cfg: dict, device: torch.device) -> str:
	words = _to_words(text)
	if not words:
		return text

	ids = _encode_words(words, lm)
	model = lm["model"]

	for i in range(len(ids)):
		orig_id = ids[i]
		if corr_cfg.get("only_correct_unk", False) and orig_id != lm["unk_id"]:
			continue

		masked = ids[:]
		masked[i] = lm["mask_id"]
		x = torch.tensor([masked], dtype=torch.long, device=device)
		with torch.no_grad():
			logits = model(x)[0, i]
			probs = torch.softmax(logits, dim=-1)
			conf, _ = torch.max(probs, dim=-1)

		if conf.item() >= corr_cfg["low_conf_threshold"] and orig_id != lm["unk_id"]:
			continue

		topk_ids = torch.topk(logits, k=corr_cfg["top_k"]).indices.detach().cpu().tolist()
		cand_ids = _safe_candidate_ids([orig_id], lm, topk_ids)
		log_probs = torch.log_softmax(logits, dim=-1)

		orig_logprob = float(log_probs[orig_id].item())
		orig_word_vocab = lm["itos"][orig_id]
		orig_score = _score_with_edit_penalty(
			orig_word=words[i],
			cand_word=orig_word_vocab,
			logprob=orig_logprob,
			edit_penalty=corr_cfg["edit_penalty"],
		)

		best_id = orig_id
		best_score = -1e18
		for cand in cand_ids:
			score = _score_with_edit_penalty(
				orig_word=words[i],
				cand_word=lm["itos"][cand],
				logprob=float(log_probs[cand].item()),
				edit_penalty=corr_cfg["edit_penalty"],
			)
			if score > best_score:
				best_score = score
				best_id = cand

		if best_id != orig_id and _can_replace_token(
			orig_word=words[i],
			cand_word=lm["itos"][best_id],
			orig_score=orig_score,
			cand_score=best_score,
			corr_cfg=corr_cfg,
		):
			ids[i] = best_id

	return " ".join(lm["itos"][idx] for idx in ids)


def _ssm_perplexity_on_texts(texts: list[str], lm: dict, device: torch.device) -> float:
	model = lm["model"]
	total_nll = 0.0
	total_tokens = 0
	with torch.no_grad():
		for text in texts:
			words = _to_words(text)
			ids = _encode_words(words, lm)
			if len(ids) < 2:
				continue
			x = torch.tensor([ids[:-1]], dtype=torch.long, device=device)
			y = torch.tensor(ids[1:], dtype=torch.long, device=device)
			logits = model(x)[0]
			log_probs = torch.log_softmax(logits, dim=-1)
			total_nll += float((-log_probs[torch.arange(y.numel(), device=device), y]).sum().item())
			total_tokens += y.numel()
	if total_tokens == 0:
		return float("inf")
	return float(math.exp(total_nll / total_tokens))


def _bilstm_pseudo_perplexity_on_texts(texts: list[str], lm: dict, device: torch.device) -> float:
	model = lm["model"]
	total_nll = 0.0
	total_tokens = 0
	with torch.no_grad():
		for text in texts:
			ids = _encode_words(_to_words(text), lm)
			for i in range(len(ids)):
				masked = ids[:]
				masked[i] = lm["mask_id"]
				x = torch.tensor([masked], dtype=torch.long, device=device)
				logits = model(x)[0, i]
				log_probs = torch.log_softmax(logits, dim=-1)
				total_nll += float(-log_probs[ids[i]].item())
				total_tokens += 1
	if total_tokens == 0:
		return float("inf")
	return float(math.exp(total_nll / total_tokens))


def _evaluate_texts(preds: list[str], refs: list[str]) -> dict:
	out = corpus_decrypt_metrics(preds, refs)
	out["bleu"] = corpus_bleu(preds, refs)
	out["rouge_l"] = corpus_rouge_l(preds, refs)
	return out


def _predict_lines_robust(
	model: torch.nn.Module,
	lines: list[str],
	pair_vocab: TokenVocab,
	out_vocab: CharVocab,
	seq_len: int,
	stride: int,
	device: torch.device,
) -> list[str]:
	model.eval()
	preds: list[str] = []
	unk_fallback = pair_vocab.pad_id

	with torch.no_grad():
		for line in lines:
			c_tokens = cipher_to_pair_tokens(line)
			x_full = [pair_vocab.stoi.get(tok, unk_fallback) for tok in c_tokens]
			length = len(x_full)
			if length == 0:
				preds.append("")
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
			pred_ids = torch.argmax(avg_logits, dim=-1).detach().cpu().tolist()
			preds.append(out_vocab.decode(pred_ids))

	return preds


def _correct_lines(
	lines: list[str],
	lm_bundle: dict,
	corr_cfg: dict,
	device: torch.device,
	noise_name: str,
	logger: logging.Logger | None = None,
) -> list[str]:
	corrected = []
	progress_every = max(int(corr_cfg.get("progress_every", 200)), 1)
	total = len(lines)
	for idx, line in enumerate(lines, 1):
		if lm_bundle["type"] == "ssm":
			corrected.append(_correct_line_with_ssm(line, lm_bundle, corr_cfg, device))
		else:
			corrected.append(_correct_line_with_bilstm(line, lm_bundle, corr_cfg, device))
		if idx % progress_every == 0 or idx == total:
			msg = f"[{noise_name}] {lm_bundle['type']} correction {idx}/{total}"
			print(msg)
			if logger:
				logger.info(msg)
	return corrected


def run_task3(config_path: str, mode: str) -> None:
	cfg = load_config(config_path)
	set_seed(cfg["data"]["seed"])
	device = select_device()

	outputs = _resolve_outputs(cfg)
	logger = _setup_logger(outputs["logs_dir"], cfg["runtime"]["metrics_name"])
	logger.info("starting task3 run mode=%s config=%s", mode, config_path)

	wandb_run = None
	if cfg["runtime"].get("use_wandb", False):
		wandb_run = init_wandb(
			project=cfg["runtime"]["wandb_project"],
			config=cfg,
			name=cfg["runtime"].get("wandb_name"),
		)

	decrypt_model, pair_vocab, out_vocab, decrypt_ckpt_cfg = _load_decryptor(cfg, outputs, device)
	seq_len = cfg["decryption"].get("seq_len", decrypt_ckpt_cfg["train"]["seq_len"])
	infer_stride = cfg["decryption"].get("infer_stride", decrypt_ckpt_cfg["train"]["infer_stride"])

	lm_bundles = {}
	for lm_name in ["ssm", "bilstm"]:
		lm_cfg = cfg["language_models"].get(lm_name)
		if lm_cfg and lm_cfg.get("enabled", False):
			lm_bundles[lm_name] = _load_lm_checkpoint(lm_cfg, outputs, device)

	plain_lines = read_lines(cfg["data"]["plain_path"], cfg["data"].get("max_lines"))

	results = {
		"setup": {
			"decryption_model": cfg["decryption"].get("model_type", "lstm"),
			"noise_files": cfg["data"]["noise_files"],
			"mode": mode,
		},
		"noise_levels": {},
	}

	for noise_path in cfg["data"]["noise_files"]:
		noise_name = Path(noise_path).name
		cipher_lines = read_lines(noise_path, cfg["data"].get("max_lines"))
		n = min(len(cipher_lines), len(plain_lines))
		refs = plain_lines[:n]
		ciphers = cipher_lines[:n]

		preds_dec = _predict_lines_robust(
			decrypt_model,
			ciphers,
			pair_vocab,
			out_vocab,
			seq_len,
			infer_stride,
			device,
		)
		preds_dec = preds_dec[:n]

		level_result = {
			"decryption_only": _evaluate_texts(preds_dec, refs),
		}

		if "ssm" in lm_bundles:
			preds_ssm = _correct_lines(
				preds_dec,
				lm_bundles["ssm"],
				cfg["correction"],
				device,
				noise_name,
				logger,
			)
			level_result["decryption_plus_ssm"] = _evaluate_texts(preds_ssm, refs)
			level_result["decryption_only"]["ssm_ppl"] = _ssm_perplexity_on_texts(preds_dec, lm_bundles["ssm"], device)
			level_result["decryption_plus_ssm"]["ssm_ppl"] = _ssm_perplexity_on_texts(preds_ssm, lm_bundles["ssm"], device)

		if "bilstm" in lm_bundles:
			preds_bilstm = _correct_lines(
				preds_dec,
				lm_bundles["bilstm"],
				cfg["correction"],
				device,
				noise_name,
				logger,
			)
			level_result["decryption_plus_bilstm"] = _evaluate_texts(preds_bilstm, refs)
			level_result["decryption_only"]["bilstm_pseudo_ppl"] = _bilstm_pseudo_perplexity_on_texts(preds_dec, lm_bundles["bilstm"], device)
			level_result["decryption_plus_bilstm"]["bilstm_pseudo_ppl"] = _bilstm_pseudo_perplexity_on_texts(preds_bilstm, lm_bundles["bilstm"], device)

		results["noise_levels"][noise_name] = level_result
		print(f"[{noise_name}] done")
		logger.info("[%s] done", noise_name)
		if wandb_run:
			flat_metrics = {
				f"{noise_name}/decryption_only_char_acc": level_result["decryption_only"]["char_accuracy"],
				f"{noise_name}/decryption_only_bleu": level_result["decryption_only"]["bleu"],
				f"{noise_name}/decryption_only_rouge_l": level_result["decryption_only"]["rouge_l"],
			}
			if "decryption_plus_ssm" in level_result:
				flat_metrics[f"{noise_name}/decryption_plus_ssm_char_acc"] = level_result["decryption_plus_ssm"]["char_accuracy"]
			if "decryption_plus_bilstm" in level_result:
				flat_metrics[f"{noise_name}/decryption_plus_bilstm_char_acc"] = level_result["decryption_plus_bilstm"]["char_accuracy"]
			log_wandb(flat_metrics)

	out_path = outputs["results_dir"] / cfg["runtime"]["metrics_name"]
	out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
	_write_result_text(outputs["results_dir"], _result_txt_name(cfg), results)
	stem = Path(cfg["runtime"]["metrics_name"]).stem.replace("_metrics", "")
	_plot_task3_metrics(outputs["plots_dir"], stem, results)
	print(f"task3 metrics saved: {out_path}")
	logger.info("task3 metrics saved: %s", out_path)

	if wandb_run:
		finish_wandb()
	logger.info("finished task3 run")


def main(config_path: str, mode: str = "evaluate") -> None:
	run_task3(config_path=config_path, mode=mode)
