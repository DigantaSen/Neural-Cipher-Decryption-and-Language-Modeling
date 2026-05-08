[![Review Assignment Due Date](https://classroom.github.com/assets/deadline-readme-button-22041afd0340ce965d47ae6ef1cefeee28c7c493a6346c4f15d667ab976d596c.svg)](https://classroom.github.com/a/tTL6Bg44)
# INLP Assignment 3

This repository contains implementations for all three tasks in Assignment 3.

## Environment Setup

From the project root:

```powershell
uv sync
```

Then run any task command with:

```powershell
uv run main.py <task> [--config CONFIG_PATH] [--mode {train,evaluate,both}]
```

## Supported Commands

- `task1_rnn` (default config: `config/task1/rnn.yaml`)
- `task1_lstm` (default config: `config/task1/lstm.yaml`)
- `task2_ssm` (default config: `config/task2/ssm.yaml`)
- `task2_bilstm` (default config: `config/task2/bilstm.yaml`)
- `task3_ssm` (default config: `config/task3/ssm.yaml`)
- `task3_bilstm` (default config: `config/task3/bilstm.yaml`)

Modes:

- `train`: train only
- `evaluate`: evaluate from checkpoint only
- `both`: train then evaluate

Examples:

```powershell
uv run main.py task1_rnn --mode both
uv run main.py task1_lstm --mode evaluate
uv run main.py task2_ssm --mode evaluate
uv run main.py task2_bilstm --mode evaluate
uv run main.py task3_ssm --mode evaluate
uv run main.py task3_bilstm --mode evaluate
```

## Output Structure

- `outputs/logs/`: per-task run logs (training/evaluation progress)
- `outputs/plots/`: generated plots for comparison and report
- `outputs/results/`: text and JSON outputs for metrics

Result text naming convention:

- `{task_name}_{model_name}.txt`

Current result files:

- `outputs/results/task1_rnn.txt`
- `outputs/results/task1_lstm.txt`
- `outputs/results/task2_ssm.txt`
- `outputs/results/task2_bilstm.txt`
- `outputs/results/task3_ssm.txt`
- `outputs/results/task3_bilstm.txt`

## Deliverables Coverage

1. Task 1 (RNN vs LSTM decryption)
- Metrics available: character accuracy, word accuracy, Levenshtein distance
- Files: `outputs/results/task1_*.txt`, `outputs/results/task1_*_metrics.json`

2. Task 2 (SSM NWP vs BiLSTM MLM)
- Metric available: perplexity
- Files: `outputs/results/task2_*.txt`, `outputs/results/task2_*_metrics.json`

3. Task 3 (decryption-only vs +LM correction under noise)
- Metrics available: Task1 metrics, LM perplexity/pseudo-perplexity, BLEU, ROUGE-L
- Files: `outputs/results/task3_*.txt`, `outputs/results/task3_*_metrics.json`

## Logging and Plot Generation

Automatic file logging and plot generation are integrated in:

- `src/task1/pipeline.py`
- `src/task2/pipeline.py`
- `src/task2/train_utils.py`
- `src/task3/pipeline.py`

Representative plots are stored in `outputs/plots/`.

## Checkpoints

Model checkpoints are saved in:

- `outputs/checkpoints/`

**Running without local models:** If the `outputs/checkpoints/` folder is empty, the pipeline will automatically and dynamically download the trained weights directly from Hugging Face (`digantasen/inlp-assignment3-models`). All configuration files (`config/*/*.yaml`) have their `hf_repo_id` natively configured to support this fallback functionality!

## Required Links for Final Report

Add your actual links in the report before submission:

- WandB project/runs:
  - [Task 1](https://wandb.ai/digantasen2002-iiit-hyderabad/inlp-assignment3-task1)
  - [Task 2](https://wandb.ai/digantasen2002-iiit-hyderabad/inlp-assignment3-task2)
  - [Task 3](https://wandb.ai/digantasen2002-iiit-hyderabad/inlp-assignment3-task3)
- HuggingFace model repos/checkpoints: [HF/inlp-assignment3-models](https://huggingface.co/digantasen/inlp-assignment3-models)