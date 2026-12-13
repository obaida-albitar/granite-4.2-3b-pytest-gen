# Granite 4.2 3B — Automated Python `pytest` Generator

[![CI](https://github.com/obaida-albitar/granite-4.2-3b-pytest-gen/actions/workflows/ci.yml/badge.svg)](https://github.com/obaida-albitar/granite-4.2-3b-pytest-gen/actions/workflows/ci.yml)
[![Hugging Face Model](https://img.shields.io/badge/Hugging%20Face-granite--4.2--3b--pytest--gen-yellow)](https://huggingface.co/obaida-albitar/granite-4.2-3b-pytest-gen)
[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)

Fine-tuning **IBM Granite 4.2 3B** (`ibm-granite/granite-4.2-3b`, Apache 2.0) with 4-bit NF4 QLoRA on Google Colab to specialize a compact, locally deployable model in generating runnable, high-coverage Python `pytest` test suites.

- **Published LoRA Adapter & Model Card:** [obaida-albitar/granite-4.2-3b-pytest-gen](https://huggingface.co/obaida-albitar/granite-4.2-3b-pytest-gen)

## Why This Project?
General small models often generate unit tests that look plausible on screen but fail to run, miss imports, skip boundary cases, or contain hallucinated assertions. This repository tackles that end-to-end as a measurable ML + Software Engineering workflow:

1. **Execution-Verified Data Curation (`scripts/prepare_dataset.py`):** Streams Python `(solution, test)` pairs from `KodCode/KodCode-V1`, filters out unsafe/third-party imports, executes every candidate in a sandboxed `pytest` + `coverage.py` runner, keeps only **100% passing suites with ≥ 85% line coverage**, deduplicates by normalized AST hash, and builds stratified `train / val / test` splits with zero leakage.
2. **Low-Latency Completion-Only QLoRA (`scripts/train_colab.py`):** Trains Granite 4.2 3B in non-thinking mode (`enable_thinking=False`) with `completion_only_loss=True` so gradients focus strictly on the generated `pytest` suite and inference stays fast for CI/IDE workflows.
3. **Real Execution + Mutation Benchmarking (`scripts/evaluate.py`):** Evaluates base vs. fine-tuned models by actually running the generated tests and measuring:
   - **Syntax Validity (%)**
   - **Pytest Pass Rate (%)**
   - **Line Coverage & Branch Coverage (%)**
   - **AST Mutation Kill Rate (%)** — mutates the target code (flipping comparisons, booleans, returns, and arithmetic operators) to verify tests actually catch real bugs rather than writing trivial assertions.
   - **Mean Generation Latency (s) & Avg Generated Tokens**

---

## Project Structure

```text
fine-tune/
├── .github/workflows/ci.yml             # GitHub Actions CI (syntax, shell, & pytest checks)
├── LICENSE                              # Apache 2.0 license
├── config.yaml                          # Central config (model, dataset gates, LoRA, training, eval)
├── .env.example                         # Template for optional local/Colab tokens (HF_TOKEN, WANDB_API_KEY)
├── pyproject.toml                       # Package & pytest/ruff/mypy configuration
├── requirements.txt                     # Local environment (google-colab-cli, datasets, pytest-cov)
├── requirements-colab.txt               # Colab GPU training stack (transformers>=4.57.1, peft, trl, bnb)
├── scripts/
│   ├── prompts.py                       # Shared Granite 4.2 chat template & Python code extractor
│   ├── sandbox_runner.py                # Sandboxed pytest + coverage.py + AST mutation engine
│   ├── prepare_dataset.py               # Execution-verified dataset builder (train/val/test JSONL)
│   ├── generate_predictions.py          # Batched GPU inference (zero-shot, few-shot, thinking, LoRA)
│   ├── train_colab.py                   # 4-bit NF4 QLoRA trainer for Colab L4 / T4
│   ├── evaluate.py                      # End-to-end execution, coverage & mutation benchmark reporter
│   ├── export_model.py                  # HF Hub uploader, Model Card generator, & 16-bit merger
│   ├── validate_smoke.py                # Post-smoke artifact validator (metrics, predictions, test IDs)
│   └── run_on_colab.sh                  # google-colab-cli automation (always auto-stops VM on exit)
├── notebooks/
│   └── granite_pytest_finetune.ipynb    # Self-contained Google Colab notebook for browser / GitHub
└── tests/
    ├── test_evaluator_smoke.py          # Local unit tests for prompt extraction, filters, & mutator
    ├── test_validate_smoke.py           # CLI & artifact tests for smoke validation
    └── test_pipeline_comprehensive.py   # End-to-end unmocked tests for sandbox, eval, prep, & export
```

---

## One-Time Setup (When You're Ready to Start)

### 1. Install Local Dependencies
A Python 3.13 virtual environment (`.venv`) is already initialized in this folder:

```bash
.venv/bin/pip install -r requirements.txt
```

### 2. Authenticate with Hugging Face
```bash
.venv/bin/hf auth login
# (or export HF_TOKEN="hf_...")
```
`model.hub_model_id` in `config.yaml` is pre-configured as `obaida-albitar/granite-4.2-3b-pytest-gen` (update it if pushing to a different Hugging Face namespace).

### 3. Authenticate `google-colab-cli` (Optional — for Terminal GPU Runs)
Verify your Google AI Pro Colab compute unit balance at [colab.research.google.com](https://colab.research.google.com) (**Resource monitor → View resources**). Then trigger the one-time OAuth flow in `google-colab-cli`:

```bash
.venv/bin/colab new -s auth-check
# Follow the printed OAuth URL in your browser and paste the authorization code.
# Immediately shut down the CPU test session afterward:
.venv/bin/colab stop -s auth-check
```

---

## Step-by-Step Workflow

### Step 1 — Build the Execution-Verified Dataset (Runs Locally, 0 Colab Units)
```bash
# Quick test with smaller counts first (optional):
# .venv/bin/python -m scripts.prepare_dataset --train-size 200 --val-size 30 --test-size 30

# Full curated dataset (2,000 train / 150 val / 150 test):
.venv/bin/python -m scripts.prepare_dataset
```
*(Optional: check the gold ceiling on `test.jsonl`)*
```bash
.venv/bin/python -m scripts.evaluate --predictions data/processed/test.jsonl --reference
```

### Step 2 — Run on Google Colab GPU

#### Option A: Via `google-colab-cli` (Recommended — Auto-Stops VM on Exit)
```bash
# 1) Fast 10-step smoke test to verify GPU, VRAM, and pipeline (~2-3 mins on L4)
./scripts/run_on_colab.sh smoke

# 2) Generate baseline predictions (base zero-shot + base 1-shot)
./scripts/run_on_colab.sh baseline

# 3) Generate base predictions with Granite 4.2 native <think> mode
./scripts/run_on_colab.sh baseline-thinking

# 4) Run full 2-epoch QLoRA fine-tuning + generate fine-tuned test predictions
./scripts/run_on_colab.sh train

# 5) Or re-run zero-shot inference only (using an existing final_adapter, no re-training)
./scripts/run_on_colab.sh infer-zeroshot
```
*(Default GPU is `L4`. To use a `T4` instead, prefix any command with `GPU=T4`.)*

#### Option B: Via Browser Google Colab
Upload this project folder to Google Drive (or push to GitHub) and open `notebooks/granite_pytest_finetune.ipynb` in Google Colab with an **L4** (or **T4**) GPU runtime.

### Step 3 — Run the Execution & Mutation Benchmark Locally (0 Colab Units)
```bash
.venv/bin/python -m scripts.evaluate \
  --predictions results/base_zeroshot.jsonl results/base_fewshot.jsonl results/base_thinking.jsonl results/finetuned_lora.jsonl
```
This writes per-example metrics to `results/*_metrics.json` and generates a clean comparison table in `results/benchmark_summary.md`.

### Step 4 — Publish to Hugging Face Hub & Export Locally
```bash
# Push LoRA adapter + auto-generated Model Card with your benchmark table
.venv/bin/python -m scripts.export_model \
  --hub-repo obaida-albitar/granite-4.2-3b-pytest-gen \
  --push

# Optional: merge LoRA into 16-bit weights for GGUF conversion (LM Studio / Ollama)
.venv/bin/python -m scripts.export_model \
  --merge-local-dir outputs/granite-4.2-3b-pytest-merged
```

---

## Compute Unit Budget Tips (Google AI Pro — 200 Units/Month)
- **Run data prep & evaluation locally** (`prepare_dataset.py` and `evaluate.py` only need CPU) so Colab units go purely toward GPU training and batch inference.
- **Always run `./scripts/run_on_colab.sh smoke` first** (10 steps) before launching a full training run.
- **`run_on_colab.sh` uses a `trap` to stop the Colab VM automatically**, even if a script fails—preventing accidental idle burn.

---

## Benchmark Results

| Model / Run | Syntax Valid | Pass Rate | Line Cov (All) | Branch Cov (All) | Mutation Kill (All) | Avg Latency | Avg Tokens |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `reference_gold` | 100.0% | 99.3% | 99.0% | 97.7% | 87.8% | — | — |
| `base_zeroshot` | 76.7% | 16.0% | 16.0% | 15.9% | 14.7% | 17.68s | 794.7 |
| `base_fewshot` | 94.7% | 27.3% | 27.2% | 27.1% | 23.5% | 14.87s | 564.0 |
| `base_thinking` | 48.7% | 17.3% | 17.0% | 17.0% | 11.9% | 36.56s | 1756.7 |
| `finetuned_lora` | 94.7% | 32.7% | 32.4% | 31.9% | 25.6% | 22.21s | 395.8 |

### Training & Validation Loss Curve
![Granite 4.2 3B QLoRA Training Loss Curve](results/training_loss_curve.png)

## License
- **Code & Fine-Tuned Adapter:** Apache 2.0 (matching `ibm-granite/granite-4.2-3b`).
- **Source Dataset Attribution:** Curated from `KodCode/KodCode-V1` (CC BY-NC 4.0 — intended for research, learning, and non-commercial portfolio projects).
