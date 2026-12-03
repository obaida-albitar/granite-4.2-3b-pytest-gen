# Progress & Execution State — Granite 4.2 3B `pytest` Generator

- **Base Model:** `ibm-granite/granite-4.2-3b`
- **Target Hub Repo:** `obaida-albitar/granite-4.2-3b-pytest-gen`
- **Dataset Target:** `KodCode/KodCode-V1` (`2,000` train / `150` val / `150` test, `>= 85.0%` line coverage, `0` duplicates)
- **Colab Quota Starting Balance:** `200.00` compute units (Google AI Pro)

---

## Phase Checklist (Phases 0–5)

### Phase 0: Resumability Setup, Verification & Initial Git Commit
- **Status:** `[x]`
- **Where / Time / Cost:** Local CPU | ~5 min | `0.00` Colab units
- **Commands:**
  ```bash
  .venv/bin/python -m py_compile scripts/*.py tests/*.py
  bash -n scripts/run_on_colab.sh
  .venv/bin/python -m unittest discover -s tests -v
  git status
  ```
- **Required Output Artifacts:**
  - `PROGRESS.md`
  - Upgraded resumable scripts (`scripts/prepare_dataset.py`, `scripts/generate_predictions.py`, `scripts/train_colab.py`, `scripts/run_on_colab.sh`)
  - Expanded `tests/test_evaluator_smoke.py`
  - Clean initial Git commit on `main`

### Phase 1: Curate & Verify Dataset + Measure Gold Ceiling
- **Status:** `[x]`
- **Where / Time / Cost:** Local 8-core CPU | ~3–5 min | `0.00` Colab units
- **Commands:**
  ```bash
  .venv/bin/python -m scripts.prepare_dataset
  .venv/bin/python -m scripts.evaluate --predictions data/processed/test.jsonl --reference
  ```
- **Required Output Artifacts:**
  - `data/processed/train.jsonl` (`2,000`), `data/processed/val.jsonl` (`150`), `data/processed/test.jsonl` (`150`)
  - `data/processed/dataset_summary.json` (git-tracked)
  - `results/reference_gold_metrics.json` (git-tracked)
  - Updated `PROGRESS.md` + Git commit

### Phase 2: 10-Step GPU Smoke Test
- **Status:** `[ ]`
- **Where / Time / Cost:** Colab `L4` | ~5 min | `~1–2` Colab units
- **Commands:**
  ```bash
  ./scripts/run_on_colab.sh smoke
  .venv/bin/colab sessions
  .venv/bin/colab usage
  ```
- **Required Output Artifacts:**
  - `results/smoke_preds.jsonl` (5 test predictions generated & parsed cleanly)
  - `0` active Colab sessions confirmed

### Phase 3: Base Model Baselines (3 Baselines) + Local Evaluation
- **Status:** `[ ]`
- **Where / Time / Cost:** Colab `L4` + Local CPU | ~10–20 min | `~2–6` Colab units
- **Commands:**
  ```bash
  ./scripts/run_on_colab.sh baseline
  ./scripts/run_on_colab.sh baseline-thinking
  .venv/bin/python -m scripts.evaluate --predictions results/base_zeroshot.jsonl results/base_fewshot.jsonl results/base_thinking.jsonl
  ```
- **Required Output Artifacts:**
  - `results/base_zeroshot.jsonl` & `results/base_zeroshot_metrics.json`
  - `results/base_fewshot.jsonl` & `results/base_fewshot_metrics.json`
  - `results/base_thinking.jsonl` & `results/base_thinking_metrics.json`
  - `results/benchmark_summary.md`
  - Updated `PROGRESS.md` + Git commit

### Phase 4: Full QLoRA Fine-Tune + Local Evaluation
- **Status:** `[ ]`
- **Where / Time / Cost:** Colab `L4` + Local CPU | ~35–50 min | `~6–10` Colab units
- **Commands:**
  ```bash
  ./scripts/run_on_colab.sh train
  # If interrupted and resuming from Drive checkpoint:
  # ./scripts/run_on_colab.sh resume-train
  .venv/bin/python -m scripts.evaluate --predictions results/base_zeroshot.jsonl results/base_fewshot.jsonl results/base_thinking.jsonl results/finetuned_lora.jsonl
  ```
- **Required Output Artifacts:**
  - `outputs/granite-4.2-3b-pytest-lora/final_adapter/`
  - `outputs/granite-4.2-3b-pytest-lora/training_metrics.json`
  - `outputs/granite-4.2-3b-pytest-lora/training_loss_curve.png`
  - `results/finetuned_lora.jsonl` & `results/finetuned_lora_metrics.json`
  - Updated `results/benchmark_summary.md`, `PROGRESS.md` + Git commit

### Phase 5: Hugging Face Hub Publish, Optional GGUF (`Q4_K_M`), & Portfolio Polish
- **Status:** `[ ]`
- **Where / Time / Cost:** Local CPU (+ optional Colab/local GGUF merge) | ~10–15 min | `~0–2` Colab units
- **Commands:**
  1. **Primary (Publish LoRA adapter + Model Card first):**
     ```bash
     .venv/bin/python -m scripts.export_model --push
     ```
  2. **Optional Follow-Up Sub-Step (Merge 16-bit & Convert to GGUF `Q4_K_M`):**
     ```bash
     .venv/bin/python -m scripts.export_model --merge-local-dir outputs/granite-4.2-3b-pytest-merged
     # Convert merged safetensors to Q4_K_M GGUF via llama.cpp convert_hf_to_gguf.py + llama-quantize
     ```
  3. **Portfolio Finalization:** Update `README.md` with real benchmark table & loss chart, then commit and tag.
- **Required Output Artifacts:**
  - Live Hugging Face adapter repo: `https://huggingface.co/obaida-albitar/granite-4.2-3b-pytest-gen`
  - Updated `README.md` & final Git commit/tag
  - Optional: local `Q4_K_M` `.gguf` verified in LM Studio / Ollama

---

## Colab Compute Ledger

| Phase / Run | Date (UTC) | Compute Env | Usage Before | Usage After | Units Used | Active Sessions | Notes |
| :--- | :--- | :--- | ---: | ---: | ---: | :---: | :--- |
| Baseline Quota | 2026-12-03 | — | `200.00` | `200.00` | `0.00` | `0` | Initial monthly Google AI Pro balance |
| Phase 0 (Setup & Tests) | 2026-12-03 | Local CPU | `200.00` | `200.00` | `0.00` | `0` | Resumability upgrades, unit/sandbox tests, Git init |
| Phase 1 (Dataset & Gold) | 2026-12-03 | Local 8-core CPU | `200.00` | `200.00` | `0.00` | `0` | Curated 2,000/150/150 splits + `reference_gold` eval |
| Phase 2 (Smoke Test) | — | Colab `L4` | — | — | — | — | Pending |
| Phase 3 (`baseline` + `baseline-thinking`) | — | Colab `L4` | — | — | — | — | Pending |
| Phase 4 (`train` / `resume-train`) | — | Colab `L4` | — | — | — | — | Pending |
| Phase 5 (Publish / Optional GGUF) | — | Local / Optional | — | — | — | — | Pending |

---

## Experiment & Metrics Log

### Dataset Summary (`data/processed/dataset_summary.json`)
- **Train / Val / Test Counts:** `2,000 / 150 / 150`
- **Avg Train / Test Line Coverage:** `99.62% / 99.72%`
- **AST Duplicates:** `0`

### Benchmark Comparison
| Model / Run | Syntax Valid | Pass Rate | Line Cov (All) | Branch Cov (All) | Mutation Kill (All) | Avg Latency | Avg Tokens |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `reference_gold` | 100.0% | 100.0% | 99.7% | 98.4% | 74.6% | — | — |
| `base_zeroshot` | — | — | — | — | — | — | — |
| `base_fewshot` | — | — | — | — | — | — | — |
| `base_thinking` | — | — | — | — | — | — | — |
| `finetuned_lora` | — | — | — | — | — | — | — |

---

## Resume Protocol (Fresh Session Checklist)

Run these checks at the start of any new conversation before continuing:
1. **Verify no stray GPU VMs are billing compute units:**
   ```bash
   .venv/bin/colab sessions
   .venv/bin/colab usage
   ```
2. **Verify local repository and commit state:**
   ```bash
   git status
   git log -n 5 --oneline
   ```
3. **Verify artifacts from the last completed phase on disk:**
   - Phase 1 complete -> `data/processed/{train,val,test}.jsonl`, `data/processed/dataset_summary.json`, `results/reference_gold_metrics.json`
   - Phase 2 complete -> `results/smoke_preds.jsonl`
   - Phase 3 complete -> `results/base_{zeroshot,fewshot,thinking}.jsonl` and `results/base_*_metrics.json`
   - Phase 4 complete -> `outputs/granite-4.2-3b-pytest-lora/final_adapter/`, `training_metrics.json`, `training_loss_curve.png`, `results/finetuned_lora.jsonl`
4. **Execute the next unchecked phase — Phase 2 (`./scripts/run_on_colab.sh smoke`)** (or `./scripts/run_on_colab.sh resume-train` if Phase 4 training was interrupted mid-run; `--resume` flags automatically skip completed IDs).
