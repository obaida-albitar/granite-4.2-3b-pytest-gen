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
- **Status:** `[x]` Completed 2026-12-08.
- **Where / Time / Cost:** Colab `L4` | ~5 min | `~1–2` Colab units
- **Commands:**
  ```bash
  ./scripts/run_on_colab.sh smoke
  .venv/bin/colab sessions
  .venv/bin/colab usage
  ```
- **Required Output Artifacts:**
  - `results/smoke_preds.jsonl` (5 test predictions generated & parsed cleanly)
  - `results/smoke_training_metrics.json` (GPU, trainer history, and loss)
  - `0` active Colab sessions confirmed

On 2026-12-08 the first completed training run reached step 10 on an NVIDIA L4.
With zero-shot prompting, four of five generated suites parsed. The palindrome
suite repeated a test case and reached the 1,024-token limit mid-definition.
The original predictions and metrics are in `outputs/smoke_attempts/zero_shot/`.
The successful run used the existing one-shot example for all five held-out inputs.
All five suites parsed, imported `solution`, and contained 26 test functions in total.
Training took 194.46 seconds including validation, with training loss 0.2809 and
validation loss 0.2366. The smoke check verifies Python syntax and test presence.

- **Phase 2 Execution Metrics (`scripts.evaluate`):**
  - `results/smoke_preds.jsonl` (10-step LoRA + `--few-shot`, 5 examples): `100.0%` syntax valid (`5/5`), `100.0%` `imports_solution`, **`40.0%` pass rate** (`2/5`), **`20.0%` e2e mutation kill** (`100.0%` on passing mutable suite), `362.4` avg generated tokens, `25.41s` avg latency.
  - `outputs/smoke_attempts/zero_shot/predictions.jsonl` (10-step LoRA, zero-shot, 5 examples): **`80.0%` syntax valid** (`4/5`, `kodcode_f517cb5590b4` hit `SyntaxError` at 1,024-token repetition loop), **`20.0%` pass rate** (`1/5`), `495.6` avg generated tokens, `35.49s` avg latency.
- **Prompt & `.gitignore` Notes:**
  - `smoke` mode intentionally uses `--few-shot` in `scripts/run_on_colab.sh` for 10-step formatting stability, whereas full fine-tuning (`train` / `resume-train`) evaluates `final_adapter` zero-shot.
  - `.gitignore` ignores `results/*.jsonl` (and `outputs/`), so `results/smoke_preds.jsonl` and `outputs/smoke_attempts/` remain local/untracked while `results/smoke_training_metrics.json`, `results/*_metrics.json`, and `results/benchmark_summary.md` are git-tracked.
- **Phase 2 Review Findings (F1–F7):**
  - **F1 (Fixed):** Added `generation.repetition_penalty: 1.05` (`config.yaml`) and `--repetition-penalty` + `build_generation_kwargs()` (`scripts/generate_predictions.py`) to prevent greedy repetition loops.
  - **F2 (Fixed):** `build_generation_kwargs()` merges `model.generation_config.eos_token_id` with `tokenizer.eos_token_id` (preserving order and deduplicating) instead of unconditionally overriding multi-EOS stop tokens.
  - **F3 (Fixed):** Added `decode_generated_tokens()` (`scripts/generate_predictions.py`) to preserve `<think>`/`</think>` delimiters while stripping other special tokens, and updated `strip_thinking_blocks()` (`scripts/prompts.py`) to handle prompt-injected `</think>` and case-insensitive unclosed `<think>`.
  - **F4 (Fixed):** Updated `format_markdown_table()` (`scripts/evaluate.py`) to include the 8th `Avg Tokens` column and added `--include-metrics` (defaulting to prepending `results/reference_gold_metrics.json` when present and not `--reference`, deduplicated by `run_name`).
  - **F5 (Fixed + Documented):** Split `baseline` mode in `scripts/run_on_colab.sh` into two `colab exec` + `colab download` steps so `results/base_zeroshot.jsonl` is checkpointed locally before `--few-shot` runs; documented smoke `--few-shot` vs train zero-shot above.
  - **F6 (Fixed):** Aligned `README.md` and `notebooks/granite_pytest_finetune.ipynb` with `baseline-thinking`, `Avg Tokens`, and `outputs/granite-4.2-3b-pytest-lora/training_loss_curve.png`; removed empty leftover `results/smoke_attempts/` directory.
  - **F7 (Known Limitation):** `scripts/validate_smoke.py` intentionally checks only GPU presence, final step 10, 5 IDs, Python syntax, and `num_test_functions > 0` (not `imports_solution` or `pytest` pass rate); full execution pass rate is measured by `scripts/evaluate.py` (`40.0%` on 10-step smoke).

### Phase 3: Base Model Baselines (3 Baselines) + Local Evaluation
- **Status:** `[x]` Completed 2026-12-10.
- **Where / Time / Cost:** Colab `L4` + Local CPU | `7.32` Colab units (`0` active sessions confirmed)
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

On 2026-12-10 all three base `ibm-granite/granite-4.2-3b` baselines (150 test examples each) completed on Colab `L4` and were re-evaluated locally under the strengthened AST safety gate, thinking-mode `<think>` extraction, and corrected mutation scoring (`129` mutable examples):
- `base_zeroshot`: `76.7%` syntax valid (`115/150`), `16.0%` pass rate (`24/150`), `14.4%` e2e mutation kill (`14.42%` macro; `17.59s` latency, `802.1` avg tokens).
- `base_fewshot`: Strongest base configuration with `94.7%` syntax validity (`142/150`), `26.7%` pass rate (`40/150`), and `23.5%` e2e mutation kill (`23.53%` macro; `14.87s` latency, `564.0` avg tokens), as the single in-context example stabilized `pytest` formatting.
- `base_thinking`: Spent an average of `1756.7` tokens (`36.56s` latency) on `<think>` reasoning: `82/150` (`54.7%`) hit the `max_new_tokens=2048` cap (`75` of which failed syntax under thinking-mode stripping), and `77/150` (`51.3%`) were syntax-invalid overall (`48.7%` syntax valid, `73/150`, with `55` empty after stripping unclosed `<think>` traces), yielding `17.3%` pass rate (`26/150`), `17.0%` line/branch cov (`98.26%` line cov on passing suites), and `11.9%` e2e mutation kill (`11.91%` macro; `85.37%` on passing suites). This strongly motivates non-thinking completion-only QLoRA fine-tuning in Phase 4.

### Phase 4: Full QLoRA Fine-Tune + Local Evaluation
- **Status:** `[x]` Completed 2026-12-11.
- **Where / Time / Cost:** Colab `L4` + Local CPU | `8.24` Colab units total (`4.83` completed run + `3.41` earlier OAuth-blocked attempts; `0` active sessions confirmed)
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

On 2026-12-11 full 2-epoch QLoRA fine-tuning and zero-shot test prediction generation completed on Colab `L4` and were evaluated locally across all 150 test examples:
- **Training (`outputs/granite-4.2-3b-pytest-lora/training_metrics.json`):** `NVIDIA L4` (`torch.bfloat16`), `2,000` train / `150` val examples, `2.0` epochs / `250` steps, `elapsed_sec=3998.8s`, `train_loss=0.1840`, best `eval_loss=0.2122` at step 100 (`0.2143` at step 250). Note: `colab drivemount` exited 0 with `ValueError: mount failed`, so training checkpoints, 150 test predictions, adapter weights, and loss curve ran locally on the VM and downloaded cleanly.
- **Local Evaluation (`finetuned_lora` — post-fix zero-shot inference with exact prompt parity):** `94.7%` syntax valid (`142/150`), `94.7%` `imports_solution`, **`32.7%` pass rate** (`49/150`; +5.4 pp over `base_fewshot`, +16.7 pp over `base_zeroshot`), `32.4%` line cov (`32.37%` all; `99.09%` on passing suites), `31.9%` branch cov (`31.93%`), **`25.6%` e2e mutation kill** (`25.59%` macro across `129` mutable problems; `84.66%` on passing suites), `22.21s` avg latency, `395.8` avg generated tokens.
- **Re-evaluation & AST Gate Note (`reference_gold` & `kodcode_f22f746ed098`):** Under the strengthened AST safety gate, fixed thinking-mode `<think>` stripping, and updated mutation scoring (excluding `21` unmutable problems where `solution_mutants == 0`, removing `ast.Mult -> ast.FloorDiv` swaps, and counting mutant timeouts/import errors as kills), `reference_gold` scores `100.0%` syntax valid, **`99.3%` pass rate** (`149/150`), `99.0%` line cov (`99.05%`), `97.7%` branch cov (`97.72%`), and **`87.8%` e2e mutation kill** (`87.78%` macro; `88.46%` on passing suites). Example `kodcode_f22f746ed098` (`dynamic_import`, which uses `importlib` + `write_text` in `reference_test` and `import os` + `open` in `finetuned_lora`, `base_zeroshot`, and `base_fewshot`) is legitimately rejected by the AST safety gate.

### Phase 5: Hugging Face Hub Publish, Optional GGUF (`Q4_K_M`), & Portfolio Polish
- **Status:** `[x]` Completed 2026-12-13 (adapter + Model Card published; GGUF merge remains optional).
- **Where / Time / Cost:** Local CPU | ~1 min | `0.00` Colab units
- **Commands:**
  1. **Primary (Publish LoRA adapter + Model Card — completed):**
     ```bash
     .venv/bin/python -m scripts.export_model --push
     ```
  2. **Optional Follow-Up Sub-Step (Merge 16-bit & Convert to GGUF `Q4_K_M`):**
     ```bash
     .venv/bin/python -m scripts.export_model --merge-local-dir outputs/granite-4.2-3b-pytest-merged
     # Convert merged safetensors to Q4_K_M GGUF via llama.cpp convert_hf_to_gguf.py + llama-quantize
     ```
  3. **Portfolio Finalization:** Updated `README.md` with verified benchmark table, live Hugging Face link, and training loss curve, then committed.
- **Completed Output Artifacts:**
  - Live Hugging Face adapter repo: `https://huggingface.co/obaida-albitar/granite-4.2-3b-pytest-gen` (6 files uploaded; `training_args.bin` excluded)
  - Updated `README.md`, `PROGRESS.md`, `results/training_loss_curve.png`, & final Git commit
  - Optional: local `Q4_K_M` `.gguf` verified in LM Studio / Ollama

---

## Colab Compute Ledger

| Phase / Run | Date (UTC) | Compute Env | Usage Before | Usage After | Units Used | Active Sessions | Notes |
| :--- | :--- | :--- | ---: | ---: | ---: | :---: | :--- |
| Baseline Quota | 2026-12-03 | — | `200.00` | `200.00` | `0.00` | `0` | Initial monthly Google AI Pro balance |
| Phase 0 (Setup & Tests) | 2026-12-03 | Local CPU | `200.00` | `200.00` | `0.00` | `0` | Resumability upgrades, unit/sandbox tests, Git init |
| Phase 1 (Dataset & Gold) | 2026-12-03 | Local 8-core CPU | `200.00` | `200.00` | `0.00` | `0` | Curated 2,000/150/150 splits + `reference_gold` eval |
| Phase 2 (Smoke Test) | 2026-12-08 | Colab `L4` | `200.00` | `199.42` | `0.58` | `0` | Balance change across attempts. One-shot run verified at step 10 with 5/5 suites parsed. |
| Phase 3 (`baseline`: `base_zeroshot` + `base_fewshot`) | 2026-12-10 | Colab `L4` | `199.19` | `195.55` | `3.64` | `0` | Pre-Phase 3 balance was `199.19` after delayed Phase 2 settlement. Generated 150 + 150 predictions. |
| Phase 3 (`baseline-thinking`: `base_thinking`) | 2026-12-10 | Colab `L4` | `195.55` | `191.87` | `3.68` | `0` | Generated 150 `<think>` predictions; total Phase 3 spend `7.32` units, `0` active sessions confirmed via `.venv/bin/colab sessions`. |
| Phase 4 (`train` — OAuth-blocked attempts) | 2026-12-11 | Colab `L4` | `191.87` | `188.46` | `3.41` | `0` | Two OAuth-blocked attempts stopped cleanly (`colab drivemount` requires human TTY/10-min window). |
| Phase 4 (`train` — completed) | 2026-12-11 | Colab `L4` | `188.46` | `183.63` | `4.83` | `0` | Full 2-epoch QLoRA training (`3998.8s`) + 150 zero-shot test predictions + adapter/metrics download; `0` active sessions confirmed. |
| Post-Audit (`infer-zeroshot`: `base_zeroshot` + `finetuned_lora`) | 2026-12-13 | Colab `L4` | `183.63` | `178.96` | `4.67` | `0` | Unattended zero-shot re-inference (`enable_drive_mount: false`, 0 browser prompts) using existing `final_adapter` with exact train/eval prompt parity + `truncation_side="left"`; `0` active sessions confirmed. |
| Phase 5 (Publish to HF Hub & Polish) | 2026-12-13 | Local CPU | `178.96` | `178.96` | `0.00` | `0` | Published LoRA adapter + Model Card (6 files, `training_args.bin` excluded) to `https://huggingface.co/obaida-albitar/granite-4.2-3b-pytest-gen`. |

---

## Experiment & Metrics Log

### Dataset Summary (`data/processed/dataset_summary.json`)
- **Train / Val / Test Counts:** `2,000 / 150 / 150`
- **Avg Train / Test Line Coverage:** `99.62% / 99.72%`
- **AST Duplicates:** `0`

### Benchmark Comparison
| Model / Run | Syntax Valid | Pass Rate | Line Cov (All) | Branch Cov (All) | Mutation Kill (All) | Avg Latency | Avg Tokens |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `reference_gold` | 100.0% | 99.3% | 99.0% | 97.7% | 87.8% | — | — |
| `base_zeroshot` | 76.7% | 16.0% | 16.0% | 15.9% | 14.7% | 17.68s | 794.7 |
| `base_fewshot` | 94.7% | 27.3% | 27.2% | 27.1% | 23.5% | 14.87s | 564.0 |
| `base_thinking` | 48.7% | 17.3% | 17.0% | 17.0% | 11.9% | 36.56s | 1756.7 |
| `finetuned_lora` | 94.7% | 32.7% | 32.4% | 31.9% | 25.6% | 22.21s | 395.8 |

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
   - Phase 5 complete -> Live Hugging Face repo `https://huggingface.co/obaida-albitar/granite-4.2-3b-pytest-gen`, `results/training_loss_curve.png`, updated `README.md`
4. **Optional Follow-Up (16-bit Merge & GGUF `Q4_K_M`):**
   ```bash
   .venv/bin/python -m scripts.export_model --merge-local-dir outputs/granite-4.2-3b-pytest-merged
   ```
