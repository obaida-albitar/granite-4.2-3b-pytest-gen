#!/usr/bin/env bash
# Helper script to run training and inference on a Google Colab GPU via google-colab-cli.
# Always stops the Colab VM on exit (even if an error occurs) so compute units aren't wasted.
#
# Usage:
#   ./scripts/run_on_colab.sh smoke              # Fast 10-step smoke test on L4 GPU
#   ./scripts/run_on_colab.sh baseline           # Run base predictions (zero-shot + few-shot)
#   ./scripts/run_on_colab.sh baseline-thinking  # Run base predictions with <think> mode
#   ./scripts/run_on_colab.sh train              # Full QLoRA fine-tuning + fine-tuned predictions
#   ./scripts/run_on_colab.sh resume-train       # Resume training from Drive/local checkpoint + predictions
#   GPU=T4 ./scripts/run_on_colab.sh train

set -euo pipefail

MODE="${1:-smoke}"
GPU="${GPU:-L4}"
SESSION="granite-pytest-ft"
if [[ "$MODE" == "smoke" ]]; then
  SESSION="granite-pytest-smoke-$$"
fi
COLAB_BIN="${COLAB_BIN:-.venv/bin/colab}"
# Allow a newly provisioned VM time to start its Jupyter kernel.
export REQUEST_TIMEOUT="${REQUEST_TIMEOUT:-120}"
DRIVE_BACKUP_DIR="/content/drive/MyDrive/granite-4.2-3b-pytest-gen/checkpoints"

case "$MODE" in
  smoke|baseline|baseline-thinking|train|resume-train)
    ;;
  *)
    echo "Unknown mode '$MODE'. Use one of: smoke | baseline | baseline-thinking | train | resume-train"
    exit 1
    ;;
esac

if [[ ! -x "$COLAB_BIN" ]]; then
  echo "Error: $COLAB_BIN not found. Install dependencies first:"
  echo "  .venv/bin/pip install -r requirements.txt"
  exit 1
fi

if [[ ! -f "data/processed/train.jsonl" || ! -f "data/processed/test.jsonl" ]]; then
  echo "Error: Processed dataset not found. Run dataset preparation first:"
  echo "  .venv/bin/python -m scripts.prepare_dataset"
  exit 1
fi

echo ">>> Checking Colab compute balance before run..."
"$COLAB_BIN" usage || true

cleanup() {
  echo ""
  echo ">>> Stopping Colab session '$SESSION' to protect compute units..."
  "$COLAB_BIN" stop -s "$SESSION" || true
  echo ">>> Checking Colab compute balance after run..."
  "$COLAB_BIN" usage || true
}
trap cleanup EXIT

echo ">>> Provisioning Colab GPU ($GPU) session '$SESSION'..."
"$COLAB_BIN" new -s "$SESSION" --gpu "$GPU"

if [[ "$MODE" == "train" || "$MODE" == "resume-train" ]]; then
  echo ">>> Mounting Google Drive on '$SESSION'..."
  "$COLAB_BIN" drivemount -s "$SESSION"
fi

echo ">>> Uploading workspace scripts and processed dataset..."
BUNDLE_ITEMS=(
  config.yaml
  requirements-colab.txt
  scripts
  data/processed/train.jsonl
  data/processed/val.jsonl
  data/processed/test.jsonl
)
if [[ "$MODE" == "baseline" || "$MODE" == "baseline-thinking" || "$MODE" == "resume-train" ]]; then
  if compgen -G "results/*.jsonl" > /dev/null; then
    for f in results/*.jsonl; do
      BUNDLE_ITEMS+=("$f")
    done
  fi
fi

tar -czf /tmp/granite_pytest_bundle.tar.gz "${BUNDLE_ITEMS[@]}"

"$COLAB_BIN" upload -s "$SESSION" /tmp/granite_pytest_bundle.tar.gz /content/bundle.tar.gz
rm -f /tmp/granite_pytest_bundle.tar.gz

"$COLAB_BIN" exec -s "$SESSION" --timeout 0 <<'PYEOF'
import os, subprocess, sys

def run_live(cmd, cwd=None):
    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"
    proc = subprocess.Popen(
        cmd,
        cwd=cwd,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )
    assert proc.stdout is not None
    for line in proc.stdout:
        sys.stdout.write(line)
        sys.stdout.flush()
    rc = proc.wait()
    if rc != 0:
        raise RuntimeError(f"Command failed (exit {rc}): {' '.join(cmd)}")

os.makedirs("/content/work", exist_ok=True)
run_live(["tar", "-xzf", "/content/bundle.tar.gz", "-C", "/content/work"])
print("Workspace unpacked.", flush=True)
PYEOF

echo ">>> Installing Colab dependencies via uv..."
"$COLAB_BIN" install -s "$SESSION" -r requirements-colab.txt

case "$MODE" in
  smoke)
    echo ">>> Running 10-step smoke training test on $GPU..."
    "$COLAB_BIN" exec -s "$SESSION" --timeout 0 <<'PYEOF'
run_live(["python", "-u", "-m", "scripts.train_colab", "--max-steps", "10"], cwd="/content/work")
run_live(
    [
        "python", "-u", "-m", "scripts.generate_predictions",
        "--adapter-dir", "outputs/granite-4.2-3b-pytest-lora/final_adapter",
        "--few-shot",
        "--output", "results/smoke_preds.jsonl",
        "--limit", "5",
    ],
    cwd="/content/work",
)
PYEOF
    mkdir -p results
    "$COLAB_BIN" download -s "$SESSION" /content/work/outputs/granite-4.2-3b-pytest-lora/training_metrics.json ./results/smoke_training_metrics.json
    "$COLAB_BIN" download -s "$SESSION" /content/work/results/smoke_preds.jsonl ./results/smoke_preds.jsonl
    .venv/bin/python -m scripts.validate_smoke \
      --training-metrics results/smoke_training_metrics.json \
      --predictions results/smoke_preds.jsonl
    ;;

  baseline)
    echo ">>> Generating base model zero-shot predictions on $GPU..."
    "$COLAB_BIN" exec -s "$SESSION" --timeout 0 <<'PYEOF'
run_live(
    [
        "python", "-u", "-m", "scripts.generate_predictions",
        "--output", "results/base_zeroshot.jsonl",
        "--resume",
    ],
    cwd="/content/work",
)
PYEOF
    mkdir -p results
    "$COLAB_BIN" download -s "$SESSION" /content/work/results/base_zeroshot.jsonl ./results/base_zeroshot.jsonl
    echo ">>> Generating base model few-shot predictions on $GPU..."
    "$COLAB_BIN" exec -s "$SESSION" --timeout 0 <<'PYEOF'
run_live(
    [
        "python", "-u", "-m", "scripts.generate_predictions",
        "--few-shot",
        "--output", "results/base_fewshot.jsonl",
        "--resume",
    ],
    cwd="/content/work",
)
PYEOF
    "$COLAB_BIN" download -s "$SESSION" /content/work/results/base_fewshot.jsonl ./results/base_fewshot.jsonl
    ;;

  baseline-thinking)
    echo ">>> Generating base model predictions with <think> mode on $GPU..."
    "$COLAB_BIN" exec -s "$SESSION" --timeout 0 <<'PYEOF'
run_live(
    [
        "python", "-u", "-m", "scripts.generate_predictions",
        "--enable-thinking",
        "--output", "results/base_thinking.jsonl",
        "--resume",
    ],
    cwd="/content/work",
)
PYEOF
    mkdir -p results
    "$COLAB_BIN" download -s "$SESSION" /content/work/results/base_thinking.jsonl ./results/base_thinking.jsonl
    ;;

  train)
    echo ">>> Running full QLoRA fine-tuning + fine-tuned test predictions on $GPU..."
    "$COLAB_BIN" exec -s "$SESSION" --timeout 0 <<PYEOF
run_live(
    [
        "python", "-u", "-m", "scripts.train_colab",
        "--drive-backup-dir", "$DRIVE_BACKUP_DIR",
    ],
    cwd="/content/work",
)
run_live(
    [
        "python", "-u", "-m", "scripts.generate_predictions",
        "--adapter-dir", "outputs/granite-4.2-3b-pytest-lora/final_adapter",
        "--output", "results/finetuned_lora.jsonl",
        "--resume",
    ],
    cwd="/content/work",
)
archive_items = ["final_adapter", "training_metrics.json"]
if os.path.exists("/content/work/outputs/granite-4.2-3b-pytest-lora/training_loss_curve.png"):
    archive_items.append("training_loss_curve.png")
run_live(
    [
        "tar", "-czf", "/content/adapter_and_metrics.tar.gz",
        "-C", "/content/work/outputs/granite-4.2-3b-pytest-lora",
        *archive_items,
    ],
)
PYEOF
    mkdir -p results outputs/granite-4.2-3b-pytest-lora
    "$COLAB_BIN" download -s "$SESSION" /content/work/results/finetuned_lora.jsonl ./results/finetuned_lora.jsonl
    "$COLAB_BIN" download -s "$SESSION" /content/adapter_and_metrics.tar.gz /tmp/adapter_and_metrics.tar.gz
    tar -xzf /tmp/adapter_and_metrics.tar.gz -C outputs/granite-4.2-3b-pytest-lora
    rm -f /tmp/adapter_and_metrics.tar.gz
    echo ">>> Downloaded adapter to outputs/granite-4.2-3b-pytest-lora/final_adapter"
    ;;

  resume-train)
    echo ">>> Resuming QLoRA fine-tuning from checkpoint + fine-tuned test predictions on $GPU..."
    "$COLAB_BIN" exec -s "$SESSION" --timeout 0 <<PYEOF
run_live(
    [
        "python", "-u", "-m", "scripts.train_colab",
        "--drive-backup-dir", "$DRIVE_BACKUP_DIR",
        "--resume-from-checkpoint", "auto",
    ],
    cwd="/content/work",
)
run_live(
    [
        "python", "-u", "-m", "scripts.generate_predictions",
        "--adapter-dir", "outputs/granite-4.2-3b-pytest-lora/final_adapter",
        "--output", "results/finetuned_lora.jsonl",
        "--resume",
    ],
    cwd="/content/work",
)
archive_items = ["final_adapter", "training_metrics.json"]
if os.path.exists("/content/work/outputs/granite-4.2-3b-pytest-lora/training_loss_curve.png"):
    archive_items.append("training_loss_curve.png")
run_live(
    [
        "tar", "-czf", "/content/adapter_and_metrics.tar.gz",
        "-C", "/content/work/outputs/granite-4.2-3b-pytest-lora",
        *archive_items,
    ],
)
PYEOF
    mkdir -p results outputs/granite-4.2-3b-pytest-lora
    "$COLAB_BIN" download -s "$SESSION" /content/work/results/finetuned_lora.jsonl ./results/finetuned_lora.jsonl
    "$COLAB_BIN" download -s "$SESSION" /content/adapter_and_metrics.tar.gz /tmp/adapter_and_metrics.tar.gz
    tar -xzf /tmp/adapter_and_metrics.tar.gz -C outputs/granite-4.2-3b-pytest-lora
    rm -f /tmp/adapter_and_metrics.tar.gz
    echo ">>> Downloaded adapter to outputs/granite-4.2-3b-pytest-lora/final_adapter"
    ;;
esac

echo ">>> Done! Evaluate locally with:"
echo "    .venv/bin/python -m scripts.evaluate --predictions results/*.jsonl"
