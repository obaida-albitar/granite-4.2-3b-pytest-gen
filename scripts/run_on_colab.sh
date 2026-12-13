#!/usr/bin/env bash
# Helper script to run training and inference on a Google Colab GPU via google-colab-cli.
# Always stops the Colab VM on exit (even if an error occurs) so compute units aren't wasted.
#
# Usage:
#   ./scripts/run_on_colab.sh smoke              # Fast smoke test on L4 GPU
#   ./scripts/run_on_colab.sh baseline           # Run base predictions (zero-shot + few-shot)
#   ./scripts/run_on_colab.sh baseline-thinking  # Run base predictions with <think> mode
#   ./scripts/run_on_colab.sh train              # Full QLoRA fine-tuning + fine-tuned predictions
#   ./scripts/run_on_colab.sh resume-train       # Resume training from Drive/local checkpoint + predictions
#   ./scripts/run_on_colab.sh infer-finetuned    # Upload existing final_adapter & generate finetuned_lora.jsonl
#   ./scripts/run_on_colab.sh infer-zeroshot     # Generate base_zeroshot.jsonl + finetuned_lora.jsonl in one VM
#   GPU=T4 ./scripts/run_on_colab.sh train

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$REPO_ROOT"

if [[ -x "$REPO_ROOT/.venv/bin/python" ]]; then
  PYTHON_BIN="$REPO_ROOT/.venv/bin/python"
elif command -v python3 >/dev/null 2>&1; then
  PYTHON_BIN="$(command -v python3)"
else
  PYTHON_BIN="$(command -v python)"
fi

load_dotenv_file() {
  local env_file="$1"
  [[ -f "$env_file" ]] || return 0
  local raw_line line key val first_char last_char
  while IFS= read -r raw_line || [[ -n "$raw_line" ]]; do
    line="${raw_line%$'\r'}"
    line="${line#"${line%%[![:space:]]*}"}"
    line="${line%"${line##*[![:space:]]}"}"
    [[ -z "$line" || "$line" == \#* ]] && continue
    if [[ "$line" =~ ^export[[:space:]]+(.+)$ ]]; then
      line="${BASH_REMATCH[1]}"
      line="${line#"${line%%[![:space:]]*}"}"
    fi
    [[ "$line" != *=* ]] && continue
    key="${line%%=*}"
    val="${line#*=}"
    key="${key%"${key##*[![:space:]]}"}"
    key="${key#"${key%%[![:space:]]*}"}"
    [[ "$key" =~ ^[A-Za-z_][A-Za-z0-9_]*$ ]] || continue
    val="${val#"${val%%[![:space:]]*}"}"
    val="${val%"${val##*[![:space:]]}"}"
    if (( ${#val} >= 2 )); then
      first_char="${val:0:1}"
      last_char="${val: -1}"
      if [[ ( "$first_char" == '"' && "$last_char" == '"' ) || ( "$first_char" == "'" && "$last_char" == "'" ) ]]; then
        val="${val:1:${#val}-2}"
      fi
    fi
    if [[ -z "${!key:-}" ]]; then
      printf -v "$key" '%s' "$val"
      export "$key"
    fi
  done < "$env_file"
}

normalize_bool() {
  local val
  val="$(printf '%s' "$1" | tr '[:upper:]' '[:lower:]')"
  case "$val" in
    1|true|yes|on) printf '%s\n' "true" ;;
    0|false|no|off|"") printf '%s\n' "false" ;;
    *)
      echo "Error: invalid boolean value '$1' for ENABLE_DRIVE_MOUNT (expected true/false/1/0/yes/no)" >&2
      exit 1
      ;;
  esac
}

# Precedence: exported shell env > .env > config.yaml
load_dotenv_file "$REPO_ROOT/.env"

{
  IFS= read -r CFG_GPU
  IFS= read -r CFG_SESSION_PREFIX
  IFS= read -r CFG_REQUEST_TIMEOUT
  IFS= read -r CFG_ENABLE_DRIVE_MOUNT
  IFS= read -r CFG_DRIVE_BACKUP_DIR
  IFS= read -r CFG_SMOKE_MAX_STEPS
  IFS= read -r CFG_SMOKE_EVAL_LIMIT
  IFS= read -r CFG_OUTPUT_DIR
} < <("$PYTHON_BIN" - "$REPO_ROOT/config.yaml" <<'PYEOF'
import sys, yaml

with open(sys.argv[1], "r", encoding="utf-8") as fh:
    cfg = yaml.safe_load(fh) or {}

colab = cfg.get("colab") or {}
training = cfg.get("training") or {}

def fmt(val, default):
    if val is None:
        return str(default)
    if isinstance(val, bool):
        return "true" if val else "false"
    return str(val)

for item in (
    fmt(colab.get("gpu"), "L4"),
    fmt(colab.get("session_prefix"), "granite-pytest"),
    fmt(colab.get("request_timeout_sec"), "120"),
    fmt(colab.get("enable_drive_mount"), "false"),
    fmt(colab.get("drive_backup_dir"), "/content/drive/MyDrive/granite-4.2-3b-pytest-gen/checkpoints"),
    fmt(colab.get("smoke_max_steps"), "10"),
    fmt(colab.get("smoke_eval_limit"), "5"),
    fmt(training.get("output_dir"), "outputs/granite-4.2-3b-pytest-lora"),
):
    print(item)
PYEOF
)

MODE="${1:-smoke}"
GPU="${GPU:-$CFG_GPU}"
SESSION_PREFIX="${SESSION_PREFIX:-$CFG_SESSION_PREFIX}"
SESSION="${SESSION_PREFIX}-ft"
if [[ "$MODE" == "smoke" ]]; then
  SESSION="${SESSION_PREFIX}-smoke-$$"
fi
COLAB_BIN="${COLAB_BIN:-$REPO_ROOT/.venv/bin/colab}"
# Allow a newly provisioned VM time to start its Jupyter kernel.
export REQUEST_TIMEOUT="${REQUEST_TIMEOUT:-$CFG_REQUEST_TIMEOUT}"
ENABLE_DRIVE_MOUNT="$(normalize_bool "${ENABLE_DRIVE_MOUNT:-$CFG_ENABLE_DRIVE_MOUNT}")"
DRIVE_BACKUP_DIR="${DRIVE_BACKUP_DIR:-$CFG_DRIVE_BACKUP_DIR}"
SMOKE_MAX_STEPS="${SMOKE_MAX_STEPS:-$CFG_SMOKE_MAX_STEPS}"
SMOKE_EVAL_LIMIT="${SMOKE_EVAL_LIMIT:-$CFG_SMOKE_EVAL_LIMIT}"
OUTPUT_DIR="${OUTPUT_DIR:-$CFG_OUTPUT_DIR}"

case "$MODE" in
  smoke|baseline|baseline-thinking|train|resume-train|infer-finetuned|infer-zeroshot)
    ;;
  *)
    echo "Unknown mode '$MODE'. Use one of: smoke | baseline | baseline-thinking | train | resume-train | infer-finetuned | infer-zeroshot"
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

if [[ "$MODE" == "infer-finetuned" || "$MODE" == "infer-zeroshot" ]]; then
  if [[ ! -d "${OUTPUT_DIR}/final_adapter" ]]; then
    echo "Error: Existing adapter directory not found at ${OUTPUT_DIR}/final_adapter."
    exit 1
  fi
fi

LOCAL_ENV_FILE=""
BUNDLE_TAR=""
ADAPTER_TAR=""
ADAPTER_CHUNKS_DIR=""
SESSION_STARTED=false
CLEANUP_DONE=false

cleanup() {
  if [[ "$CLEANUP_DONE" == "true" ]]; then
    return
  fi
  CLEANUP_DONE=true
  rm -f "${LOCAL_ENV_FILE:-}" "${BUNDLE_TAR:-}" "${ADAPTER_TAR:-}"
  if [[ -n "${ADAPTER_CHUNKS_DIR:-}" && -d "$ADAPTER_CHUNKS_DIR" ]]; then
    rm -rf "$ADAPTER_CHUNKS_DIR"
  fi
  if [[ "${SESSION_STARTED:-false}" == "true" ]]; then
    "$COLAB_BIN" exec -s "$SESSION" <<'PYEOF' >/dev/null 2>&1 || true
import os
if os.path.exists("/content/.env.colab"):
    os.remove("/content/.env.colab")
PYEOF
    echo ""
    echo ">>> Stopping Colab session '$SESSION' to protect compute units..."
    "$COLAB_BIN" stop -s "$SESSION" || true
    echo ">>> Checking Colab compute balance after run..."
    "$COLAB_BIN" usage || true
  fi
}
trap cleanup EXIT
trap 'cleanup; exit 130' INT
trap 'cleanup; exit 143' TERM

read -r -d '' COLAB_PY_PREAMBLE <<'PYEOF' || true
import os, subprocess, sys

def load_colab_env(env_path="/content/.env.colab"):
    if not os.path.isfile(env_path):
        return
    try:
        os.chmod(env_path, 0o600)
    except OSError:
        pass
    with open(env_path, "r", encoding="utf-8") as fh:
        for raw_line in fh:
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            k = k.strip()
            if k and k not in os.environ:
                os.environ[k] = v.strip()

load_colab_env()

def run_live(cmd, cwd=None):
    load_colab_env()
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
PYEOF

echo ">>> Checking Colab compute balance before run..."
"$COLAB_BIN" usage || true

echo ">>> Provisioning Colab GPU ($GPU) session '$SESSION'..."
SESSION_STARTED=true
"$COLAB_BIN" new -s "$SESSION" --gpu "$GPU"

if [[ -n "${HF_TOKEN:-}" || -n "${WANDB_API_KEY:-}" ]]; then
  LOCAL_ENV_FILE="$(mktemp /tmp/granite_colab_env.XXXXXX)"
  chmod 600 "$LOCAL_ENV_FILE"
  : > "$LOCAL_ENV_FILE"
  if [[ -n "${HF_TOKEN:-}" ]]; then
    printf 'HF_TOKEN=%s\n' "$HF_TOKEN" >> "$LOCAL_ENV_FILE"
  fi
  if [[ -n "${WANDB_API_KEY:-}" ]]; then
    printf 'WANDB_API_KEY=%s\n' "$WANDB_API_KEY" >> "$LOCAL_ENV_FILE"
  fi
  "$COLAB_BIN" upload -s "$SESSION" "$LOCAL_ENV_FILE" /content/.env.colab
  rm -f "$LOCAL_ENV_FILE"
  LOCAL_ENV_FILE=""
fi

USE_DRIVE_BACKUP=false
if [[ "$MODE" == "train" || "$MODE" == "resume-train" ]]; then
  if [[ "$ENABLE_DRIVE_MOUNT" == "true" ]]; then
    echo ">>> Mounting Google Drive on '$SESSION'..."
    "$COLAB_BIN" drivemount -s "$SESSION" || true
    if "$COLAB_BIN" exec -s "$SESSION" --timeout 0 <<'PYEOF'
import subprocess, sys
rc = subprocess.run(["mountpoint", "-q", "/content/drive"]).returncode
if rc != 0:
    sys.exit(1)
PYEOF
    then
      USE_DRIVE_BACKUP=true
    else
      if [[ "$MODE" == "resume-train" ]]; then
        echo "Error: Google Drive failed to mount at /content/drive; cannot resume-train." >&2
        exit 1
      fi
      echo "Warning: Google Drive failed to mount at /content/drive; continuing without --drive-backup-dir." >&2
      USE_DRIVE_BACKUP=false
    fi
  else
    echo ">>> Skipping Google Drive mount (ENABLE_DRIVE_MOUNT=false)."
    USE_DRIVE_BACKUP=false
  fi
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
case "$MODE" in
  baseline)
    for f in results/base_zeroshot.jsonl results/base_fewshot.jsonl; do
      [[ -f "$f" ]] && BUNDLE_ITEMS+=("$f")
    done
    ;;
  baseline-thinking)
    [[ -f "results/base_thinking.jsonl" ]] && BUNDLE_ITEMS+=("results/base_thinking.jsonl")
    ;;
  train|resume-train)
    [[ -f "results/finetuned_lora.jsonl" ]] && BUNDLE_ITEMS+=("results/finetuned_lora.jsonl")
    ;;
  infer-finetuned)
    [[ -f "results/finetuned_lora.jsonl" ]] && BUNDLE_ITEMS+=("results/finetuned_lora.jsonl")
    ;;
  infer-zeroshot)
    for f in results/base_zeroshot.jsonl results/finetuned_lora.jsonl; do
      [[ -f "$f" ]] && BUNDLE_ITEMS+=("$f")
    done
    ;;
  smoke)
    ;;
esac

BUNDLE_TAR="$(mktemp /tmp/granite_pytest_bundle.XXXXXX.tar.gz)"
tar --exclude='__pycache__' --exclude='*.pyc' -czf "$BUNDLE_TAR" "${BUNDLE_ITEMS[@]}"

"$COLAB_BIN" upload -s "$SESSION" "$BUNDLE_TAR" /content/bundle.tar.gz
rm -f "$BUNDLE_TAR"
BUNDLE_TAR=""

"$COLAB_BIN" exec -s "$SESSION" --timeout 0 <<PYEOF
$COLAB_PY_PREAMBLE

os.makedirs("/content/work", exist_ok=True)
run_live(["tar", "-xzf", "/content/bundle.tar.gz", "-C", "/content/work"])
print("Workspace unpacked.", flush=True)
PYEOF

echo ">>> Installing Colab dependencies via uv..."
"$COLAB_BIN" install -s "$SESSION" -r requirements-colab.txt

if [[ "$MODE" == "infer-finetuned" || "$MODE" == "infer-zeroshot" ]]; then
  echo ">>> Uploading existing LoRA adapter from ${OUTPUT_DIR}/final_adapter (chunked)..."
  ADAPTER_CHUNKS_DIR="$(mktemp -d /tmp/granite_adapter_chunks.XXXXXX)"
  ADAPTER_TAR="$ADAPTER_CHUNKS_DIR/adapter.tar.gz"
  tar --exclude='__pycache__' --exclude='*.pyc' --exclude='training_args.bin' \
    -czf "$ADAPTER_TAR" -C "$OUTPUT_DIR" final_adapter
  split -b 15m -d "$ADAPTER_TAR" "$ADAPTER_CHUNKS_DIR/part_"
  for chunk in "$ADAPTER_CHUNKS_DIR"/part_*; do
    chunk_name="$(basename "$chunk")"
    "$COLAB_BIN" upload -s "$SESSION" "$chunk" "/content/adapter_${chunk_name}"
  done
  rm -rf "$ADAPTER_CHUNKS_DIR"
  ADAPTER_CHUNKS_DIR=""
  ADAPTER_TAR=""
  "$COLAB_BIN" exec -s "$SESSION" --timeout 0 <<PYEOF
$COLAB_PY_PREAMBLE

import glob
parts = sorted(glob.glob("/content/adapter_part_*"))
if not parts:
    raise RuntimeError("No uploaded adapter chunks found on Colab VM.")
with open("/content/uploaded_adapter.tar.gz", "wb") as out_fh:
    for p in parts:
        with open(p, "rb") as in_fh:
            out_fh.write(in_fh.read())
        os.remove(p)
out_dir_abs = os.path.join("/content/work", "$OUTPUT_DIR")
os.makedirs(out_dir_abs, exist_ok=True)
run_live(["tar", "-xzf", "/content/uploaded_adapter.tar.gz", "-C", out_dir_abs])
os.remove("/content/uploaded_adapter.tar.gz")
print("Uploaded LoRA adapter unpacked.", flush=True)
PYEOF
fi

case "$MODE" in
  smoke)
    echo ">>> Running ${SMOKE_MAX_STEPS}-step smoke training test on $GPU..."
    "$COLAB_BIN" exec -s "$SESSION" --timeout 0 <<PYEOF
$COLAB_PY_PREAMBLE

run_live(["python", "-u", "-m", "scripts.train_colab", "--max-steps", "$SMOKE_MAX_STEPS"], cwd="/content/work")
run_live(
    [
        "python", "-u", "-m", "scripts.generate_predictions",
        "--adapter-dir", "${OUTPUT_DIR}/final_adapter",
        "--few-shot",
        "--output", "results/smoke_preds.jsonl",
        "--limit", "$SMOKE_EVAL_LIMIT",
    ],
    cwd="/content/work",
)
PYEOF
    mkdir -p results
    "$COLAB_BIN" download -s "$SESSION" "/content/work/${OUTPUT_DIR}/training_metrics.json" ./results/smoke_training_metrics.json
    "$COLAB_BIN" download -s "$SESSION" /content/work/results/smoke_preds.jsonl ./results/smoke_preds.jsonl
    "$PYTHON_BIN" -m scripts.validate_smoke \
      --training-metrics results/smoke_training_metrics.json \
      --predictions results/smoke_preds.jsonl
    ;;

  baseline)
    echo ">>> Generating base model zero-shot predictions on $GPU..."
    "$COLAB_BIN" exec -s "$SESSION" --timeout 0 <<PYEOF
$COLAB_PY_PREAMBLE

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
    "$COLAB_BIN" exec -s "$SESSION" --timeout 0 <<PYEOF
$COLAB_PY_PREAMBLE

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
    "$COLAB_BIN" exec -s "$SESSION" --timeout 0 <<PYEOF
$COLAB_PY_PREAMBLE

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

  train|resume-train)
    if [[ "$MODE" == "resume-train" ]]; then
      echo ">>> Phase 1: Resuming QLoRA fine-tuning from checkpoint on $GPU..."
    else
      echo ">>> Phase 1: Running full QLoRA fine-tuning on $GPU..."
    fi
    "$COLAB_BIN" exec -s "$SESSION" --timeout 0 <<PYEOF
$COLAB_PY_PREAMBLE

train_cmd = ["python", "-u", "-m", "scripts.train_colab"]
if "$USE_DRIVE_BACKUP" == "true":
    train_cmd.extend(["--drive-backup-dir", "$DRIVE_BACKUP_DIR"])
if "$MODE" == "resume-train":
    train_cmd.extend(["--resume-from-checkpoint", "auto"])

run_live(train_cmd, cwd="/content/work")

out_dir_abs = os.path.join("/content/work", "$OUTPUT_DIR")
archive_items = ["final_adapter", "training_metrics.json"]
if os.path.exists(os.path.join(out_dir_abs, "training_loss_curve.png")):
    archive_items.append("training_loss_curve.png")
run_live(
    [
        "tar", "--exclude=__pycache__", "--exclude=*.pyc",
        "-czf", "/content/adapter_and_metrics.tar.gz",
        "-C", out_dir_abs,
        *archive_items,
    ],
)
PYEOF
    mkdir -p results "$OUTPUT_DIR"
    ADAPTER_TAR="$(mktemp /tmp/granite_adapter_and_metrics.XXXXXX.tar.gz)"
    "$COLAB_BIN" download -s "$SESSION" /content/adapter_and_metrics.tar.gz "$ADAPTER_TAR"
    tar -xzf "$ADAPTER_TAR" -C "$OUTPUT_DIR"
    rm -f "$ADAPTER_TAR"
    ADAPTER_TAR=""
    echo ">>> Downloaded adapter and training metrics to ${OUTPUT_DIR}/final_adapter"

    echo ">>> Phase 2: Generating fine-tuned test predictions on $GPU..."
    "$COLAB_BIN" exec -s "$SESSION" --timeout 0 <<PYEOF
$COLAB_PY_PREAMBLE

run_live(
    [
        "python", "-u", "-m", "scripts.generate_predictions",
        "--adapter-dir", "${OUTPUT_DIR}/final_adapter",
        "--output", "results/finetuned_lora.jsonl",
        "--resume",
    ],
    cwd="/content/work",
)
PYEOF
    "$COLAB_BIN" download -s "$SESSION" /content/work/results/finetuned_lora.jsonl ./results/finetuned_lora.jsonl
    ;;

  infer-finetuned)
    echo ">>> Generating fine-tuned test predictions using existing adapter on $GPU..."
    "$COLAB_BIN" exec -s "$SESSION" --timeout 0 <<PYEOF
$COLAB_PY_PREAMBLE

run_live(
    [
        "python", "-u", "-m", "scripts.generate_predictions",
        "--adapter-dir", "${OUTPUT_DIR}/final_adapter",
        "--output", "results/finetuned_lora.jsonl",
        "--resume",
    ],
    cwd="/content/work",
)
PYEOF
    mkdir -p results
    "$COLAB_BIN" download -s "$SESSION" /content/work/results/finetuned_lora.jsonl ./results/finetuned_lora.jsonl
    ;;

  infer-zeroshot)
    echo ">>> Step 1/2: Generating base model zero-shot predictions on $GPU..."
    "$COLAB_BIN" exec -s "$SESSION" --timeout 0 <<PYEOF
$COLAB_PY_PREAMBLE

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

    echo ">>> Step 2/2: Generating fine-tuned LoRA zero-shot predictions on $GPU..."
    "$COLAB_BIN" exec -s "$SESSION" --timeout 0 <<PYEOF
$COLAB_PY_PREAMBLE

run_live(
    [
        "python", "-u", "-m", "scripts.generate_predictions",
        "--adapter-dir", "${OUTPUT_DIR}/final_adapter",
        "--output", "results/finetuned_lora.jsonl",
        "--resume",
    ],
    cwd="/content/work",
)
PYEOF
    "$COLAB_BIN" download -s "$SESSION" /content/work/results/finetuned_lora.jsonl ./results/finetuned_lora.jsonl
    ;;
esac

echo ">>> Done! Evaluate locally with:"
echo "    .venv/bin/python -m scripts.evaluate --predictions results/*.jsonl"
