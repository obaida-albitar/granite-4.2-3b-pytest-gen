"""QLoRA supervised fine-tuning script for ibm-granite/granite-4.2-3b on Colab GPUs.

Designed for Google Colab L4 (24 GB, bf16) and T4 (16 GB, fp16). Computes loss
exclusively on assistant pytest completions using Granite 4.2's chat template.
"""

from __future__ import annotations

import argparse
import inspect
import json
import os
import re
import shutil
import time
from pathlib import Path
from typing import Any

import yaml

from scripts.prompts import apply_granite_chat_template


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def resolve_checkpoint_path(
    resume_arg: str | None,
    output_dir: Path,
    drive_backup_dir: Path | None = None,
) -> str | None:
    """Resolve `--resume-from-checkpoint` ('auto' or explicit path) to a checkpoint dir."""
    if resume_arg is None or not resume_arg.strip():
        return None

    candidate_arg = resume_arg.strip()
    if candidate_arg.lower() == "auto":
        candidates: list[tuple[int, int, Path]] = []
        search_dirs: list[tuple[int, Path]] = [(1, output_dir)]
        if drive_backup_dir is not None:
            search_dirs.append((0, drive_backup_dir))

        for priority, base_dir in search_dirs:
            if not base_dir.exists():
                continue
            for entry in base_dir.iterdir():
                if not entry.is_dir():
                    continue
                match = re.fullmatch(r"checkpoint-(\d+)", entry.name)
                if match:
                    candidates.append((int(match.group(1)), priority, entry))

        if not candidates:
            return None

        candidates.sort(key=lambda item: (item[0], item[1]))
        return str(candidates[-1][2])

    explicit = Path(candidate_arg)
    if not explicit.exists():
        raise FileNotFoundError(f"Checkpoint path not found: {explicit}")
    return str(explicit)


def save_loss_curve(log_history: list[dict[str, Any]], output_path: Path) -> bool:
    """Plot training and validation loss curves to `output_path` if matplotlib is installed."""
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("Warning: matplotlib is not installed; skipping training_loss_curve.png.")
        return False

    train_steps = [
        entry["step"]
        for entry in log_history
        if "loss" in entry and "step" in entry
    ]
    train_loss = [
        entry["loss"]
        for entry in log_history
        if "loss" in entry and "step" in entry
    ]
    eval_steps = [
        entry["step"]
        for entry in log_history
        if "eval_loss" in entry and "step" in entry
    ]
    eval_loss = [
        entry["eval_loss"]
        for entry in log_history
        if "eval_loss" in entry and "step" in entry
    ]

    if not train_steps and not eval_steps:
        return False

    plt.figure(figsize=(8, 4.5))
    if train_steps:
        plt.plot(train_steps, train_loss, label="Train Loss")
    if eval_steps:
        plt.plot(eval_steps, eval_loss, marker="o", label="Validation Loss")
    plt.title("Granite 4.2 3B QLoRA Training Loss Curve")
    plt.xlabel("Step")
    plt.ylabel("Loss")
    plt.grid(alpha=0.3)
    plt.legend()
    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=150)
    plt.close()
    return True


def _build_drive_backup_callback(drive_backup_dir: Path) -> Any:
    """Create a TrainerCallback that atomically mirrors saved checkpoints to Drive."""
    from transformers import TrainerCallback

    class DriveCheckpointBackupCallback(TrainerCallback):
        def on_save(self, args: Any, state: Any, control: Any, **kwargs: Any) -> None:
            ckpt_name = f"checkpoint-{state.global_step}"
            src = Path(args.output_dir) / ckpt_name
            if not src.is_dir():
                return
            try:
                drive_backup_dir.mkdir(parents=True, exist_ok=True)
                dest = drive_backup_dir / ckpt_name
                tmp_dest = drive_backup_dir / f".tmp_{ckpt_name}"
                if tmp_dest.exists():
                    shutil.rmtree(tmp_dest)
                shutil.copytree(src, tmp_dest)
                if dest.exists():
                    shutil.rmtree(dest)
                tmp_dest.rename(dest)
                print(f"Mirrored {ckpt_name} to Drive backup: {dest}")
            except Exception as exc:
                print(f"Warning: failed to mirror {ckpt_name} to Drive: {exc}")

    return DriveCheckpointBackupCallback()


def build_prompt_completion_dataset(
    records: list[dict[str, Any]],
    tokenizer: Any,
    enable_thinking: bool = False,
) -> Any:
    """Convert chat `messages` into exact `(prompt, completion)` pairs for TRL."""
    from datasets import Dataset

    prompts: list[str] = []
    completions: list[str] = []

    for rec in records:
        messages = rec["messages"]
        prompt_msgs = messages[:-1]
        assistant_msg = messages[-1]["content"]

        prompt_str = apply_granite_chat_template(
            tokenizer,
            prompt_msgs,
            add_generation_prompt=True,
            enable_thinking=enable_thinking,
        )
        full_str = apply_granite_chat_template(
            tokenizer,
            messages,
            add_generation_prompt=False,
            enable_thinking=enable_thinking,
        )

        if full_str.startswith(prompt_str):
            completion_str = full_str[len(prompt_str) :]
        else:
            eos = tokenizer.eos_token or ""
            completion_str = assistant_msg + eos

        prompts.append(prompt_str)
        completions.append(completion_str)

    return Dataset.from_dict({"prompt": prompts, "completion": completions})


def build_sft_config(cfg: dict[str, Any], output_dir: Path, max_steps: int) -> Any:
    """Construct TRL SFTConfig cleanly across TRL 0.17+ versions."""
    import torch
    from trl import SFTConfig

    tr_cfg = cfg["training"]
    max_seq_len = cfg["model"]["max_seq_length"]
    use_bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()

    sig = inspect.signature(SFTConfig.__init__).parameters
    kwargs: dict[str, Any] = {
        "output_dir": str(output_dir),
        "num_train_epochs": tr_cfg["num_train_epochs"],
        "max_steps": max_steps,
        "per_device_train_batch_size": tr_cfg["per_device_train_batch_size"],
        "per_device_eval_batch_size": tr_cfg["per_device_eval_batch_size"],
        "gradient_accumulation_steps": tr_cfg["gradient_accumulation_steps"],
        "learning_rate": float(tr_cfg["learning_rate"]),
        "lr_scheduler_type": tr_cfg["lr_scheduler_type"],
        "weight_decay": tr_cfg["weight_decay"],
        "max_grad_norm": tr_cfg["max_grad_norm"],
        "logging_steps": tr_cfg["logging_steps"],
        "eval_steps": tr_cfg["eval_steps"],
        "save_steps": tr_cfg["save_steps"],
        "save_total_limit": tr_cfg["save_total_limit"],
        "bf16": use_bf16,
        "fp16": torch.cuda.is_available() and not use_bf16,
        "optim": "paged_adamw_8bit" if tr_cfg["use_4bit_qlora"] else "adamw_torch",
        "gradient_checkpointing": tr_cfg["gradient_checkpointing"],
        "gradient_checkpointing_kwargs": {"use_reentrant": False},
        "load_best_model_at_end": True,
        "metric_for_best_model": "eval_loss",
        "greater_is_better": False,
        "report_to": "none",
        "seed": cfg["project"]["seed"],
        "save_strategy": "steps",
    }

    # Newer Transformers accepts the warmup fraction through warmup_steps.
    warmup_arg = "warmup_ratio" if "warmup_ratio" in sig else "warmup_steps"
    kwargs[warmup_arg] = tr_cfg["warmup_ratio"]

    if "eval_strategy" in sig:
        kwargs["eval_strategy"] = "steps"
    elif "evaluation_strategy" in sig:
        kwargs["evaluation_strategy"] = "steps"

    if "max_length" in sig:
        kwargs["max_length"] = max_seq_len
    elif "max_seq_length" in sig:
        kwargs["max_seq_length"] = max_seq_len

    if "completion_only_loss" in sig:
        kwargs["completion_only_loss"] = True

    if "packing" in sig:
        kwargs["packing"] = False

    return SFTConfig(**kwargs)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Fine-tune ibm-granite/granite-4.2-3b with QLoRA for pytest generation."
    )
    parser.add_argument("--config", type=Path, default=Path("config.yaml"))
    parser.add_argument(
        "--max-steps",
        type=int,
        default=-1,
        help="Override max training steps (-1 = use num_train_epochs from config.yaml).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Override training.output_dir from config.yaml.",
    )
    parser.add_argument(
        "--drive-backup-dir",
        type=Path,
        default=None,
        help="Optional Google Drive path to mirror checkpoints, adapter, and metrics.",
    )
    parser.add_argument(
        "--resume-from-checkpoint",
        type=str,
        default=None,
        help="Resume training from 'auto' (latest checkpoint) or an explicit checkpoint path.",
    )
    args = parser.parse_args()

    import torch
    from peft import LoraConfig
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    from trl import SFTTrainer

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    model_id = cfg["model"]["base_model_id"]
    enable_thinking = bool(cfg["model"].get("train_enable_thinking", False))
    output_dir = args.output_dir or Path(cfg["training"]["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)
    resume_ckpt = resolve_checkpoint_path(
        args.resume_from_checkpoint, output_dir, args.drive_backup_dir
    )
    if resume_ckpt is not None:
        print(f"Resuming training from checkpoint: {resume_ckpt}")
    elif args.resume_from_checkpoint:
        print(
            f"No existing checkpoint found for '{args.resume_from_checkpoint}'; "
            "starting fresh training run."
        )

    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    use_bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    compute_dtype = torch.bfloat16 if use_bf16 else torch.float16
    print(f"Device: {gpu_name} | Compute dtype: {compute_dtype} | Model: {model_id}")

    hf_token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    tokenizer = AutoTokenizer.from_pretrained(model_id, token=hf_token)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    train_records = load_jsonl(Path(cfg["dataset"]["train_file"]))
    val_records = load_jsonl(Path(cfg["dataset"]["val_file"]))
    print(f"Loaded {len(train_records)} train and {len(val_records)} val examples.")

    train_ds = build_prompt_completion_dataset(
        train_records, tokenizer, enable_thinking=enable_thinking
    )
    val_ds = build_prompt_completion_dataset(
        val_records, tokenizer, enable_thinking=enable_thinking
    )

    quant_config = None
    if cfg["training"]["use_4bit_qlora"]:
        quant_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=compute_dtype,
        )

    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        quantization_config=quant_config,
        torch_dtype=compute_dtype,
        device_map="auto",
        token=hf_token,
    )
    model.config.use_cache = False

    lora_cfg = cfg["lora"]
    peft_config = LoraConfig(
        r=lora_cfg["r"],
        lora_alpha=lora_cfg["lora_alpha"],
        lora_dropout=lora_cfg["lora_dropout"],
        bias=lora_cfg["bias"],
        target_modules=lora_cfg["target_modules"],
        task_type="CAUSAL_LM",
    )

    sft_config = build_sft_config(cfg, output_dir=output_dir, max_steps=args.max_steps)

    trainer_sig = inspect.signature(SFTTrainer.__init__).parameters
    trainer_kwargs: dict[str, Any] = {
        "model": model,
        "args": sft_config,
        "train_dataset": train_ds,
        "eval_dataset": val_ds,
        "peft_config": peft_config,
    }
    if "processing_class" in trainer_sig:
        trainer_kwargs["processing_class"] = tokenizer
    else:
        trainer_kwargs["tokenizer"] = tokenizer

    trainer = SFTTrainer(**trainer_kwargs)
    if args.drive_backup_dir is not None:
        trainer.add_callback(_build_drive_backup_callback(args.drive_backup_dir))
    trainer.model.print_trainable_parameters()

    start_time = time.time()
    train_result = trainer.train(resume_from_checkpoint=resume_ckpt)
    elapsed_sec = round(time.time() - start_time, 2)

    final_adapter_dir = output_dir / "final_adapter"
    trainer.save_model(str(final_adapter_dir))
    tokenizer.save_pretrained(str(final_adapter_dir))

    metrics = {
        "base_model_id": model_id,
        "gpu_name": gpu_name,
        "compute_dtype": str(compute_dtype),
        "train_examples": len(train_records),
        "val_examples": len(val_records),
        "elapsed_sec": elapsed_sec,
        "resumed_from_checkpoint": resume_ckpt,
        "train_metrics": train_result.metrics,
        "log_history": trainer.state.log_history,
    }
    metrics_path = output_dir / "training_metrics.json"
    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    loss_curve_path = output_dir / "training_loss_curve.png"
    curve_saved = save_loss_curve(trainer.state.log_history, loss_curve_path)
    print(f"\nSaved LoRA adapter to {final_adapter_dir} in {elapsed_sec}s.")

    if args.drive_backup_dir is not None:
        args.drive_backup_dir.mkdir(parents=True, exist_ok=True)
        dest = args.drive_backup_dir / final_adapter_dir.name
        if dest.exists():
            shutil.rmtree(dest)
        shutil.copytree(final_adapter_dir, dest)
        shutil.copy2(metrics_path, args.drive_backup_dir / metrics_path.name)
        if curve_saved and loss_curve_path.exists():
            shutil.copy2(loss_curve_path, args.drive_backup_dir / loss_curve_path.name)
        print(f"Backed up adapter and metrics to {args.drive_backup_dir}")


if __name__ == "__main__":
    main()
