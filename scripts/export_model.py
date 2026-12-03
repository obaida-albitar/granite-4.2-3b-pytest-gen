"""Export fine-tuned Granite 4.2 3B LoRA adapter or merged weights to Hugging Face Hub."""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import torch
import yaml
from huggingface_hub import HfApi
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer


def generate_model_card(
    hub_model_id: str,
    base_model_id: str,
    benchmark_md_path: Path | None = None,
) -> str:
    benchmark_section = (
        benchmark_md_path.read_text(encoding="utf-8").strip()
        if benchmark_md_path and benchmark_md_path.exists()
        else "_Run `scripts/evaluate.py` and re-export to populate benchmark metrics._"
    )
    return f"""---
base_model: {base_model_id}
library_name: peft
license: apache-2.0
tags:
  - granite
  - code
  - pytest
  - unit-testing
  - qlora
  - fine-tuned
language:
  - en
---

# {hub_model_id}

A QLoRA fine-tune of **`{base_model_id}`** specialized in generating runnable, high-coverage Python `pytest` unit test suites directly from source modules (non-thinking mode for low-latency CI/IDE usage).

## Training Summary
- **Base Model:** `{base_model_id}` (Apache 2.0)
- **Method:** 4-bit NF4 QLoRA (`r=16`, `lora_alpha=32`, `target_modules="all-linear"`, completion-only SFT loss)
- **Training Data:** Execution-verified Python `(solution.py, test_solution.py)` pairs curated from `KodCode/KodCode-V1` (100% passing `pytest` + >=85% line coverage).

## Evaluation Results
{benchmark_section}

## Quick Usage
```python
import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

base_id = "{base_model_id}"
adapter_id = "{hub_model_id}"

tokenizer = AutoTokenizer.from_pretrained(adapter_id)
base_model = AutoModelForCausalLM.from_pretrained(
    base_id, torch_dtype=torch.bfloat16, device_map="auto"
)
model = PeftModel.from_pretrained(base_model, adapter_id)
```
"""


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Push LoRA adapter (and optionally merged 16-bit weights) to Hugging Face Hub."
    )
    parser.add_argument("--config", type=Path, default=Path("config.yaml"))
    parser.add_argument(
        "--adapter-dir",
        type=Path,
        default=Path("outputs/granite-4.2-3b-pytest-lora/final_adapter"),
    )
    parser.add_argument(
        "--hub-repo",
        type=str,
        default=None,
        help="Hugging Face repo ID (e.g. username/granite-4.2-3b-pytest-gen).",
    )
    parser.add_argument(
        "--merge-local-dir",
        type=Path,
        default=None,
        help="Optional local directory to save merged 16-bit weights (ready for GGUF conversion).",
    )
    parser.add_argument(
        "--push",
        action="store_true",
        help="Upload adapter (or merged weights if --merge-local-dir is set) to Hugging Face Hub.",
    )
    parser.add_argument(
        "--benchmark-md",
        type=Path,
        default=Path("results/benchmark_summary.md"),
    )
    args = parser.parse_args()

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    base_model_id = cfg["model"]["base_model_id"]
    hub_repo = args.hub_repo or cfg["model"]["hub_model_id"]
    hf_token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")

    if not args.adapter_dir.exists():
        raise FileNotFoundError(f"Adapter directory not found: {args.adapter_dir}")

    card_text = generate_model_card(hub_repo, base_model_id, args.benchmark_md)
    (args.adapter_dir / "README.md").write_text(card_text, encoding="utf-8")
    print(f"Wrote Model Card to {args.adapter_dir / 'README.md'}")

    upload_dir = args.adapter_dir

    if args.merge_local_dir is not None:
        print(f"Merging LoRA adapter into 16-bit base model -> {args.merge_local_dir}")
        args.merge_local_dir.mkdir(parents=True, exist_ok=True)
        tokenizer = AutoTokenizer.from_pretrained(str(args.adapter_dir), token=hf_token)
        base_model = AutoModelForCausalLM.from_pretrained(
            base_model_id,
            torch_dtype=torch.bfloat16,
            device_map="auto",
            token=hf_token,
        )
        merged = PeftModel.from_pretrained(base_model, str(args.adapter_dir))
        merged = merged.merge_and_unload()
        merged.save_pretrained(str(args.merge_local_dir), safe_serialization=True)
        tokenizer.save_pretrained(str(args.merge_local_dir))
        (args.merge_local_dir / "README.md").write_text(card_text, encoding="utf-8")
        upload_dir = args.merge_local_dir
        print("Merge complete! You can now convert this folder to GGUF with llama.cpp.")

    if args.push:
        if "<your-hf-username>" in hub_repo:
            raise ValueError(
                "Please set your real Hugging Face username in config.yaml or pass --hub-repo."
            )
        api = HfApi(token=hf_token)
        api.create_repo(repo_id=hub_repo, exist_ok=True, repo_type="model")
        api.upload_folder(
            folder_path=str(upload_dir),
            repo_id=hub_repo,
            commit_message="Upload fine-tuned Granite 4.2 3B pytest generator",
        )
        print(f"Uploaded {upload_dir} -> https://huggingface.co/{hub_repo}")


if __name__ == "__main__":
    main()
