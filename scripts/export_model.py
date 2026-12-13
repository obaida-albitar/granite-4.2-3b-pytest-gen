"""Export fine-tuned Granite 4.2 3B LoRA adapter or merged weights to Hugging Face Hub."""

from __future__ import annotations

import argparse
import os
import re
from pathlib import Path
from typing import Any

import yaml

from scripts.prompts import load_dotenv


def _format_benchmark_section(benchmark_md_path: Path | None) -> str:
    """Load benchmark markdown without nested H1/H2 headings."""
    if not benchmark_md_path or not benchmark_md_path.exists():
        return "_Run `scripts/evaluate.py` and re-export to populate benchmark metrics._"

    lines = benchmark_md_path.read_text(encoding="utf-8").strip().splitlines()
    # Drop leading H1 heading(s) and blank lines immediately following them
    idx = 0
    while idx < len(lines) and (
        not lines[idx].strip() or re.match(r"^#\s+", lines[idx])
    ):
        idx += 1
    body_lines = lines[idx:]

    demoted: list[str] = []
    for line in body_lines:
        if re.match(r"^#\s+", line):
            demoted.append(re.sub(r"^#\s+", "### ", line, count=1))
        elif re.match(r"^##\s+", line):
            demoted.append(re.sub(r"^##\s+", "### ", line, count=1))
        else:
            demoted.append(line)

    cleaned = "\n".join(demoted).strip()
    return (
        cleaned
        if cleaned
        else "_Run `scripts/evaluate.py` and re-export to populate benchmark metrics._"
    )


def generate_model_card(
    hub_model_id: str,
    base_model_id: str,
    benchmark_md_path: Path | None = None,
    *,
    merged: bool = False,
    cfg: dict[str, Any] | None = None,
) -> str:
    cfg = cfg or {}
    model_cfg = cfg.get("model", {})
    lora_cfg = cfg.get("lora", {})
    ds_cfg = cfg.get("dataset", {})
    tr_cfg = cfg.get("training", {})
    gen_cfg = cfg.get("generation", {})

    r_val = lora_cfg.get("r", 16)
    alpha_val = lora_cfg.get("lora_alpha", 32)
    target_modules = lora_cfg.get("target_modules", "all-linear")
    source_dataset = ds_cfg.get("source_dataset", "KodCode/KodCode-V1")
    min_cov_raw = float(ds_cfg.get("min_line_coverage", 85.0))
    min_cov_str = str(int(min_cov_raw)) if min_cov_raw.is_integer() else f"{min_cov_raw:g}"
    quant_type = str(tr_cfg.get("bnb_4bit_quant_type", "nf4")).upper()
    use_4bit = bool(tr_cfg.get("use_4bit_qlora", True))
    train_thinking = bool(model_cfg.get("train_enable_thinking", False))
    max_new_tokens = int(gen_cfg.get("max_new_tokens", 1024))

    method_label = f"4-bit {quant_type} QLoRA" if use_4bit else "LoRA"
    mode_label = (
        "thinking mode"
        if train_thinking
        else "non-thinking mode for low-latency CI/IDE usage"
    )
    library_name = "transformers" if merged else "peft"
    artifact_desc = (
        f"A merged 16-bit QLoRA fine-tune of **`{base_model_id}`**"
        if merged
        else f"A QLoRA fine-tune of **`{base_model_id}`**"
    )

    benchmark_section = _format_benchmark_section(benchmark_md_path)

    if merged:
        usage_block = f"""```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

model_id = "{hub_model_id}"

tokenizer = AutoTokenizer.from_pretrained(model_id)
model = AutoModelForCausalLM.from_pretrained(
    model_id, torch_dtype=torch.bfloat16, device_map="auto"
)
model.eval()

messages = [
    {{"role": "user", "content": "Write a pytest suite for `def add(a: int, b: int) -> int: return a + b`"}}
]
prompt = tokenizer.apply_chat_template(
    messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
)
inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
outputs = model.generate(**inputs, max_new_tokens={max_new_tokens}, do_sample=False)
print(tokenizer.decode(outputs[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True))
```"""
    else:
        usage_block = f"""```python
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
model.eval()

messages = [
    {{"role": "user", "content": "Write a pytest suite for `def add(a: int, b: int) -> int: return a + b`"}}
]
prompt = tokenizer.apply_chat_template(
    messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
)
inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
outputs = model.generate(**inputs, max_new_tokens={max_new_tokens}, do_sample=False)
print(tokenizer.decode(outputs[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True))
```"""

    return f"""---
base_model: {base_model_id}
library_name: {library_name}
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

{artifact_desc} specialized in generating runnable, high-coverage Python `pytest` unit test suites directly from source modules ({mode_label}).

## Training Summary
- **Base Model:** `{base_model_id}` (Apache 2.0)
- **Method:** {method_label} (`r={r_val}`, `lora_alpha={alpha_val}`, `target_modules="{target_modules}"`, completion-only SFT loss)
- **Training Data:** Execution-verified Python `(solution.py, test_solution.py)` pairs curated from `{source_dataset}` (100% passing `pytest` + >={min_cov_str}% line coverage).

## Evaluation Results
{benchmark_section}

## Quick Usage
{usage_block}
"""


def _resolve_torch_dtype(torch_mod: Any, dtype_name: str) -> Any:
    mapping = {
        "bfloat16": torch_mod.bfloat16,
        "bf16": torch_mod.bfloat16,
        "float16": torch_mod.float16,
        "fp16": torch_mod.float16,
        "float32": torch_mod.float32,
        "fp32": torch_mod.float32,
    }
    key = dtype_name.strip().lower()
    if key not in mapping:
        raise ValueError(f"Unsupported export.merge_dtype: {dtype_name!r}")
    return mapping[key]


def main() -> None:
    load_dotenv()

    parser = argparse.ArgumentParser(
        description="Push LoRA adapter (and optionally merged 16-bit weights) to Hugging Face Hub."
    )
    parser.add_argument("--config", type=Path, default=Path("config.yaml"))
    parser.add_argument(
        "--adapter-dir",
        type=Path,
        default=None,
        help="Path to fine-tuned LoRA adapter directory (defaults to export.adapter_dir in config.yaml).",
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
        default=None,
        help="Path to benchmark summary Markdown (defaults to export.benchmark_md in config.yaml).",
    )
    args = parser.parse_args()

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    export_cfg = cfg.get("export", {})
    base_model_id = cfg["model"]["base_model_id"]
    hub_repo = args.hub_repo or cfg["model"]["hub_model_id"]
    adapter_dir = (
        args.adapter_dir
        if args.adapter_dir is not None
        else Path(
            export_cfg.get(
                "adapter_dir", "outputs/granite-4.2-3b-pytest-lora/final_adapter"
            )
        )
    )
    benchmark_md = (
        args.benchmark_md
        if args.benchmark_md is not None
        else Path(export_cfg.get("benchmark_md", "results/benchmark_summary.md"))
    )
    hub_private = bool(export_cfg.get("hub_private", False))
    merge_dtype_name = str(export_cfg.get("merge_dtype", "bfloat16"))
    ignore_patterns = list(export_cfg.get("ignore_patterns", ["training_args.bin"]))
    hf_token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")

    if not adapter_dir.exists():
        raise FileNotFoundError(f"Adapter directory not found: {adapter_dir}")

    adapter_card_text = generate_model_card(
        hub_repo, base_model_id, benchmark_md, merged=False, cfg=cfg
    )
    (adapter_dir / "README.md").write_text(adapter_card_text, encoding="utf-8")
    print(f"Wrote Model Card to {adapter_dir / 'README.md'}")

    upload_dir = adapter_dir

    if args.merge_local_dir is not None:
        import torch
        from peft import PeftModel
        from transformers import AutoModelForCausalLM, AutoTokenizer

        merge_dtype = _resolve_torch_dtype(torch, merge_dtype_name)
        print(f"Merging LoRA adapter into {merge_dtype_name} base model -> {args.merge_local_dir}")
        args.merge_local_dir.mkdir(parents=True, exist_ok=True)
        tokenizer = AutoTokenizer.from_pretrained(str(adapter_dir), token=hf_token)
        # Load without device_map="auto" so merge_and_unload() never hits offloaded weights
        base_model = AutoModelForCausalLM.from_pretrained(
            base_model_id,
            torch_dtype=merge_dtype,
            device_map=None,
            token=hf_token,
        )
        merged = PeftModel.from_pretrained(base_model, str(adapter_dir))
        merged = merged.merge_and_unload()
        merged.save_pretrained(str(args.merge_local_dir), safe_serialization=True)
        tokenizer.save_pretrained(str(args.merge_local_dir))
        merged_card_text = generate_model_card(
            hub_repo, base_model_id, benchmark_md, merged=True, cfg=cfg
        )
        (args.merge_local_dir / "README.md").write_text(
            merged_card_text, encoding="utf-8"
        )
        upload_dir = args.merge_local_dir
        print("Merge complete! You can now convert this folder to GGUF with llama.cpp.")

    if args.push:
        if "<your-hf-username>" in hub_repo:
            raise ValueError(
                "Please set your real Hugging Face username in config.yaml or pass --hub-repo."
            )
        from huggingface_hub import HfApi

        api = HfApi(token=hf_token)
        api.create_repo(
            repo_id=hub_repo,
            exist_ok=True,
            private=hub_private,
            repo_type="model",
        )
        api.upload_folder(
            folder_path=str(upload_dir),
            repo_id=hub_repo,
            commit_message="Upload fine-tuned Granite 4.2 3B pytest generator",
            ignore_patterns=ignore_patterns,
        )
        print(f"Uploaded {upload_dir} -> https://huggingface.co/{hub_repo}")


if __name__ == "__main__":
    main()
