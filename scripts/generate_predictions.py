"""Batched GPU inference script for base and fine-tuned Granite 4.2 3B models.

Generates pytest predictions on the held-out `test.jsonl` split and records
per-example latency and generated token counts for benchmarking.
"""

from __future__ import annotations

import argparse
import json
import math
import numbers
import os
import time
from pathlib import Path
from typing import Any

import yaml
from tqdm import tqdm

from scripts.prompts import apply_granite_chat_template, build_messages


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def load_completed_ids(output_path: Path) -> set[str]:
    """Return IDs already written cleanly to an existing prediction JSONL file."""
    if not output_path.exists():
        return set()

    completed: set[str] = set()
    with output_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            stripped = line.strip()
            if not stripped:
                continue
            try:
                row = json.loads(stripped)
            except json.JSONDecodeError:
                continue
            if isinstance(row, dict) and row.get("id") is not None:
                completed.add(str(row["id"]))
    return completed


def filter_remaining_records(
    records: list[dict[str, Any]], completed_ids: set[str]
) -> list[dict[str, Any]]:
    """Filter out records whose `id` is already present in `completed_ids`."""
    return [rec for rec in records if str(rec.get("id", "")) not in completed_ids]


def append_jsonl(output_path: Path, rows: list[dict[str, Any]]) -> None:
    """Append a batch of prediction records to `output_path` and flush immediately."""
    if not rows:
        return
    output_path.parent.mkdir(parents=True, exist_ok=True)
    needs_newline = False
    if output_path.exists() and output_path.stat().st_size > 0:
        with output_path.open("rb") as rfh:
            rfh.seek(-1, os.SEEK_END)
            needs_newline = rfh.read(1) != b"\n"
    with output_path.open("a", encoding="utf-8") as fh:
        if needs_newline:
            fh.write("\n")
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
        fh.flush()


def _sanitize_existing_jsonl(output_path: Path) -> None:
    """Drop any torn/corrupt lines and ensure trailing newline before resuming."""
    if not output_path.exists():
        return
    raw_text = output_path.read_text(encoding="utf-8")
    if not raw_text:
        return

    valid_rows: list[dict[str, Any]] = []
    had_corrupt_or_blank = False
    for line in raw_text.splitlines():
        stripped = line.strip()
        if not stripped:
            had_corrupt_or_blank = True
            continue
        try:
            row = json.loads(stripped)
        except json.JSONDecodeError:
            had_corrupt_or_blank = True
            continue
        if isinstance(row, dict):
            valid_rows.append(row)
        else:
            had_corrupt_or_blank = True

    if had_corrupt_or_blank or not raw_text.endswith("\n"):
        with output_path.open("w", encoding="utf-8") as fh:
            for row in valid_rows:
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")
            fh.flush()


def build_generation_kwargs(
    model: Any,
    tokenizer: Any,
    max_new_tokens: int,
    repetition_penalty: float = 1.0,
) -> dict[str, Any]:
    """Build `model.generate` kwargs with merged EOS IDs and optional repetition penalty."""
    penalty = float(repetition_penalty)
    if not math.isfinite(penalty) or penalty <= 0:
        raise ValueError(f"repetition_penalty must be > 0, got {repetition_penalty}")

    kwargs: dict[str, Any] = {
        "max_new_tokens": int(max_new_tokens),
        "do_sample": False,
        "pad_token_id": getattr(tokenizer, "pad_token_id", None),
    }
    if penalty != 1.0:
        kwargs["repetition_penalty"] = penalty

    model_eos = getattr(getattr(model, "generation_config", None), "eos_token_id", None)
    tok_eos = getattr(tokenizer, "eos_token_id", None)

    merged_eos: list[int] = []
    seen_eos: set[int] = set()
    for source in (model_eos, tok_eos):
        if source is None or isinstance(source, bool):
            continue
        if isinstance(source, numbers.Integral):
            items: list[Any] = [int(source)]
        elif getattr(source, "ndim", None) == 0 and callable(getattr(source, "item", None)):
            scalar = source.item()
            items = [] if scalar is None or isinstance(scalar, bool) else [int(scalar)]
        else:
            try:
                items = list(source)
            except TypeError:
                if callable(getattr(source, "item", None)):
                    scalar = source.item()
                    items = [] if scalar is None or isinstance(scalar, bool) else [int(scalar)]
                else:
                    items = [int(source)]
        for tok_id in items:
            if tok_id is None or isinstance(tok_id, bool):
                continue
            if callable(getattr(tok_id, "item", None)) and getattr(tok_id, "ndim", 0) == 0:
                scalar_item = tok_id.item()
                if scalar_item is None or isinstance(scalar_item, bool):
                    continue
                int_id = int(scalar_item)
            else:
                int_id = int(tok_id)
            if int_id not in seen_eos:
                seen_eos.add(int_id)
                merged_eos.append(int_id)

    if len(merged_eos) == 1:
        kwargs["eos_token_id"] = merged_eos[0]
    elif len(merged_eos) > 1:
        kwargs["eos_token_id"] = merged_eos

    return kwargs


def decode_generated_tokens(
    tokenizer: Any,
    gen_tokens: Any,
    enable_thinking: bool = False,
) -> str:
    """Decode generated token IDs while preserving `<think>` / `</think>` delimiters."""
    _ = enable_thinking
    try:
        text = tokenizer.decode(gen_tokens, skip_special_tokens=False)
    except TypeError:
        text = tokenizer.decode(gen_tokens)

    special_tokens = getattr(tokenizer, "all_special_tokens", []) or []
    non_thinking_specials = sorted(
        (
            tok
            for tok in special_tokens
            if isinstance(tok, str) and tok and tok.lower() not in {"<think>", "</think>"}
        ),
        key=len,
        reverse=True,
    )
    for tok in non_thinking_specials:
        text = text.replace(tok, "")
    return text


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate pytest predictions on test.jsonl using base or LoRA Granite 4.2 3B."
    )
    parser.add_argument("--config", type=Path, default=Path("config.yaml"))
    parser.add_argument(
        "--adapter-dir",
        type=Path,
        default=None,
        help="Path to fine-tuned LoRA adapter directory (omit to evaluate base model).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="Output JSONL path (e.g. results/base_zeroshot.jsonl).",
    )
    parser.add_argument(
        "--few-shot",
        action="store_true",
        help="Include one high-quality few-shot pytest example in the prompt.",
    )
    parser.add_argument(
        "--enable-thinking",
        action="store_true",
        help="Enable Granite 4.2 native <think> reasoning mode during generation.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=None,
        help="Override generation.batch_size from config.yaml.",
    )
    parser.add_argument(
        "--max-new-tokens",
        type=int,
        default=None,
        help="Override generation.max_new_tokens from config.yaml.",
    )
    parser.add_argument(
        "--repetition-penalty",
        type=float,
        default=None,
        help="Override generation.repetition_penalty from config.yaml.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Evaluate only the first N test examples (useful for quick smoke tests).",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Skip IDs already present in --output and append remaining batches incrementally.",
    )
    args = parser.parse_args()

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    model_id = cfg["model"]["base_model_id"]
    gen_cfg = cfg["generation"]
    batch_size = args.batch_size if args.batch_size is not None else gen_cfg["batch_size"]
    max_new_tokens = (
        args.max_new_tokens
        if args.max_new_tokens is not None
        else gen_cfg["max_new_tokens"]
    )
    if args.enable_thinking and args.max_new_tokens is None:
        # Allow headroom for thinking tokens plus the pytest code
        max_new_tokens = max(max_new_tokens, 2048)
    repetition_penalty = (
        args.repetition_penalty
        if args.repetition_penalty is not None
        else float(gen_cfg.get("repetition_penalty", 1.0))
    )
    if not math.isfinite(repetition_penalty) or repetition_penalty <= 0:
        raise ValueError(
            f"repetition_penalty must be > 0, got {repetition_penalty}"
        )

    test_records = load_jsonl(Path(cfg["dataset"]["test_file"]))
    if args.limit is not None:
        test_records = test_records[: args.limit]

    if args.resume:
        _sanitize_existing_jsonl(args.output)
        completed_ids = load_completed_ids(args.output)
        remaining_records = filter_remaining_records(test_records, completed_ids)
        if completed_ids:
            print(
                f"Resuming {args.output}: {len(completed_ids)} completed, "
                f"{len(remaining_records)} remaining."
            )
        if not remaining_records:
            print(f"All {len(test_records)} predictions already present in {args.output}.")
            return
    else:
        remaining_records = test_records
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text("", encoding="utf-8")

    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    use_bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    compute_dtype = torch.bfloat16 if use_bf16 else torch.float16
    hf_token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")

    print(
        f"Loading {model_id} | adapter={args.adapter_dir} | "
        f"few_shot={args.few_shot} | thinking={args.enable_thinking} | "
        f"repetition_penalty={repetition_penalty}"
    )

    tokenizer_source = str(args.adapter_dir) if args.adapter_dir else model_id
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_source, token=hf_token)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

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
    if args.adapter_dir is not None:
        model = PeftModel.from_pretrained(model, str(args.adapter_dir))
    model.eval()

    prompts: list[str] = []
    for rec in remaining_records:
        messages = build_messages(
            solution_code=rec["solution"],
            reference_test=None,
            target_symbols=rec.get("target_symbols"),
            problem_summary=rec.get("problem_summary"),
            few_shot=args.few_shot,
        )
        prompts.append(
            apply_granite_chat_template(
                tokenizer,
                messages,
                add_generation_prompt=True,
                enable_thinking=args.enable_thinking,
            )
        )

    gen_kwargs = build_generation_kwargs(
        model=model,
        tokenizer=tokenizer,
        max_new_tokens=max_new_tokens,
        repetition_penalty=repetition_penalty,
    )
    total_written = 0

    with torch.inference_mode():
        for start in tqdm(
            range(0, len(remaining_records), batch_size), desc="Generating tests"
        ):
            batch_records = remaining_records[start : start + batch_size]
            batch_prompts = prompts[start : start + batch_size]

            encoded = tokenizer(
                batch_prompts,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=cfg["model"]["max_seq_length"],
            ).to(model.device)
            input_len = encoded["input_ids"].shape[1]

            t0 = time.perf_counter()
            output_ids = model.generate(**encoded, **gen_kwargs)
            batch_elapsed = time.perf_counter() - t0
            per_item_latency = round(batch_elapsed / len(batch_records), 3)

            batch_rows: list[dict[str, Any]] = []
            for idx, rec in enumerate(batch_records):
                gen_tokens = output_ids[idx][input_len:]
                text = decode_generated_tokens(
                    tokenizer, gen_tokens, enable_thinking=args.enable_thinking
                )
                non_pad = int((gen_tokens != tokenizer.pad_token_id).sum().item())
                batch_rows.append(
                    {
                        "id": rec["id"],
                        "subset": rec.get("subset", "unknown"),
                        "solution": rec["solution"],
                        "reference_test": rec.get("reference_test", ""),
                        "prediction": text,
                        "latency_sec": per_item_latency,
                        "generated_tokens": non_pad,
                    }
                )

            append_jsonl(args.output, batch_rows)
            total_written += len(batch_rows)

    print(f"Wrote {total_written} new predictions to {args.output}")


if __name__ == "__main__":
    main()
