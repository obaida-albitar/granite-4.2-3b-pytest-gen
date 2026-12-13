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
import tempfile
import time
from pathlib import Path
from typing import Any

import yaml
from tqdm import tqdm

from scripts.prompts import apply_granite_chat_template, build_messages, load_dotenv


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
    """Drop torn/corrupt lines, deduplicate IDs atomically, and ensure trailing newline."""
    if not output_path.exists():
        return
    raw_text = output_path.read_text(encoding="utf-8")
    if not raw_text:
        return

    valid_rows: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    needs_rewrite = False
    for line in raw_text.splitlines():
        stripped = line.strip()
        if not stripped:
            needs_rewrite = True
            continue
        try:
            row = json.loads(stripped)
        except json.JSONDecodeError:
            needs_rewrite = True
            continue
        if not isinstance(row, dict):
            needs_rewrite = True
            continue
        row_id = row.get("id")
        if row_id is not None:
            id_key = str(row_id)
            if id_key in seen_ids:
                needs_rewrite = True
                continue
            seen_ids.add(id_key)
        valid_rows.append(row)

    if needs_rewrite or not raw_text.endswith("\n"):
        output_path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp_name = tempfile.mkstemp(
            dir=output_path.parent,
            prefix=f".{output_path.name}.",
            suffix=".tmp",
        )
        tmp_path = Path(tmp_name)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                for row in valid_rows:
                    fh.write(json.dumps(row, ensure_ascii=False) + "\n")
                fh.flush()
                os.fsync(fh.fileno())
            os.replace(tmp_path, output_path)
        except BaseException:
            tmp_path.unlink(missing_ok=True)
            raise


def _normalize_token_ids(source: Any) -> list[int]:
    """Normalize an int, 0-d scalar/tensor, or iterable of token IDs into `list[int]`."""
    if source is None or isinstance(source, bool):
        return []
    if isinstance(source, numbers.Integral):
        return [int(source)]
    if getattr(source, "ndim", None) == 0 and callable(getattr(source, "item", None)):
        scalar = source.item()
        return [] if scalar is None or isinstance(scalar, bool) else [int(scalar)]
    try:
        items = list(source)
    except TypeError:
        if callable(getattr(source, "item", None)):
            scalar = source.item()
            items = [] if scalar is None or isinstance(scalar, bool) else [int(scalar)]
        else:
            items = [int(source)]

    result: list[int] = []
    for tok_id in items:
        if tok_id is None or isinstance(tok_id, bool):
            continue
        if callable(getattr(tok_id, "item", None)) and getattr(tok_id, "ndim", 0) == 0:
            scalar_item = tok_id.item()
            if scalar_item is None or isinstance(scalar_item, bool):
                continue
            result.append(int(scalar_item))
        else:
            result.append(int(tok_id))
    return result


def build_inference_messages(
    rec: dict[str, Any],
    few_shot: bool = False,
    max_problem_summary_chars: int = 300,
) -> list[dict[str, str]]:
    """Build chat messages for inference, reusing zero-shot `rec['messages']` when valid."""
    raw_messages = rec.get("messages")
    if (
        not few_shot
        and isinstance(raw_messages, list)
        and raw_messages
        and all(
            isinstance(m, dict)
            and isinstance(m.get("role"), str)
            and isinstance(m.get("content"), str)
            for m in raw_messages
        )
    ):
        last_role = raw_messages[-1]["role"]
        if last_role == "assistant" and len(raw_messages) >= 2:
            return [
                {"role": m["role"], "content": m["content"]}
                for m in raw_messages[:-1]
            ]
        if last_role == "user":
            return [
                {"role": m["role"], "content": m["content"]}
                for m in raw_messages
            ]

    return build_messages(
        solution_code=rec["solution"],
        reference_test=None,
        target_symbols=rec.get("target_symbols"),
        problem_summary=rec.get("problem_summary"),
        few_shot=few_shot,
        max_problem_summary_chars=max_problem_summary_chars,
    )


def build_generation_kwargs(
    model: Any,
    tokenizer: Any,
    max_new_tokens: int,
    repetition_penalty: float = 1.0,
    temperature: float = 0.0,
) -> dict[str, Any]:
    """Build `model.generate` kwargs with merged EOS IDs, temperature, and repetition penalty."""
    penalty = float(repetition_penalty)
    if not math.isfinite(penalty) or penalty <= 0:
        raise ValueError(f"repetition_penalty must be > 0, got {repetition_penalty}")

    temp = float(temperature)
    if not math.isfinite(temp) or temp < 0.0:
        raise ValueError(f"temperature must be >= 0, got {temperature}")

    kwargs: dict[str, Any] = {
        "max_new_tokens": int(max_new_tokens),
        "do_sample": temp > 0.0,
        "pad_token_id": getattr(tokenizer, "pad_token_id", None),
    }
    if temp > 0.0:
        kwargs["temperature"] = temp
    if penalty != 1.0:
        kwargs["repetition_penalty"] = penalty

    model_eos = getattr(getattr(model, "generation_config", None), "eos_token_id", None)
    tok_eos = getattr(tokenizer, "eos_token_id", None)

    merged_eos: list[int] = []
    seen_eos: set[int] = set()
    for source in (model_eos, tok_eos):
        for int_id in _normalize_token_ids(source):
            if int_id not in seen_eos:
                seen_eos.add(int_id)
                merged_eos.append(int_id)

    if len(merged_eos) == 1:
        kwargs["eos_token_id"] = merged_eos[0]
    elif len(merged_eos) > 1:
        kwargs["eos_token_id"] = merged_eos

    return kwargs


def count_generated_tokens(
    gen_tokens: Any,
    eos_token_ids: int | list[int] | None,
    pad_token_id: int | None,
) -> int:
    """Count generated tokens up to and including the first EOS token ID."""
    if hasattr(gen_tokens, "tolist"):
        raw_tokens = gen_tokens.tolist()
    else:
        raw_tokens = list(gen_tokens)
    if isinstance(raw_tokens, numbers.Integral):
        tokens = [int(raw_tokens)]
    else:
        tokens = [
            int(tok.item()) if callable(getattr(tok, "item", None)) else int(tok)
            for tok in raw_tokens
        ]

    eos_set = set(_normalize_token_ids(eos_token_ids))
    for idx, tok in enumerate(tokens):
        if tok in eos_set:
            return idx + 1

    if pad_token_id is not None:
        pad_id = int(pad_token_id)
        return sum(1 for tok in tokens if tok != pad_id)
    return len(tokens)


def decode_generated_tokens(
    tokenizer: Any,
    gen_tokens: Any,
    enable_thinking: bool = False,
) -> str:
    """Decode generated token IDs while preserving `<think>` / `</think>` delimiters."""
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

    if enable_thinking and not text.lstrip().lower().startswith("<think>"):
        text = "<think>\n" + text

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
        "--temperature",
        type=float,
        default=None,
        help="Override generation.temperature from config.yaml.",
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

    load_dotenv()

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    seed = int(cfg.get("project", {}).get("seed", 42))
    model_id = cfg["model"]["base_model_id"]
    ds_cfg = cfg.get("dataset", {})
    max_problem_summary_chars = int(ds_cfg.get("max_problem_summary_chars", 300))
    gen_cfg = cfg["generation"]
    batch_size = args.batch_size if args.batch_size is not None else int(gen_cfg["batch_size"])
    max_new_tokens = (
        args.max_new_tokens
        if args.max_new_tokens is not None
        else int(gen_cfg["max_new_tokens"])
    )
    thinking_max_new_tokens = int(gen_cfg.get("thinking_max_new_tokens", 2048))
    if args.enable_thinking and args.max_new_tokens is None:
        # Allow headroom for thinking tokens plus the pytest code
        max_new_tokens = max(max_new_tokens, thinking_max_new_tokens)
    repetition_penalty = (
        args.repetition_penalty
        if args.repetition_penalty is not None
        else float(gen_cfg.get("repetition_penalty", 1.0))
    )
    if not math.isfinite(repetition_penalty) or repetition_penalty <= 0:
        raise ValueError(
            f"repetition_penalty must be > 0, got {repetition_penalty}"
        )
    temperature = (
        args.temperature
        if args.temperature is not None
        else float(gen_cfg.get("temperature", 0.0))
    )
    if not math.isfinite(temperature) or temperature < 0.0:
        raise ValueError(f"temperature must be >= 0, got {temperature}")
    load_in_4bit = bool(gen_cfg.get("load_in_4bit", True))

    test_records = load_jsonl(Path(ds_cfg["test_file"]))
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

    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, set_seed

    set_seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    use_bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    compute_dtype = torch.bfloat16 if use_bf16 else torch.float16
    hf_token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")

    print(
        f"Loading {model_id} | adapter={args.adapter_dir} | "
        f"few_shot={args.few_shot} | thinking={args.enable_thinking} | "
        f"temperature={temperature} | repetition_penalty={repetition_penalty} | "
        f"load_in_4bit={load_in_4bit}"
    )

    tokenizer_source = str(args.adapter_dir) if args.adapter_dir else model_id
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_source, token=hf_token)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"
    tokenizer.truncation_side = "left"

    model_kwargs: dict[str, Any] = {
        "torch_dtype": compute_dtype,
        "device_map": "auto",
        "token": hf_token,
    }
    if load_in_4bit:
        model_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=compute_dtype,
        )
    model = AutoModelForCausalLM.from_pretrained(model_id, **model_kwargs)
    if args.adapter_dir is not None:
        model = PeftModel.from_pretrained(model, str(args.adapter_dir))
    model.eval()

    prompts: list[str] = []
    for rec in remaining_records:
        messages = build_inference_messages(
            rec,
            few_shot=args.few_shot,
            max_problem_summary_chars=max_problem_summary_chars,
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
        temperature=temperature,
    )
    total_written = 0

    if not args.resume:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text("", encoding="utf-8")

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
                gen_token_count = count_generated_tokens(
                    gen_tokens,
                    eos_token_ids=gen_kwargs.get("eos_token_id"),
                    pad_token_id=getattr(tokenizer, "pad_token_id", None),
                )
                batch_rows.append(
                    {
                        "id": rec["id"],
                        "subset": rec.get("subset", "unknown"),
                        "solution": rec["solution"],
                        "reference_test": rec.get("reference_test", ""),
                        "prediction": text,
                        "latency_sec": per_item_latency,
                        "batch_latency_sec": round(batch_elapsed, 3),
                        "batch_size": len(batch_records),
                        "generated_tokens": gen_token_count,
                        "enable_thinking": bool(args.enable_thinking),
                    }
                )

            append_jsonl(args.output, batch_rows)
            total_written += len(batch_rows)

    print(f"Wrote {total_written} new predictions to {args.output}")


if __name__ == "__main__":
    main()
