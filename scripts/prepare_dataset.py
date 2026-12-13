"""Curate and execution-verify a Python pytest dataset from KodCode/KodCode-V1.

Streams candidate (solution, test) pairs from Hugging Face, filters out non-stdlib
or unsafe code, runs real `pytest` + `coverage` in a sandboxed temp directory,
deduplicates by AST hash, and writes stratified train/val/test JSONL splits.
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import multiprocessing
import os
import random
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import yaml
from tqdm import tqdm

from scripts.prompts import (
    SYSTEM_PROMPT,
    build_messages,
    extract_top_level_symbols,
    load_dotenv,
    normalize_problem_summary,
)
from scripts.sandbox_runner import (
    analyze_test_code,
    is_safe_stdlib_code,
    run_pytest_evaluation,
)


def ast_fingerprint(source_code: str) -> str:
    """Return a normalized SHA-256 fingerprint of a Python module's AST."""
    tree = ast.parse(source_code)
    normalized = ast.dump(tree, include_attributes=False)
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


def load_config(config_path: Path) -> dict[str, Any]:
    with config_path.open("r", encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def stratified_split(
    records: list[dict[str, Any]],
    train_size: int,
    val_size: int,
    test_size: int,
    seed: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    """Stratify records by `subset` into non-overlapping train/val/test splits."""
    if train_size < 0 or val_size < 0 or test_size < 0:
        raise ValueError("Split sizes must be non-negative.")

    total_needed = train_size + val_size + test_size
    if total_needed == 0:
        return [], [], []

    rng = random.Random(seed)
    by_subset: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for rec in records:
        by_subset[rec.get("subset", "unknown")].append(rec)

    if len(records) < total_needed:
        raise RuntimeError(
            f"Only collected {len(records)} verified records, but need {total_needed}."
        )

    train_split: list[dict[str, Any]] = []
    val_split: list[dict[str, Any]] = []
    test_split: list[dict[str, Any]] = []

    val_ratio = val_size / total_needed
    test_ratio = test_size / total_needed

    leftovers: list[dict[str, Any]] = []
    for subset_name in sorted(by_subset):
        bucket = by_subset[subset_name]
        rng.shuffle(bucket)
        n = len(bucket)
        n_test = int(round(n * test_ratio))
        n_val = int(round(n * val_ratio))
        test_split.extend(bucket[:n_test])
        val_split.extend(bucket[n_test : n_test + n_val])
        leftovers.extend(bucket[n_test + n_val :])

    rng.shuffle(test_split)
    rng.shuffle(val_split)
    rng.shuffle(leftovers)

    # Top up or trim val/test to exact requested sizes without overlap
    while len(test_split) > test_size:
        leftovers.append(test_split.pop())
    while len(val_split) > val_size:
        leftovers.append(val_split.pop())
    while len(test_split) < test_size:
        test_split.append(leftovers.pop())
    while len(val_split) < val_size:
        val_split.append(leftovers.pop())

    rng.shuffle(leftovers)
    train_split = leftovers[:train_size]
    return train_split, val_split, test_split


def write_jsonl(path: Path, records: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for rec in records:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")


def append_jsonl(path: Path, record: dict[str, Any]) -> None:
    """Append a single JSON record to `path` and flush immediately."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(record, ensure_ascii=False) + "\n")
        fh.flush()


def load_verified_cache(cache_path: Path) -> tuple[list[dict[str, Any]], set[str]]:
    """Load previously verified records from disk cache, deduplicated by AST hash."""
    if not cache_path.exists():
        return [], set()

    records: list[dict[str, Any]] = []
    seen_hashes: set[str] = set()
    with cache_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            if not isinstance(rec, dict) or not isinstance(rec.get("solution"), str):
                continue
            try:
                fp = ast_fingerprint(rec["solution"])
            except SyntaxError:
                continue
            if fp in seen_hashes:
                continue
            seen_hashes.add(fp)
            records.append(rec)

    return records, seen_hashes


def compute_curation_config_hash(cfg: dict[str, Any]) -> str:
    """Return a deterministic SHA-256 hash of curation-relevant configuration settings."""
    ds_cfg = cfg.get("dataset", {})
    proj_cfg = cfg.get("project", {})
    model_cfg = cfg.get("model", {})
    max_seq_len = int(model_cfg.get("max_seq_length", 2048))
    max_combined_chars = int(ds_cfg.get("max_combined_chars", max_seq_len * 3))
    payload = {
        "source_dataset": ds_cfg.get("source_dataset"),
        "source_split": ds_cfg.get("source_split"),
        "seed": proj_cfg.get("seed"),
        "min_line_coverage": float(ds_cfg.get("min_line_coverage", 85.0)),
        "min_test_functions": int(ds_cfg.get("min_test_functions", 3)),
        "max_solution_chars": int(ds_cfg.get("max_solution_chars", 3500)),
        "max_test_chars": int(ds_cfg.get("max_test_chars", 4500)),
        "max_problem_summary_chars": int(ds_cfg.get("max_problem_summary_chars", 300)),
        "pytest_timeout_sec": int(ds_cfg.get("pytest_timeout_sec", 5)),
        "max_seq_length": max_seq_len,
        "max_combined_chars": max_combined_chars,
        "system_prompt": SYSTEM_PROMPT,
    }
    canonical = json.dumps(payload, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _load_cache_metadata(meta_path: Path) -> dict[str, Any] | None:
    if not meta_path.exists():
        return None
    try:
        for line in meta_path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            data = json.loads(line)
            if isinstance(data, dict):
                return data
    except (OSError, json.JSONDecodeError):
        return None
    return None


def _write_cache_metadata(
    meta_path: Path,
    config_hash: str,
    reject_reasons: Counter[str],
    ast_duplicates_skipped: int,
) -> None:
    meta_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "config_hash": config_hash,
        "reject_reasons": dict(reject_reasons),
        "ast_duplicates_skipped": int(ast_duplicates_skipped),
    }
    tmp_path = meta_path.with_name(f".{meta_path.name}.tmp")
    tmp_path.write_text(json.dumps(payload, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(tmp_path, meta_path)


def verify_candidate(
    task: tuple[Any, ...],
) -> tuple[str, dict[str, Any] | None]:
    """Top-level picklable worker that execution-verifies one candidate example."""
    if len(task) == 9:
        (
            fp,
            subset,
            symbols,
            question,
            solution,
            test_code,
            timeout_sec,
            min_test_functions,
            min_line_coverage,
        ) = task
        max_summary_chars = 300
        max_combined_chars: int | None = None
    elif len(task) == 10:
        (
            fp,
            subset,
            symbols,
            question,
            solution,
            test_code,
            timeout_sec,
            min_test_functions,
            min_line_coverage,
            max_summary_chars,
        ) = task
        max_combined_chars = None
    elif len(task) == 11:
        (
            fp,
            subset,
            symbols,
            question,
            solution,
            test_code,
            timeout_sec,
            min_test_functions,
            min_line_coverage,
            max_summary_chars,
            max_combined_chars,
        ) = task
    else:
        raise ValueError(f"Expected 9-, 10-, or 11-tuple task, got {len(task)}")

    summary = normalize_problem_summary(question, max_chars=max_summary_chars)
    messages = build_messages(
        solution_code=solution,
        reference_test=test_code,
        target_symbols=symbols,
        problem_summary=summary,
        few_shot=False,
        max_problem_summary_chars=max_summary_chars,
    )
    if max_combined_chars is not None:
        combined_chars = sum(len(m["content"]) for m in messages)
        if combined_chars > max_combined_chars:
            return ("exceeds_token_budget", None)

    exec_res = run_pytest_evaluation(
        solution_code=solution,
        test_code=test_code,
        timeout_sec=timeout_sec,
        run_mutation=False,
    )

    if not exec_res.passed:
        return ("pytest_failed", None)

    if exec_res.num_test_functions < min_test_functions:
        return ("too_few_tests", None)

    if exec_res.line_coverage < min_line_coverage:
        return ("low_coverage", None)

    return (
        "ok",
        {
            "id": f"kodcode_{fp[:12]}",
            "subset": subset,
            "target_symbols": symbols,
            "problem_summary": summary,
            "solution": solution,
            "reference_test": test_code,
            "reference_line_coverage": exec_res.line_coverage,
            "reference_branch_coverage": exec_res.branch_coverage,
            "num_test_functions": exec_res.num_test_functions,
            "messages": messages,
        },
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build an execution-verified Python pytest dataset."
    )
    parser.add_argument("--config", type=Path, default=Path("config.yaml"))
    parser.add_argument(
        "--max-candidates",
        type=int,
        default=None,
        help="Maximum streamed candidates to inspect before stopping (default from config.yaml).",
    )
    parser.add_argument(
        "--train-size",
        type=int,
        default=None,
        help="Override train_size from config.yaml (useful for quick smoke tests).",
    )
    parser.add_argument("--val-size", type=int, default=None)
    parser.add_argument("--test-size", type=int, default=None)
    parser.add_argument(
        "--workers",
        type=int,
        default=None,
        help="Number of parallel worker processes for pytest verification (default from config.yaml).",
    )
    parser.add_argument(
        "--resume",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Resume from incremental verification cache in data/processed/.verified_cache.jsonl.",
    )
    args = parser.parse_args()
    if args.workers is not None and args.workers < 1:
        parser.error("--workers must be >= 1")

    load_dotenv()
    cfg = load_config(args.config)
    ds_cfg = cfg["dataset"]
    seed = int(cfg["project"]["seed"])

    max_candidates = (
        args.max_candidates
        if args.max_candidates is not None
        else int(ds_cfg.get("max_candidates", 40000))
    )
    workers = (
        args.workers
        if args.workers is not None
        else int(ds_cfg.get("workers", 6))
    )
    if workers < 1:
        parser.error("--workers must be >= 1")
    shuffle_buffer_size = int(ds_cfg.get("shuffle_buffer_size", 5000))
    max_summary_chars = int(ds_cfg.get("max_problem_summary_chars", 300))
    max_seq_len = int(cfg.get("model", {}).get("max_seq_length", 2048))
    max_combined_chars = int(ds_cfg.get("max_combined_chars", max_seq_len * 3))
    config_hash = compute_curation_config_hash(cfg)

    train_size = args.train_size if args.train_size is not None else ds_cfg["train_size"]
    val_size = args.val_size if args.val_size is not None else ds_cfg["val_size"]
    test_size = args.test_size if args.test_size is not None else ds_cfg["test_size"]
    total_target = train_size + val_size + test_size

    processed_dir = Path(ds_cfg["processed_dir"])
    cache_path = processed_dir / ".verified_cache.jsonl"
    cache_meta_path = processed_dir / ".verified_cache.meta.jsonl"
    summary_path = processed_dir / "dataset_summary.json"

    reject_reasons: Counter[str] = Counter()
    ast_duplicates_skipped = 0

    if args.resume:
        meta = _load_cache_metadata(cache_meta_path)
        if meta is not None and meta.get("config_hash") != config_hash:
            print(
                f"WARNING: Cache config hash mismatch in {cache_meta_path} "
                f"(cached={meta.get('config_hash')}, current={config_hash}); "
                "rebuilding cache fresh."
            )
            cache_path.unlink(missing_ok=True)
            cache_meta_path.unlink(missing_ok=True)
            verified, seen_hashes = [], set()
        else:
            verified, seen_hashes = load_verified_cache(cache_path)
            if meta is not None:
                cached_reasons = meta.get("reject_reasons")
                if isinstance(cached_reasons, dict):
                    for k, v in cached_reasons.items():
                        if isinstance(k, str) and isinstance(v, (int, float)):
                            reject_reasons[k] = int(v)
                ast_duplicates_skipped = int(meta.get("ast_duplicates_skipped", 0))
            elif verified and summary_path.exists():
                try:
                    prev_summary = json.loads(summary_path.read_text(encoding="utf-8"))
                    prev_reasons = prev_summary.get("reject_reasons")
                    if isinstance(prev_reasons, dict):
                        for k, v in prev_reasons.items():
                            if isinstance(k, str) and isinstance(v, (int, float)):
                                reject_reasons[k] = int(v)
                    if "ast_duplicates_skipped" in prev_summary:
                        ast_duplicates_skipped = int(
                            prev_summary["ast_duplicates_skipped"]
                        )
                    else:
                        ast_duplicates_skipped = int(
                            reject_reasons.get("duplicate_solution", 0)
                        )
                except (OSError, json.JSONDecodeError, TypeError, ValueError):
                    pass
    else:
        verified, seen_hashes = [], set()
        cache_path.unlink(missing_ok=True)
        cache_meta_path.unlink(missing_ok=True)

    if len(verified) >= total_target:
        print(
            f"Loaded {len(verified)} verified examples from {cache_path}; "
            f"target {total_target} already satisfied."
        )
    else:
        if verified:
            print(
                f"Resuming from {len(verified)} cached verified examples in {cache_path}..."
            )
        print(
            f"Streaming {ds_cfg['source_dataset']} ({ds_cfg['source_split']}) "
            f"to collect {total_target} execution-verified pytest pairs "
            f"(workers={workers})..."
        )
        from datasets import load_dataset

        stream = load_dataset(
            ds_cfg["source_dataset"],
            split=ds_cfg["source_split"],
            streaming=True,
        )
        stream = stream.shuffle(seed=seed, buffer_size=shuffle_buffer_size)

        pbar = tqdm(
            total=total_target,
            initial=len(verified),
            desc="Verified examples",
            unit="ex",
        )
        batch: list[
            tuple[str, str, list[str], str, str, str, int, int, float, int, int]
        ] = []
        batch_hashes: set[str] = set()
        batch_size = max(workers * 4, 24)

        def flush_batch(pool: ProcessPoolExecutor) -> None:
            nonlocal ast_duplicates_skipped
            if not batch:
                return
            for task, (status, record) in zip(batch, pool.map(verify_candidate, batch)):
                if len(verified) >= total_target:
                    break
                if record is None:
                    reject_reasons[status] += 1
                    continue
                task_fp = task[0]
                if task_fp in seen_hashes:
                    reject_reasons["duplicate_solution"] += 1
                    ast_duplicates_skipped += 1
                    continue
                seen_hashes.add(task_fp)
                append_jsonl(cache_path, record)
                verified.append(record)
                pbar.update(1)
            batch.clear()
            batch_hashes.clear()
            _write_cache_metadata(
                cache_meta_path, config_hash, reject_reasons, ast_duplicates_skipped
            )

        mp_ctx = multiprocessing.get_context("spawn")
        with ProcessPoolExecutor(max_workers=workers, mp_context=mp_ctx) as pool:
            for idx, row in enumerate(stream):
                if len(verified) >= total_target or idx >= max_candidates:
                    break

                solution = (row.get("solution") or "").strip()
                test_code = (row.get("test") or "").strip()
                question = (row.get("question") or "").strip()
                subset = str(row.get("subset") or "unknown")
                style = str(row.get("style") or "").lower()

                if not solution or not test_code:
                    reject_reasons["empty_fields"] += 1
                    continue

                if (
                    style == "online_judge"
                    or not analyze_test_code(test_code).imports_solution
                ):
                    reject_reasons["not_pytest_module_import"] += 1
                    continue

                if (
                    len(solution) > ds_cfg["max_solution_chars"]
                    or len(test_code) > ds_cfg["max_test_chars"]
                ):
                    reject_reasons["too_long"] += 1
                    continue

                if not is_safe_stdlib_code(solution, allow_pytest=False):
                    reject_reasons["unsafe_or_thirdparty_solution"] += 1
                    continue

                if not is_safe_stdlib_code(test_code, allow_pytest=True):
                    reject_reasons["unsafe_or_thirdparty_test"] += 1
                    continue

                symbols = extract_top_level_symbols(solution)
                if not symbols:
                    reject_reasons["no_top_level_symbols"] += 1
                    continue

                fp = ast_fingerprint(solution)
                if fp in seen_hashes or fp in batch_hashes:
                    reject_reasons["duplicate_solution"] += 1
                    ast_duplicates_skipped += 1
                    continue

                batch_hashes.add(fp)
                batch.append(
                    (
                        fp,
                        subset,
                        symbols,
                        question,
                        solution,
                        test_code,
                        ds_cfg["pytest_timeout_sec"],
                        ds_cfg["min_test_functions"],
                        ds_cfg["min_line_coverage"],
                        max_summary_chars,
                        max_combined_chars,
                    )
                )

                if len(batch) >= batch_size:
                    flush_batch(pool)
                    if len(verified) >= total_target:
                        break

            if batch and len(verified) < total_target:
                flush_batch(pool)

        pbar.close()

    _write_cache_metadata(
        cache_meta_path, config_hash, reject_reasons, ast_duplicates_skipped
    )

    verified_for_split = verified[:total_target]
    train_split, val_split, test_split = stratified_split(
        verified_for_split,
        train_size=train_size,
        val_size=val_size,
        test_size=test_size,
        seed=seed,
    )

    write_jsonl(Path(ds_cfg["train_file"]), train_split)
    write_jsonl(Path(ds_cfg["val_file"]), val_split)
    write_jsonl(Path(ds_cfg["test_file"]), test_split)

    summary = {
        "source_dataset": ds_cfg["source_dataset"],
        "source_split": ds_cfg["source_split"],
        "seed": seed,
        "min_line_coverage": float(ds_cfg["min_line_coverage"]),
        "min_test_functions": int(ds_cfg["min_test_functions"]),
        "max_seq_length": max_seq_len,
        "train_count": len(train_split),
        "val_count": len(val_split),
        "test_count": len(test_split),
        "avg_train_line_coverage": round(
            sum(r["reference_line_coverage"] for r in train_split) / len(train_split), 2
        )
        if train_split
        else 0.0,
        "avg_test_line_coverage": round(
            sum(r["reference_line_coverage"] for r in test_split) / len(test_split), 2
        )
        if test_split
        else 0.0,
        "ast_duplicates_skipped": ast_duplicates_skipped,
        "subset_distribution_train": dict(Counter(r["subset"] for r in train_split)),
        "subset_distribution_val": dict(Counter(r["subset"] for r in val_split)),
        "subset_distribution_test": dict(Counter(r["subset"] for r in test_split)),
        "reject_reasons": dict(reject_reasons),
        "config_hash": config_hash,
    }

    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\nDataset preparation complete!")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
