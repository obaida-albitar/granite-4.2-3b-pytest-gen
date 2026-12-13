"""Execution-based benchmark harness for generated Python pytest suites.

Evaluates one or more prediction JSONL files on:
- Syntax validity (%)
- Target module import compliance (%)
- Pytest pass rate (%)
- Line coverage (%) & Branch coverage (%)
- AST mutation kill rate (%)
- Mean generation latency (s)

Outputs per-run detailed JSON metrics and a portfolio-ready Markdown comparison table.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from pathlib import Path
from typing import Any

import yaml
from tqdm import tqdm

from scripts.prompts import (
    extract_python_code,
    has_thinking_tag_outside_fence,
    load_dotenv,
)
from scripts.sandbox_runner import generate_mutants, run_pytest_evaluation


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _evaluate_single_record(
    task: tuple[str, str, str, str, int, bool, int, int | None],
) -> tuple[dict[str, Any], int]:
    """Top-level picklable worker evaluating one record in a spawned subprocess."""
    (
        rec_id,
        subset,
        solution,
        extracted_code,
        timeout_sec,
        run_mutation,
        max_mutants,
        mutation_timeout_sec,
    ) = task

    res = run_pytest_evaluation(
        solution_code=solution,
        test_code=extracted_code,
        timeout_sec=timeout_sec,
        run_mutation=run_mutation,
        max_mutants=max_mutants,
        mutation_timeout_sec=mutation_timeout_sec,
    )
    sol_mutants_count = (
        len(generate_mutants(solution, max_mutants=max_mutants))
        if run_mutation and max_mutants > 0
        else 0
    )
    example_entry = {
        "id": rec_id,
        "subset": subset,
        "metrics": asdict(res),
    }
    return example_entry, sol_mutants_count


def evaluate_predictions(
    records: list[dict[str, Any]],
    run_name: str,
    timeout_sec: int = 5,
    run_mutation: bool = True,
    max_mutants: int = 5,
    prediction_field: str = "prediction",
    *,
    mutation_timeout_sec: int | None = None,
    workers: int = 1,
    thinking_mode: bool | None = None,
) -> dict[str, Any]:
    """Run sandboxed pytest + coverage + mutation testing across all records."""
    n = len(records)
    if n == 0:
        raise ValueError(f"No records found for run '{run_name}'.")

    raw_preds: list[str] = []
    rec_flags: list[bool] = []
    rec_tags: list[bool] = []
    latencies: list[float] = []
    token_counts: list[int] = []

    for rec in records:
        raw_pred = rec.get(prediction_field) or ""
        if not isinstance(raw_pred, str):
            raw_pred = str(raw_pred)
        raw_preds.append(raw_pred)

        if prediction_field != "reference_test":
            rec_flags.append(bool(rec.get("enable_thinking")))
            rec_tags.append(has_thinking_tag_outside_fence(raw_pred))
        else:
            rec_flags.append(False)
            rec_tags.append(False)

        if "latency_sec" in rec and rec["latency_sec"] is not None:
            latencies.append(float(rec["latency_sec"]))
        if "generated_tokens" in rec and rec["generated_tokens"] is not None:
            token_counts.append(int(rec["generated_tokens"]))

    run_is_thinking = False
    if prediction_field != "reference_test" and thinking_mode is None:
        tagged_count = sum(
            1 for flag, tag in zip(rec_flags, rec_tags) if flag or tag
        )
        run_is_thinking = ("thinking" in run_name.lower()) or (
            tagged_count / n >= 0.5
        )

    tasks: list[tuple[str, str, str, str, int, bool, int, int | None]] = []
    for idx, rec in enumerate(records):
        raw_pred = raw_preds[idx]
        if prediction_field == "reference_test":
            extracted_code = raw_pred
        else:
            rec_thinking = (
                bool(thinking_mode)
                if thinking_mode is not None
                else (rec_flags[idx] or rec_tags[idx] or run_is_thinking)
            )
            extracted_code = extract_python_code(
                raw_pred, thinking_mode=rec_thinking
            )
        tasks.append(
            (
                rec.get("id", ""),
                rec.get("subset", "unknown"),
                rec["solution"],
                extracted_code,
                timeout_sec,
                run_mutation,
                max_mutants,
                mutation_timeout_sec,
            )
        )

    per_example: list[dict[str, Any]] = []
    sol_mutants_counts: list[int] = []

    if workers > 1 and len(tasks) > 1:
        mp_ctx = multiprocessing.get_context("spawn")
        with ProcessPoolExecutor(max_workers=workers, mp_context=mp_ctx) as pool:
            results_iter = pool.map(_evaluate_single_record, tasks)
            for example_entry, sol_mutants_count in tqdm(
                results_iter,
                total=len(tasks),
                desc=f"Evaluating {run_name}",
                unit="ex",
            ):
                per_example.append(example_entry)
                sol_mutants_counts.append(sol_mutants_count)
    else:
        for task in tqdm(tasks, desc=f"Evaluating {run_name}", unit="ex"):
            example_entry, sol_mutants_count = _evaluate_single_record(task)
            per_example.append(example_entry)
            sol_mutants_counts.append(sol_mutants_count)

    passed_items = [x["metrics"] for x in per_example if x["metrics"]["passed"]]
    n_pass = len(passed_items)

    # End-to-end metrics score failed/unrunnable test suites as 0%
    syntax_valid_pct = round(
        100.0 * sum(x["metrics"]["syntax_valid"] for x in per_example) / n, 2
    )
    imports_solution_pct = round(
        100.0 * sum(x["metrics"]["imports_solution"] for x in per_example) / n, 2
    )
    pass_rate_pct = round(100.0 * n_pass / n, 2)
    avg_line_cov = round(
        sum(x["metrics"]["line_coverage"] for x in per_example) / n, 2
    )
    avg_branch_cov = round(
        sum(x["metrics"]["branch_coverage"] for x in per_example) / n, 2
    )
    avg_line_cov_passing = (
        round(sum(m["line_coverage"] for m in passed_items) / n_pass, 2)
        if n_pass > 0
        else 0.0
    )

    # Exclude unmutable problems (solution_mutants == 0) from mutation denominators
    mutable_e2e_indices = [
        idx for idx, count in enumerate(sol_mutants_counts) if count > 0
    ]
    num_mutable_examples = len(mutable_e2e_indices)
    if num_mutable_examples > 0:
        e2e_mutation_score = round(
            sum(
                per_example[idx]["metrics"]["mutation_score"]
                for idx in mutable_e2e_indices
            )
            / num_mutable_examples,
            2,
        )
        sum_killed_e2e = sum(
            per_example[idx]["metrics"]["mutants_killed"]
            for idx in mutable_e2e_indices
        )
        sum_mutants_e2e = sum(sol_mutants_counts[idx] for idx in mutable_e2e_indices)
        e2e_mutation_micro = round(100.0 * sum_killed_e2e / sum_mutants_e2e, 2)
    else:
        e2e_mutation_score = 0.0
        e2e_mutation_micro = 0.0

    passing_mutable = [m for m in passed_items if m["mutants_total"] > 0]
    if passing_mutable:
        passing_mutation_score = round(
            sum(m["mutation_score"] for m in passing_mutable) / len(passing_mutable),
            2,
        )
        sum_killed_passing = sum(m["mutants_killed"] for m in passing_mutable)
        sum_mutants_passing = sum(m["mutants_total"] for m in passing_mutable)
        passing_mutation_micro = (
            round(100.0 * sum_killed_passing / sum_mutants_passing, 2)
            if sum_mutants_passing > 0
            else 0.0
        )
    else:
        passing_mutation_score = 0.0
        passing_mutation_micro = 0.0

    avg_tests_per_suite = round(
        sum(x["metrics"]["num_test_functions"] for x in per_example) / n, 2
    )

    summary = {
        "run_name": run_name,
        "num_examples": n,
        "num_mutable_examples": num_mutable_examples,
        "syntax_valid_pct": syntax_valid_pct,
        "imports_solution_pct": imports_solution_pct,
        "pass_rate_pct": pass_rate_pct,
        "line_coverage_pct": avg_line_cov,
        "branch_coverage_pct": avg_branch_cov,
        "line_coverage_passing_pct": avg_line_cov_passing,
        "mutation_score_e2e_pct": e2e_mutation_score,
        "mutation_score_passing_pct": passing_mutation_score,
        "mutation_score_e2e_micro_pct": e2e_mutation_micro,
        "mutation_score_passing_micro_pct": passing_mutation_micro,
        "avg_test_functions": avg_tests_per_suite,
        "avg_latency_sec": (
            round(sum(latencies) / len(latencies), 2) if latencies else None
        ),
        "avg_generated_tokens": (
            round(sum(token_counts) / len(token_counts), 1) if token_counts else None
        ),
    }

    return {"summary": summary, "examples": per_example}


def format_markdown_table(summaries: list[dict[str, Any]]) -> str:
    """Format a clean GitHub-flavored Markdown comparison table."""
    headers = [
        "Model / Run",
        "Syntax Valid",
        "Pass Rate",
        "Line Cov (All)",
        "Branch Cov (All)",
        "Mutation Kill (All)",
        "Avg Latency",
        "Avg Tokens",
    ]
    lines = [
        "| " + " | ".join(headers) + " |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for s in summaries:
        lat = f"{s['avg_latency_sec']:.2f}s" if s.get("avg_latency_sec") is not None else "—"
        tok = (
            f"{s['avg_generated_tokens']:.1f}"
            if s.get("avg_generated_tokens") is not None
            else "—"
        )
        lines.append(
            f"| `{s['run_name']}` "
            f"| {s['syntax_valid_pct']:.1f}% "
            f"| {s['pass_rate_pct']:.1f}% "
            f"| {s['line_coverage_pct']:.1f}% "
            f"| {s['branch_coverage_pct']:.1f}% "
            f"| {s['mutation_score_e2e_pct']:.1f}% "
            f"| {lat} "
            f"| {tok} |"
        )
    return "\n".join(lines)


def main() -> None:
    load_dotenv()
    parser = argparse.ArgumentParser(
        description="Evaluate generated pytest suites via execution, coverage, and mutation testing."
    )
    parser.add_argument("--config", type=Path, default=Path("config.yaml"))
    parser.add_argument(
        "--predictions",
        type=Path,
        nargs="+",
        required=True,
        help="One or more JSONL files (predictions or test.jsonl with --reference).",
    )
    parser.add_argument(
        "--reference",
        action="store_true",
        help="Evaluate the `reference_test` field (gold upper bound) instead of `prediction`.",
    )
    parser.add_argument(
        "--no-mutation",
        action="store_true",
        help="Skip AST mutation testing for faster evaluation.",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=None,
        help="Number of worker processes for parallel evaluation (default: config evaluation.max_workers).",
    )
    parser.add_argument(
        "--thinking",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Force thinking-mode extraction on/off (default: auto-detect per run/record).",
    )
    parser.add_argument(
        "--include-metrics",
        type=Path,
        nargs="*",
        default=None,
        help=(
            "Optional existing *_metrics.json files to prepend to the Markdown table. "
            "By default, includes results/reference_gold_metrics.json when evaluating model predictions."
        ),
    )
    parser.add_argument(
        "--output-md",
        type=Path,
        default=None,
        help="Path to write the Markdown benchmark comparison table (default: config evaluation.summary_file).",
    )
    args = parser.parse_args()

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    eval_cfg = cfg["evaluation"]
    results_dir = Path(eval_cfg["results_dir"])
    results_dir.mkdir(parents=True, exist_ok=True)
    timeout_sec = int(eval_cfg.get("pytest_timeout_sec", 5))
    mutation_timeout_sec = int(
        eval_cfg.get("mutation_timeout_sec", min(timeout_sec, 4))
    )
    max_mutants = int(eval_cfg.get("max_mutants_per_problem", 5))
    workers = max(
        1,
        int(args.workers if args.workers is not None else eval_cfg.get("max_workers", 4)),
    )
    output_md = (
        args.output_md
        if args.output_md is not None
        else Path(eval_cfg.get("summary_file", "results/benchmark_summary.md"))
    )

    evaluated_summaries: list[dict[str, Any]] = []
    field_name = "reference_test" if args.reference else "prediction"

    for pred_path in args.predictions:
        records = load_jsonl(pred_path)
        if args.reference:
            run_name = (
                "reference_gold"
                if len(args.predictions) == 1
                else f"reference_gold_{pred_path.stem}"
            )
        else:
            run_name = pred_path.stem
        report = evaluate_predictions(
            records=records,
            run_name=run_name,
            timeout_sec=timeout_sec,
            run_mutation=not args.no_mutation,
            max_mutants=max_mutants,
            prediction_field=field_name,
            mutation_timeout_sec=mutation_timeout_sec,
            workers=workers,
            thinking_mode=args.thinking,
        )
        metrics_path = results_dir / f"{run_name}_metrics.json"
        metrics_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        evaluated_summaries.append(report["summary"])
        print(f"\nSaved detailed metrics to {metrics_path}")

    deduped_evaluated: dict[str, dict[str, Any]] = {}
    for summary in evaluated_summaries:
        deduped_evaluated[summary["run_name"]] = summary
    evaluated_list = list(deduped_evaluated.values())
    evaluated_names = set(deduped_evaluated.keys())

    include_paths: list[Path] = []
    if args.include_metrics is not None:
        include_paths = list(args.include_metrics)
    elif not args.reference:
        ref_metrics_path = results_dir / "reference_gold_metrics.json"
        if ref_metrics_path.exists():
            include_paths = [ref_metrics_path]

    included_list: list[dict[str, Any]] = []
    seen_included: set[str] = set()
    for metrics_file in include_paths:
        payload = json.loads(metrics_file.read_text(encoding="utf-8"))
        summary = payload["summary"] if "summary" in payload else payload
        run_name = summary["run_name"]
        if run_name in evaluated_names or run_name in seen_included:
            continue
        seen_included.add(run_name)
        included_list.append(summary)

    summaries = included_list + evaluated_list

    table_md = format_markdown_table(summaries)
    output_md.parent.mkdir(parents=True, exist_ok=True)
    output_md.write_text(
        "# Benchmark Results — Granite 4.2 3B Pytest Generator\n\n" + table_md + "\n",
        encoding="utf-8",
    )
    print("\n" + table_md)
    print(f"\nSaved Markdown summary to {output_md}")


if __name__ == "__main__":
    main()
