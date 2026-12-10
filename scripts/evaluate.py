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
from dataclasses import asdict
from pathlib import Path
from typing import Any

import yaml
from tqdm import tqdm

from scripts.prompts import extract_python_code
from scripts.sandbox_runner import run_pytest_evaluation


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def evaluate_predictions(
    records: list[dict[str, Any]],
    run_name: str,
    timeout_sec: int = 5,
    run_mutation: bool = True,
    max_mutants: int = 5,
    prediction_field: str = "prediction",
) -> dict[str, Any]:
    """Run sandboxed pytest + coverage + mutation testing across all records."""
    per_example: list[dict[str, Any]] = []
    latencies: list[float] = []
    token_counts: list[int] = []

    for rec in tqdm(records, desc=f"Evaluating {run_name}", unit="ex"):
        solution = rec["solution"]
        raw_pred = rec.get(prediction_field, "")
        extracted_code = (
            raw_pred
            if prediction_field == "reference_test"
            else extract_python_code(raw_pred)
        )

        res = run_pytest_evaluation(
            solution_code=solution,
            test_code=extracted_code,
            timeout_sec=timeout_sec,
            run_mutation=run_mutation,
            max_mutants=max_mutants,
        )

        if "latency_sec" in rec and rec["latency_sec"] is not None:
            latencies.append(float(rec["latency_sec"]))
        if "generated_tokens" in rec and rec["generated_tokens"] is not None:
            token_counts.append(int(rec["generated_tokens"]))

        per_example.append(
            {
                "id": rec.get("id", ""),
                "subset": rec.get("subset", "unknown"),
                "metrics": asdict(res),
            }
        )

    n = len(per_example)
    if n == 0:
        raise ValueError(f"No records found for run '{run_name}'.")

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

    # Mutation kill rate across problems that had at least 1 generated mutant
    mutable_examples = [
        x["metrics"] for x in per_example if x["metrics"]["mutants_total"] > 0
    ]
    total_mutants_all = sum(m["mutants_total"] for m in mutable_examples)
    total_killed_all = sum(m["mutants_killed"] for m in mutable_examples)
    # Also compute overall end-to-end mutation score (failed suites kill 0 mutants)
    e2e_mutation_score = round(
        sum(x["metrics"]["mutation_score"] for x in per_example) / n, 2
    )
    passing_mutation_score = (
        round(100.0 * total_killed_all / total_mutants_all, 2)
        if total_mutants_all > 0
        else 0.0
    )

    avg_tests_per_suite = round(
        sum(x["metrics"]["num_test_functions"] for x in per_example) / n, 2
    )

    summary = {
        "run_name": run_name,
        "num_examples": n,
        "syntax_valid_pct": syntax_valid_pct,
        "imports_solution_pct": imports_solution_pct,
        "pass_rate_pct": pass_rate_pct,
        "line_coverage_pct": avg_line_cov,
        "branch_coverage_pct": avg_branch_cov,
        "line_coverage_passing_pct": avg_line_cov_passing,
        "mutation_score_e2e_pct": e2e_mutation_score,
        "mutation_score_passing_pct": passing_mutation_score,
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
        default=Path("results/benchmark_summary.md"),
        help="Path to write the Markdown benchmark comparison table.",
    )
    args = parser.parse_args()

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    eval_cfg = cfg["evaluation"]
    results_dir = Path(eval_cfg["results_dir"])
    results_dir.mkdir(parents=True, exist_ok=True)

    evaluated_summaries: list[dict[str, Any]] = []
    field_name = "reference_test" if args.reference else "prediction"

    for pred_path in args.predictions:
        records = load_jsonl(pred_path)
        run_name = "reference_gold" if args.reference else pred_path.stem
        report = evaluate_predictions(
            records=records,
            run_name=run_name,
            timeout_sec=eval_cfg["pytest_timeout_sec"],
            run_mutation=not args.no_mutation,
            max_mutants=eval_cfg["max_mutants_per_problem"],
            prediction_field=field_name,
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
    args.output_md.parent.mkdir(parents=True, exist_ok=True)
    args.output_md.write_text(
        "# Benchmark Results — Granite 4.2 3B Pytest Generator\n\n" + table_md + "\n",
        encoding="utf-8",
    )
    print("\n" + table_md)
    print(f"\nSaved Markdown summary to {args.output_md}")


if __name__ == "__main__":
    main()
