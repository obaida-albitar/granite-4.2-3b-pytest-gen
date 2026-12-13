"""Verify the downloaded results of the Phase 2 GPU smoke test."""

import argparse
import json
from pathlib import Path
from typing import Any

import yaml

from scripts.generate_predictions import load_jsonl
from scripts.prompts import extract_python_code
from scripts.sandbox_runner import analyze_test_code


def validate_smoke(
    metrics: dict[str, Any],
    predictions: list[dict[str, Any]],
    test_records: list[dict[str, Any]],
    expected_steps: int = 10,
    expected_count: int = 5,
    require_assertions: bool = True,
    require_imports_solution: bool = False,
) -> None:
    gpu = metrics.get("gpu_name")
    if not isinstance(gpu, str) or not gpu.strip() or gpu.strip().upper() == "CPU":
        raise ValueError(f"Training metrics do not identify a GPU (gpu_name={gpu!r})")
    history = metrics.get("log_history")
    if not isinstance(history, list) or not history:
        raise ValueError(f"Trainer history must end at step {expected_steps}")
    max_step = max(
        (e["step"] for e in history if isinstance(e, dict) and "step" in e),
        default=None,
    )
    if max_step != expected_steps:
        raise ValueError(f"Trainer history must reach step {expected_steps} (got {max_step!r})")

    count_label = "five" if expected_count == 5 else str(expected_count)
    expected_ids = {row["id"] for row in test_records[:expected_count]}
    if len(expected_ids) != expected_count:
        raise ValueError(f"The test split must start with {count_label} distinct IDs")
    if len(predictions) != expected_count or {row["id"] for row in predictions} != expected_ids:
        raise ValueError(
            f"Expected one prediction for each of the first {count_label} test IDs"
        )

    for row in predictions:
        prediction = row.get("prediction")
        if not isinstance(prediction, str):
            raise ValueError(f"{row['id']} is missing prediction text")
        stats = analyze_test_code(extract_python_code(prediction))
        if not stats.syntax_valid:
            raise ValueError(f"{row['id']} failed to parse: {stats.error}")
        if stats.num_test_functions == 0:
            raise ValueError(f"{row['id']} contains no pytest test functions")
        if require_assertions and stats.num_assertions == 0:
            raise ValueError(f"{row['id']} contains no assertions")
        if require_imports_solution and not stats.imports_solution:
            raise ValueError(f"{row['id']} does not import solution")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--training-metrics", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=Path("config.yaml"))
    args = parser.parse_args()

    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    colab_cfg = config.get("colab", {})
    expected_steps = int(colab_cfg.get("smoke_max_steps", 10))
    expected_count = int(colab_cfg.get("smoke_eval_limit", 5))
    count_label = "five" if expected_count == 5 else str(expected_count)

    metrics = json.loads(args.training_metrics.read_text(encoding="utf-8"))
    predictions = load_jsonl(args.predictions)
    test_records = load_jsonl(Path(config["dataset"]["test_file"]))
    validate_smoke(
        metrics,
        predictions,
        test_records,
        expected_steps=expected_steps,
        expected_count=expected_count,
    )
    print(
        f"Verified {expected_steps} training steps on {metrics['gpu_name']} "
        f"and {count_label} parsed predictions."
    )


if __name__ == "__main__":
    main()
