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
) -> None:
    gpu = metrics.get("gpu_name")
    if not isinstance(gpu, str) or not gpu.strip() or gpu.strip().upper() == "CPU":
        raise ValueError(f"Training metrics do not identify a GPU (gpu_name={gpu!r})")
    history = metrics.get("log_history")
    if not history or history[-1].get("step") != 10:
        raise ValueError("Trainer history must end at step 10")

    expected_ids = {row["id"] for row in test_records[:5]}
    if len(expected_ids) != 5:
        raise ValueError("The test split must start with five distinct IDs")
    if len(predictions) != 5 or {row["id"] for row in predictions} != expected_ids:
        raise ValueError("Expected one prediction for each of the first five test IDs")

    for row in predictions:
        prediction = row.get("prediction")
        if not isinstance(prediction, str):
            raise ValueError(f"{row['id']} is missing prediction text")
        stats = analyze_test_code(extract_python_code(prediction))
        if not stats.syntax_valid:
            raise ValueError(f"{row['id']} failed to parse: {stats.error}")
        if stats.num_test_functions == 0:
            raise ValueError(f"{row['id']} contains no pytest test functions")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--training-metrics", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=Path("config.yaml"))
    args = parser.parse_args()

    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    metrics = json.loads(args.training_metrics.read_text(encoding="utf-8"))
    predictions = load_jsonl(args.predictions)
    test_records = load_jsonl(Path(config["dataset"]["test_file"]))
    validate_smoke(metrics, predictions, test_records)
    print(f"Verified 10 training steps on {metrics['gpu_name']} and five parsed predictions.")


if __name__ == "__main__":
    main()
