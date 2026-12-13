import io
import json
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest import mock

from scripts.validate_smoke import main as validate_smoke_main, validate_smoke


class ValidateSmokeTest(unittest.TestCase):
    def setUp(self) -> None:
        self.metrics = {"gpu_name": "NVIDIA L4", "log_history": [{"step": 10}]}
        self.test_records = [{"id": f"example_{i}"} for i in range(6)]
        self.predictions = [
            {"id": row["id"], "prediction": "```python\ndef test_ok():\n    assert True\n```"}
            for row in self.test_records[:5]
        ]

    def test_completed_run(self) -> None:
        validate_smoke(self.metrics, self.predictions, self.test_records)

    def test_partial_or_wrong_batch(self) -> None:
        for rows in (
            self.predictions[:4],
            self.predictions[:4] + self.predictions[:1],
            self.predictions[:4] + [{"id": "example_5", "prediction": "pass"}],
        ):
            with self.subTest(rows=rows), self.assertRaisesRegex(ValueError, "five test IDs"):
                validate_smoke(self.metrics, rows, self.test_records)

    def test_empty_or_invalid_extracted_code(self) -> None:
        for raw in ("<think>reasoning only</think>", "```python\ndef broken(\n```", "pass"):
            self.predictions[2]["prediction"] = raw
            with self.subTest(raw=raw), self.assertRaisesRegex(ValueError, "example_2"):
                validate_smoke(self.metrics, self.predictions, self.test_records)

    def test_zero_assertions_rejected(self) -> None:
        self.predictions[1]["prediction"] = (
            "```python\nfrom solution import f\n\ndef test_no_assert():\n    x = 1 + 1\n    pass\n```"
        )
        with self.assertRaisesRegex(ValueError, "no assertions"):
            validate_smoke(self.metrics, self.predictions, self.test_records)
        validate_smoke(
            self.metrics,
            self.predictions,
            self.test_records,
            require_assertions=False,
        )

    def test_max_step_with_trailing_non_step_log_entry(self) -> None:
        metrics_ok = {
            "gpu_name": "NVIDIA L4",
            "log_history": [
                {"loss": 0.25, "step": 10},
                {"train_runtime": 120.0},
            ],
        }
        validate_smoke(metrics_ok, self.predictions, self.test_records)

        for bad_history in (
            [{"loss": 0.25, "step": 9}, {"train_runtime": 120.0}],
            [{"loss": 0.25, "step": 10}, {"step": 11}, {"train_runtime": 120.0}],
        ):
            with self.subTest(bad_history=bad_history), self.assertRaises(ValueError):
                validate_smoke(
                    {"gpu_name": "NVIDIA L4", "log_history": bad_history},
                    self.predictions,
                    self.test_records,
                )

    def test_cpu_or_wrong_final_step(self) -> None:
        for updates in (
            {"gpu_name": "CPU"},
            {"log_history": [{"step": 9}]},
            {"log_history": [{"step": 10}, {"step": 11}]},
        ):
            with self.subTest(updates=updates), self.assertRaises(ValueError):
                validate_smoke(self.metrics | updates, self.predictions, self.test_records)

    def test_missing_or_blank_gpu_and_empty_history(self) -> None:
        for updates in (
            {"gpu_name": None},
            {"gpu_name": ""},
            {"gpu_name": "   "},
            {"gpu_name": 42},
            {"log_history": []},
            {"log_history": None},
        ):
            with self.subTest(updates=updates), self.assertRaises(ValueError):
                validate_smoke(self.metrics | updates, self.predictions, self.test_records)

    def test_multi_entry_log_history_and_thinking_predictions(self) -> None:
        metrics = {
            "gpu_name": "NVIDIA L4",
            "log_history": [
                {"loss": 0.28, "step": 10},
                {"eval_loss": 0.24, "step": 10},
                {"train_runtime": 193.8, "step": 10},
            ],
        }
        self.predictions[0]["prediction"] = (
            "<think>check edge cases</think>\n"
            "```python\ndef test_with_think():\n    assert 1 + 1 == 2\n```"
        )
        self.predictions[1]["prediction"] = (
            "prompt injected reasoning</think>\n"
            "```python\ndef test_injected_think():\n    assert True\n```"
        )
        validate_smoke(metrics, self.predictions, self.test_records)

    def test_missing_prediction_text_or_short_test_split(self) -> None:
        self.predictions[0]["prediction"] = None
        with self.assertRaisesRegex(ValueError, "missing prediction text"):
            validate_smoke(self.metrics, self.predictions, self.test_records)

        self.predictions[0]["prediction"] = "def test_ok():\n    assert True\n"
        with self.assertRaisesRegex(ValueError, "five distinct IDs"):
            validate_smoke(self.metrics, self.predictions, self.test_records[:4])

        dup_records = [self.test_records[0], self.test_records[0]] + self.test_records[1:4]
        with self.assertRaisesRegex(ValueError, "five distinct IDs"):
            validate_smoke(self.metrics, self.predictions, dup_records)

    def test_cli_main_with_temp_files(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            test_path = root / "test.jsonl"
            preds_path = root / "preds.jsonl"
            metrics_path = root / "training_metrics.json"
            cfg_path = root / "config.yaml"

            test_path.write_text(
                "\n".join(json.dumps(r) for r in self.test_records) + "\n",
                encoding="utf-8",
            )
            preds_path.write_text(
                "\n".join(json.dumps(r) for r in self.predictions) + "\n",
                encoding="utf-8",
            )
            metrics_path.write_text(json.dumps(self.metrics), encoding="utf-8")
            cfg_path.write_text(
                f"dataset:\n  test_file: {test_path}\n", encoding="utf-8"
            )

            buf = io.StringIO()
            argv = [
                "scripts.validate_smoke",
                "--config",
                str(cfg_path),
                "--training-metrics",
                str(metrics_path),
                "--predictions",
                str(preds_path),
            ]
            with mock.patch.object(sys, "argv", argv), redirect_stdout(buf):
                validate_smoke_main()
            self.assertIn("Verified 10 training steps on NVIDIA L4", buf.getvalue())

    @unittest.skipUnless(
        Path("results/smoke_training_metrics.json").exists()
        and Path("results/smoke_preds.jsonl").exists()
        and Path("data/processed/test.jsonl").exists(),
        "Live smoke artifacts not present",
    )
    def test_cli_main_with_repo_artifacts(self) -> None:
        buf = io.StringIO()
        argv = [
            "scripts.validate_smoke",
            "--training-metrics",
            "results/smoke_training_metrics.json",
            "--predictions",
            "results/smoke_preds.jsonl",
        ]
        with mock.patch.object(sys, "argv", argv), redirect_stdout(buf):
            validate_smoke_main()
        self.assertIn("Verified 10 training steps on NVIDIA L4", buf.getvalue())
