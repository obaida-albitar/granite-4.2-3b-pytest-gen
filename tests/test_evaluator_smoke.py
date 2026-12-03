"""Local stdlib-only smoke tests verifying prompt extraction, filters, and AST mutator."""

from __future__ import annotations

import ast
import json
import multiprocessing
import sys
import tempfile
import unittest
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from unittest import mock

from scripts.generate_predictions import (
    _sanitize_existing_jsonl,
    append_jsonl as append_pred_jsonl,
    filter_remaining_records,
    load_completed_ids,
    load_jsonl as load_pred_jsonl,
)
from scripts.prepare_dataset import (
    append_jsonl as append_cache_jsonl,
    ast_fingerprint,
    load_verified_cache,
    stratified_split,
    verify_candidate,
)
from scripts.prompts import (
    build_messages,
    extract_python_code,
    extract_top_level_symbols,
    strip_thinking_blocks,
)
from scripts.sandbox_runner import (
    analyze_test_code,
    generate_mutants,
    is_safe_stdlib_code,
    run_pytest_evaluation,
)
from scripts.train_colab import resolve_checkpoint_path, save_loss_curve


SAMPLE_SOLUTION = '''
def clamp(value: int, low: int, high: int) -> int:
    if low > high:
        raise ValueError("invalid bounds")
    if value < low:
        return low
    if value > high:
        return high
    return value
'''

SAMPLE_TEST = '''
import pytest
from solution import clamp


def test_inside():
    assert clamp(5, 0, 10) == 5


def test_bounds():
    assert clamp(-1, 0, 10) == 0
    assert clamp(11, 0, 10) == 10


def test_invalid():
    with pytest.raises(ValueError):
        clamp(5, 10, 0)
'''


class PromptHelpersTest(unittest.TestCase):
    def test_extract_top_level_symbols(self) -> None:
        self.assertEqual(extract_top_level_symbols(SAMPLE_SOLUTION), ["clamp"])

    def test_strip_thinking_and_extract_code(self) -> None:
        raw = (
            "<think>Let's analyze edge cases like low > high.</think>\n"
            "Here is the test suite:\n"
            "```python\n"
            "from solution import clamp\n"
            "def test_ok():\n"
            "    assert clamp(2, 0, 5) == 2\n"
            "```\n"
        )
        self.assertNotIn("<think>", strip_thinking_blocks(raw))
        code = extract_python_code(raw)
        self.assertTrue(code.startswith("from solution import clamp"))
        ast.parse(code)

    def test_build_messages_training_and_few_shot(self) -> None:
        msgs = build_messages(SAMPLE_SOLUTION, reference_test=SAMPLE_TEST)
        self.assertEqual([m["role"] for m in msgs], ["system", "user", "assistant"])
        few_shot_msgs = build_messages(SAMPLE_SOLUTION, few_shot=True)
        self.assertEqual(
            [m["role"] for m in few_shot_msgs],
            ["system", "user", "assistant", "user"],
        )


class SandboxHelpersTest(unittest.TestCase):
    def test_safe_stdlib_filter(self) -> None:
        self.assertTrue(is_safe_stdlib_code(SAMPLE_SOLUTION, allow_pytest=False))
        self.assertTrue(is_safe_stdlib_code(SAMPLE_TEST, allow_pytest=True))
        self.assertFalse(is_safe_stdlib_code("import subprocess\n", allow_pytest=False))
        self.assertFalse(is_safe_stdlib_code("import pandas as pd\n", allow_pytest=False))
        self.assertFalse(is_safe_stdlib_code("def f(): return eval('1+1')\n"))

    def test_analyze_test_code(self) -> None:
        stats = analyze_test_code(SAMPLE_TEST)
        self.assertTrue(stats.syntax_valid)
        self.assertTrue(stats.imports_solution)
        self.assertEqual(stats.num_test_functions, 3)
        self.assertEqual(stats.num_assertions, 4)

    def test_generate_mutants_are_valid_python(self) -> None:
        mutants = generate_mutants(SAMPLE_SOLUTION, max_mutants=5)
        self.assertGreaterEqual(len(mutants), 3)
        for mutant in mutants:
            ast.parse(mutant)
            self.assertNotEqual(mutant.strip(), SAMPLE_SOLUTION.strip())

    def test_run_pytest_evaluation_with_mutation_kill(self) -> None:
        solution_code = '''
def classify_score(score: int) -> str:
    if score >= 90:
        return "A"
    if score >= 70:
        return "B"
    return "C"
'''
        test_code = '''
from solution import classify_score


def test_grade_a_boundary():
    assert classify_score(90) == "A"
    assert classify_score(95) == "A"


def test_grade_b_boundary():
    assert classify_score(89) == "B"
    assert classify_score(70) == "B"


def test_grade_c_boundary():
    assert classify_score(69) == "C"
'''
        res = run_pytest_evaluation(
            solution_code=solution_code,
            test_code=test_code,
            timeout_sec=5,
            run_mutation=True,
            max_mutants=5,
        )
        self.assertTrue(res.syntax_valid)
        self.assertTrue(res.imports_solution)
        self.assertTrue(res.passed)
        self.assertEqual(res.line_coverage, 100.0)
        self.assertEqual(res.branch_coverage, 100.0)
        self.assertGreaterEqual(res.mutants_total, 2)
        self.assertGreater(res.mutants_killed, 0)
        self.assertGreater(res.mutation_score, 0.0)


class DatasetPrepResumabilityTest(unittest.TestCase):
    def test_cache_resume_and_deduplication(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cache_path = Path(tmp) / ".verified_cache.jsonl"
            sol_a = "def add(a: int, b: int) -> int:\n    return a + b\n"
            sol_a_reformatted = "def add(a: int, b: int) -> int:\n\n    return a + b\n"
            sol_b = "def mul(a: int, b: int) -> int:\n    return a * b\n"

            append_cache_jsonl(cache_path, {"id": "ex_a1", "solution": sol_a})
            with cache_path.open("a", encoding="utf-8") as fh:
                fh.write("\n{corrupt_json_line\n")
            append_cache_jsonl(
                cache_path, {"id": "ex_a2_dup", "solution": sol_a_reformatted}
            )
            append_cache_jsonl(cache_path, {"id": "ex_b", "solution": sol_b})

            records, seen_hashes = load_verified_cache(cache_path)
            self.assertEqual([r["id"] for r in records], ["ex_a1", "ex_b"])
            self.assertEqual(
                seen_hashes,
                {ast_fingerprint(sol_a), ast_fingerprint(sol_b)},
            )

    def test_parallel_verify_candidate_with_spawn_pool(self) -> None:
        failing_test = "from solution import clamp\n\ndef test_fail():\n    assert clamp(5, 0, 10) == 999\n"
        few_test = "from solution import clamp\n\ndef test_only_one():\n    assert clamp(5, 0, 10) == 5\n"
        low_cov_sol = '''
def branchy(x: int) -> int:
    if x == 1:
        return 10
    if x == 2:
        return 20
    if x == 3:
        return 30
    return 40
'''
        low_cov_test = '''
from solution import branchy

def test_one():
    assert branchy(1) == 10

def test_two():
    assert branchy(1) == 10

def test_three():
    assert branchy(1) == 10
'''
        tasks = [
            (
                ast_fingerprint(SAMPLE_SOLUTION),
                "algorithms",
                ["clamp"],
                "Clamp value between bounds.",
                SAMPLE_SOLUTION.strip(),
                SAMPLE_TEST.strip(),
                5,
                3,
                85.0,
            ),
            (
                ast_fingerprint(SAMPLE_SOLUTION),
                "algorithms",
                ["clamp"],
                "Failing test case.",
                SAMPLE_SOLUTION.strip(),
                failing_test,
                5,
                3,
                85.0,
            ),
            (
                ast_fingerprint(SAMPLE_SOLUTION),
                "algorithms",
                ["clamp"],
                "Too few tests.",
                SAMPLE_SOLUTION.strip(),
                few_test,
                5,
                3,
                85.0,
            ),
            (
                ast_fingerprint(low_cov_sol),
                "algorithms",
                ["branchy"],
                "Low coverage.",
                low_cov_sol.strip(),
                low_cov_test,
                5,
                3,
                85.0,
            ),
        ]

        mp_ctx = multiprocessing.get_context("spawn")
        with ProcessPoolExecutor(max_workers=2, mp_context=mp_ctx) as pool:
            results = list(pool.map(verify_candidate, tasks))

        self.assertEqual(results[0][0], "ok")
        ok_rec = results[0][1]
        self.assertIsNotNone(ok_rec)
        assert ok_rec is not None
        self.assertEqual(ok_rec["subset"], "algorithms")
        self.assertEqual(ok_rec["target_symbols"], ["clamp"])
        self.assertGreaterEqual(ok_rec["reference_line_coverage"], 85.0)
        self.assertEqual(ok_rec["num_test_functions"], 3)
        self.assertEqual(
            [m["role"] for m in ok_rec["messages"]],
            ["system", "user", "assistant"],
        )

        self.assertEqual(results[1], ("pytest_failed", None))
        self.assertEqual(results[2], ("too_few_tests", None))
        self.assertEqual(results[3], ("low_coverage", None))

    def test_stratified_split_zero_val_or_empty(self) -> None:
        records = [
            {"id": f"id_{i}", "subset": "sub_a" if i % 2 == 0 else "sub_b"}
            for i in range(6)
        ]
        train_s, val_s, test_s = stratified_split(
            records, train_size=4, val_size=0, test_size=2, seed=42
        )
        self.assertEqual((len(train_s), len(val_s), len(test_s)), (4, 0, 2))
        all_ids = [r["id"] for r in train_s + val_s + test_s]
        self.assertEqual(len(set(all_ids)), 6)

        self.assertEqual(stratified_split(records, 0, 0, 0, seed=42), ([], [], []))


class PredictionResumeTest(unittest.TestCase):
    def test_prediction_jsonl_resume_skipping(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out_path = Path(tmp) / "preds.jsonl"
            records = [{"id": f"ex_{i}", "solution": "pass"} for i in range(1, 5)]

            self.assertEqual(load_completed_ids(out_path), set())

            append_pred_jsonl(
                out_path,
                [{"id": "ex_1", "prediction": "a"}, {"id": "ex_2", "prediction": "b"}],
            )
            with out_path.open("a", encoding="utf-8") as fh:
                fh.write('{"id": "ex_3", "prediction": ')  # simulated torn line

            completed = load_completed_ids(out_path)
            self.assertEqual(completed, {"ex_1", "ex_2"})

            remaining = filter_remaining_records(records, completed)
            self.assertEqual([r["id"] for r in remaining], ["ex_3", "ex_4"])

            _sanitize_existing_jsonl(out_path)
            append_pred_jsonl(
                out_path,
                [{"id": r["id"], "prediction": "ok"} for r in remaining],
            )
            self.assertEqual(
                load_completed_ids(out_path),
                {"ex_1", "ex_2", "ex_3", "ex_4"},
            )
            self.assertEqual(
                [r["id"] for r in load_pred_jsonl(out_path)],
                ["ex_1", "ex_2", "ex_3", "ex_4"],
            )


class TrainHelpersTest(unittest.TestCase):
    def test_resolve_checkpoint_path(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            out_dir = root / "out"
            drive_dir = root / "drive"
            out_dir.mkdir()
            drive_dir.mkdir()

            self.assertIsNone(resolve_checkpoint_path(None, out_dir, drive_dir))
            self.assertIsNone(resolve_checkpoint_path("auto", out_dir, drive_dir))

            (out_dir / "checkpoint-50").mkdir()
            (out_dir / "checkpoint-notanumber").mkdir()
            (drive_dir / "checkpoint-100").mkdir()
            self.assertEqual(
                resolve_checkpoint_path("auto", out_dir, drive_dir),
                str(drive_dir / "checkpoint-100"),
            )

            # Tie-breaking prefers local output_dir
            (out_dir / "checkpoint-100").mkdir()
            self.assertEqual(
                resolve_checkpoint_path("auto", out_dir, drive_dir),
                str(out_dir / "checkpoint-100"),
            )

            explicit = out_dir / "checkpoint-50"
            self.assertEqual(
                resolve_checkpoint_path(str(explicit), out_dir, drive_dir),
                str(explicit),
            )
            with self.assertRaises(FileNotFoundError):
                resolve_checkpoint_path(str(out_dir / "missing-ckpt"), out_dir, drive_dir)

    def test_save_loss_curve_fallbacks(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            png_path = Path(tmp) / "training_loss_curve.png"
            # Empty log history returns False regardless of matplotlib availability
            with mock.patch.dict(sys.modules, {"matplotlib": None}):
                self.assertFalse(save_loss_curve([], png_path))
                self.assertFalse(
                    save_loss_curve([{"step": 10, "loss": 1.2}], png_path)
                )
            self.assertFalse(png_path.exists())


if __name__ == "__main__":
    unittest.main()
