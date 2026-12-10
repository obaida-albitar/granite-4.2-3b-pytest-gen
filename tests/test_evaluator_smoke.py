"""Local stdlib-only smoke tests verifying prompt extraction, filters, and AST mutator."""

from __future__ import annotations

import ast
from contextlib import redirect_stdout
import io
import json
import multiprocessing
import sys
import tempfile
import unittest
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import scripts.generate_predictions as generate_predictions
from scripts.evaluate import format_markdown_table, main as evaluate_main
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

    def test_strip_thinking_blocks_edge_cases(self) -> None:
        # Paired tags (standard)
        self.assertEqual(
            strip_thinking_blocks("<think>hidden</think>\nfrom solution import clamp"),
            "from solution import clamp",
        )
        # Missing opening <think> (prompt-injected <think>, only </think> in completion)
        self.assertEqual(
            strip_thinking_blocks(
                "step 1\nstep 2</think>\n```python\nassert True\n```"
            ),
            "```python\nassert True\n```",
        )
        # Multiple stray closing tags: strips up to and including the last </think>
        self.assertEqual(
            strip_thinking_blocks("first</think>middle</think>\nclean"),
            "clean",
        )
        # Case-insensitive paired, closing-only, and unclosed tags
        self.assertEqual(
            strip_thinking_blocks("<THINK>secret</THINK>\nresult"),
            "result",
        )
        self.assertEqual(
            strip_thinking_blocks("injected reasoning</THINK>\nresult"),
            "result",
        )
        self.assertEqual(
            strip_thinking_blocks("before\n<THINK>unclosed reasoning"),
            "before",
        )
        self.assertEqual(
            strip_thinking_blocks("<think>unclosed only"),
            "",
        )
        # Multiple paired blocks and nested blocks
        self.assertEqual(
            strip_thinking_blocks("<think>a</think>one\n<THINK>b</THINK>two"),
            "one\ntwo",
        )
        self.assertEqual(
            strip_thinking_blocks(
                "<think>outer <think>inner</think> tail</think>\ncode"
            ),
            "code",
        )
        # extract_python_code integrates with prompt-injected </THINK>
        code = extract_python_code(
            "reasoning</THINK>\n```python\nfrom solution import clamp\ndef test_a(): assert clamp(1, 0, 2) == 1\n```"
        )
        self.assertEqual(
            code,
            "from solution import clamp\ndef test_a(): assert clamp(1, 0, 2) == 1",
        )

    def test_extract_python_code_truncated_uppercase_fence(self) -> None:
        raw = "```PYTHON\nfrom solution import clamp\ndef test_a():\n    assert clamp(1, 0, 2) == 1"
        self.assertEqual(
            extract_python_code(raw),
            "from solution import clamp\ndef test_a():\n    assert clamp(1, 0, 2) == 1",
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


class _FakeTokenizer:
    def __init__(
        self,
        all_special_tokens: list[str] | None = None,
        eos_token_id: object = None,
        pad_token_id: int = 0,
    ) -> None:
        self.all_special_tokens = (
            all_special_tokens
            if all_special_tokens is not None
            else [
                "<|end_of_text|>",
                "<|end_of_role|>",
                "<|pad|>",
                "<think>",
                "</think>",
            ]
        )
        self.eos_token_id = eos_token_id
        self.pad_token_id = pad_token_id
        self.vocab = {
            0: "<|pad|>",
            1: "<think>",
            2: "reason",
            3: "</think>",
            4: "def test_ok(): pass",
            5: "<|end_of_role|>",
            6: "<|end_of_text|>",
        }
        self.decode_calls: list[bool] = []

    def decode(self, tokens: list[int], skip_special_tokens: bool = False) -> str:
        self.decode_calls.append(skip_special_tokens)
        specials = set(self.all_special_tokens)
        pieces: list[str] = []
        for tok in tokens:
            piece = self.vocab[int(tok)]
            if skip_special_tokens and piece in specials:
                continue
            pieces.append(piece)
        return "".join(pieces)


class GeneratePredictionsHelpersTest(unittest.TestCase):
    def test_decode_generated_tokens_preserves_thinking_tags(self) -> None:
        tok = _FakeTokenizer()
        tokens = [1, 2, 3, 4, 5, 6, 0]
        decoded = generate_predictions.decode_generated_tokens(
            tok, tokens, enable_thinking=True
        )
        self.assertEqual(decoded, "<think>reason</think>def test_ok(): pass")
        self.assertIn(False, tok.decode_calls)

        decoded_no_think = generate_predictions.decode_generated_tokens(
            tok, [4, 5, 6, 0], enable_thinking=False
        )
        self.assertEqual(decoded_no_think, "def test_ok(): pass")

        # When <think>/< /think> are not listed in all_special_tokens, non-thinking specials still strip
        tok_plain = _FakeTokenizer(
            all_special_tokens=["<|end_of_text|>", "<|end_of_role|>", "<|pad|>"]
        )
        self.assertEqual(
            generate_predictions.decode_generated_tokens(
                tok_plain, tokens, enable_thinking=True
            ),
            "<think>reason</think>def test_ok(): pass",
        )

    def test_build_generation_kwargs_repetition_penalty(self) -> None:
        model = SimpleNamespace(generation_config=SimpleNamespace(eos_token_id=10))
        tok = _FakeTokenizer(eos_token_id=10, pad_token_id=0)

        kwargs_default = generate_predictions.build_generation_kwargs(
            model=model, tokenizer=tok, max_new_tokens=512, repetition_penalty=1.0
        )
        self.assertEqual(kwargs_default["do_sample"], False)
        self.assertEqual(kwargs_default["max_new_tokens"], 512)
        self.assertEqual(kwargs_default["pad_token_id"], 0)
        self.assertNotIn("repetition_penalty", kwargs_default)

        kwargs_penalized = generate_predictions.build_generation_kwargs(
            model=model, tokenizer=tok, max_new_tokens=512, repetition_penalty=1.05
        )
        self.assertEqual(kwargs_penalized["repetition_penalty"], 1.05)

        for bad_penalty in (0.0, -0.5):
            with self.subTest(bad_penalty=bad_penalty):
                with self.assertRaises(ValueError):
                    generate_predictions.build_generation_kwargs(
                        model=model,
                        tokenizer=tok,
                        max_new_tokens=512,
                        repetition_penalty=bad_penalty,
                    )

    def test_build_generation_kwargs_eos_token_id_merging(self) -> None:
        cases = [
            ("both_none_with_no_gen_config", None, None, None),
            (
                "both_none_with_gen_config",
                SimpleNamespace(eos_token_id=None),
                None,
                None,
            ),
            ("only_tokenizer_int", None, 2, 2),
            ("only_model_int", SimpleNamespace(eos_token_id=10), None, 10),
            ("dedup_identical_int", SimpleNamespace(eos_token_id=10), 10, 10),
            (
                "model_list_plus_tok_int_dedup",
                SimpleNamespace(eos_token_id=[10, 20]),
                20,
                [10, 20],
            ),
            (
                "tuple_and_list_order_preserved",
                SimpleNamespace(eos_token_id=(30, 10, 30)),
                [20, 10],
                [30, 10, 20],
            ),
            (
                "set_and_int",
                SimpleNamespace(eos_token_id={40}),
                50,
                [40, 50],
            ),
            (
                "both_empty_lists",
                SimpleNamespace(eos_token_id=[]),
                [],
                None,
            ),
            (
                "none_inside_iterable_dropped",
                SimpleNamespace(eos_token_id=[10, None]),
                20,
                [10, 20],
            ),
        ]
        for label, gen_cfg, tok_eos, expected_eos in cases:
            with self.subTest(label=label):
                model = SimpleNamespace(generation_config=gen_cfg)
                tok = _FakeTokenizer(eos_token_id=tok_eos, pad_token_id=0)
                kwargs = generate_predictions.build_generation_kwargs(
                    model=model, tokenizer=tok, max_new_tokens=256, repetition_penalty=1.0
                )
                if expected_eos is None:
                    self.assertNotIn("eos_token_id", kwargs)
                else:
                    self.assertEqual(kwargs["eos_token_id"], expected_eos)

    def test_build_generation_kwargs_scalar_like_eos_token_id(self) -> None:
        class _FakeNumpyInt:
            ndim = 0

            def __init__(self, value: int) -> None:
                self._value = value

            def item(self) -> int:
                return self._value

            def __int__(self) -> int:
                return self._value

        class _FakeZeroDimTensor(_FakeNumpyInt):
            def __iter__(self):
                raise TypeError("iteration over a 0-d tensor")

        model = SimpleNamespace(
            generation_config=SimpleNamespace(eos_token_id=_FakeNumpyInt(10))
        )
        tok = _FakeTokenizer(eos_token_id=_FakeZeroDimTensor(20), pad_token_id=0)
        kwargs = generate_predictions.build_generation_kwargs(
            model=model, tokenizer=tok, max_new_tokens=256, repetition_penalty=1.0
        )
        self.assertEqual(kwargs["eos_token_id"], [10, 20])

    def test_build_generation_kwargs_nonfinite_repetition_penalty(self) -> None:
        model = SimpleNamespace(generation_config=SimpleNamespace(eos_token_id=10))
        tok = _FakeTokenizer(eos_token_id=10, pad_token_id=0)
        for bad_penalty in (float("nan"), float("inf"), float("-inf")):
            with self.subTest(bad_penalty=bad_penalty):
                with self.assertRaises(ValueError):
                    generate_predictions.build_generation_kwargs(
                        model=model,
                        tokenizer=tok,
                        max_new_tokens=256,
                        repetition_penalty=bad_penalty,
                    )


def _make_summary(
    run_name: str,
    avg_latency_sec: float | None = 1.25,
    avg_generated_tokens: float | None = 362.44,
) -> dict[str, object]:
    return {
        "run_name": run_name,
        "num_examples": 1,
        "syntax_valid_pct": 100.0,
        "imports_solution_pct": 100.0,
        "pass_rate_pct": 100.0,
        "line_coverage_pct": 95.0,
        "branch_coverage_pct": 90.0,
        "line_coverage_passing_pct": 95.0,
        "mutation_score_e2e_pct": 80.0,
        "mutation_score_passing_pct": 80.0,
        "avg_test_functions": 4.0,
        "avg_latency_sec": avg_latency_sec,
        "avg_generated_tokens": avg_generated_tokens,
    }


class EvaluateHelpersTest(unittest.TestCase):
    def test_format_markdown_table_with_avg_tokens(self) -> None:
        summaries = [
            _make_summary("reference_gold", avg_latency_sec=None, avg_generated_tokens=None),
            _make_summary("base_thinking", avg_latency_sec=2.5, avg_generated_tokens=362.44),
            {k: v for k, v in _make_summary("legacy_run").items() if k != "avg_generated_tokens"},
        ]
        md = format_markdown_table(summaries)
        lines = md.splitlines()
        self.assertEqual(len(lines), 5)
        self.assertEqual(
            lines[0],
            "| Model / Run | Syntax Valid | Pass Rate | Line Cov (All) | Branch Cov (All) | Mutation Kill (All) | Avg Latency | Avg Tokens |",
        )
        self.assertEqual(
            lines[1],
            "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        )
        self.assertTrue(lines[2].endswith("| — | — |"))
        self.assertTrue(lines[3].endswith("| 2.50s | 362.4 |"))
        self.assertTrue(lines[4].endswith("| 1.25s | — |"))

    def _write_eval_fixture(self, root: Path) -> tuple[Path, Path, Path, Path]:
        results_dir = root / "results"
        results_dir.mkdir(parents=True, exist_ok=True)
        cfg_path = root / "config.yaml"
        cfg_path.write_text(
            f"evaluation:\n  results_dir: {results_dir}\n  pytest_timeout_sec: 5\n  max_mutants_per_problem: 5\n",
            encoding="utf-8",
        )
        ref_metrics_path = results_dir / "reference_gold_metrics.json"
        ref_metrics_path.write_text(
            json.dumps(
                {
                    "summary": _make_summary(
                        "reference_gold", avg_latency_sec=None, avg_generated_tokens=None
                    ),
                    "examples": [],
                }
            ),
            encoding="utf-8",
        )
        pred_a = root / "base_zeroshot.jsonl"
        pred_a.write_text(
            json.dumps({"id": "ex_1", "solution": "def f(): return 1", "prediction": "pass"}) + "\n",
            encoding="utf-8",
        )
        pred_b = root / "base_fewshot.jsonl"
        pred_b.write_text(
            json.dumps({"id": "ex_1", "solution": "def f(): return 1", "prediction": "pass"}) + "\n",
            encoding="utf-8",
        )
        out_md = results_dir / "benchmark_summary.md"
        return cfg_path, pred_a, pred_b, out_md

    def test_evaluate_main_auto_prepends_reference_gold(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg_path, pred_a, pred_b, out_md = self._write_eval_fixture(root)

            def fake_eval(records, run_name, **kwargs):
                tokens = 120.0 if run_name == "base_zeroshot" else 240.0
                return {
                    "summary": _make_summary(run_name, avg_latency_sec=1.5, avg_generated_tokens=tokens),
                    "examples": [],
                }

            argv = [
                "scripts.evaluate",
                "--config",
                str(cfg_path),
                "--predictions",
                str(pred_a),
                str(pred_b),
                "--output-md",
                str(out_md),
            ]
            with mock.patch.object(sys, "argv", argv), mock.patch(
                "scripts.evaluate.evaluate_predictions", side_effect=fake_eval
            ), redirect_stdout(io.StringIO()):
                evaluate_main()

            md_text = out_md.read_text(encoding="utf-8")
            rows = [line for line in md_text.splitlines() if line.startswith("| `")]
            self.assertEqual(len(rows), 3)
            self.assertIn("`reference_gold`", rows[0])
            self.assertIn("`base_zeroshot`", rows[1])
            self.assertIn("`base_fewshot`", rows[2])
            self.assertTrue(rows[1].endswith("| 1.50s | 120.0 |"))
            self.assertTrue(rows[2].endswith("| 1.50s | 240.0 |"))

    def test_evaluate_main_include_metrics_and_deduplication(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg_path, pred_a, _pred_b, out_md = self._write_eval_fixture(root)

            extra_path = root / "extra_metrics.json"
            extra_path.write_text(
                json.dumps(
                    {
                        "summary": _make_summary(
                            "extra_run", avg_latency_sec=0.8, avg_generated_tokens=90.0
                        ),
                        "examples": [],
                    }
                ),
                encoding="utf-8",
            )
            dup_zeroshot_path = root / "dup_zeroshot_metrics.json"
            dup_zeroshot_path.write_text(
                json.dumps(
                    {
                        "summary": _make_summary(
                            "base_zeroshot", avg_latency_sec=9.9, avg_generated_tokens=999.0
                        ),
                        "examples": [],
                    }
                ),
                encoding="utf-8",
            )

            def fake_eval(records, run_name, **kwargs):
                return {
                    "summary": _make_summary(run_name, avg_latency_sec=1.1, avg_generated_tokens=111.0),
                    "examples": [],
                }

            # Explicit --include-metrics suppresses auto reference_gold and deduplicates run_name
            argv = [
                "scripts.evaluate",
                "--config",
                str(cfg_path),
                "--predictions",
                str(pred_a),
                "--include-metrics",
                str(extra_path),
                str(dup_zeroshot_path),
                "--output-md",
                str(out_md),
            ]
            with mock.patch.object(sys, "argv", argv), mock.patch(
                "scripts.evaluate.evaluate_predictions", side_effect=fake_eval
            ), redirect_stdout(io.StringIO()):
                evaluate_main()

            rows = [
                line
                for line in out_md.read_text(encoding="utf-8").splitlines()
                if line.startswith("| `")
            ]
            row_names = [line.split("`")[1] for line in rows]
            self.assertNotIn("reference_gold", row_names)
            self.assertIn("extra_run", row_names)
            self.assertEqual(row_names.count("base_zeroshot"), 1)
            self.assertEqual(row_names.index("extra_run"), 0)

            # Empty --include-metrics suppresses auto-loading reference_gold_metrics.json
            argv_empty_inc = [
                "scripts.evaluate",
                "--config",
                str(cfg_path),
                "--predictions",
                str(pred_a),
                "--include-metrics",
                "--output-md",
                str(out_md),
            ]
            with mock.patch.object(sys, "argv", argv_empty_inc), mock.patch(
                "scripts.evaluate.evaluate_predictions", side_effect=fake_eval
            ), redirect_stdout(io.StringIO()):
                evaluate_main()

            rows_empty = [
                line
                for line in out_md.read_text(encoding="utf-8").splitlines()
                if line.startswith("| `")
            ]
            self.assertEqual([line.split("`")[1] for line in rows_empty], ["base_zeroshot"])


if __name__ == "__main__":
    unittest.main()
