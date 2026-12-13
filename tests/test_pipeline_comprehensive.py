"""Comprehensive unmocked tests covering M1-M3 fixes across the entire pipeline."""

from __future__ import annotations

import ast
import io
import json
import math
import os
import re
import signal
import subprocess
import sys
import tempfile
import time
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest import mock

import yaml

import scripts.evaluate as evaluate_mod
import scripts.export_model as export_model
import scripts.generate_predictions as generate_predictions
import scripts.prepare_dataset as prepare_dataset
import scripts.prompts as prompts
import scripts.sandbox_runner as sandbox_runner
import scripts.train_colab as train_colab


REPO_ROOT = Path(__file__).resolve().parent.parent


class SandboxRunnerComprehensiveTest(unittest.TestCase):
    def test_ast_safety_gate_rejects_bypasses_before_execution(self) -> None:
        solution_code = "def add(a: int, b: int) -> int:\n    return a + b\n"
        unsafe_suites = {
            "builtins_getattr": (
                "import builtins\n"
                "from solution import add\n"
                "def test_bad():\n"
                "    getattr(builtins, 'eval')('1+1')\n"
                "    assert add(1, 2) == 3\n"
            ),
            "importlib_import_module": (
                "import importlib\n"
                "from solution import add\n"
                "def test_bad():\n"
                "    importlib.import_module('os')\n"
                "    assert add(1, 2) == 3\n"
            ),
            "from_os_import_system": (
                "from os import system\n"
                "from solution import add\n"
                "def test_bad():\n"
                "    system('echo hi')\n"
                "    assert add(1, 2) == 3\n"
            ),
            "os_execv": (
                "import os\n"
                "from solution import add\n"
                "def test_bad():\n"
                "    os.execv('/bin/true', ['true'])\n"
                "    assert add(1, 2) == 3\n"
            ),
            "path_write_text": (
                "from pathlib import Path\n"
                "from solution import add\n"
                "def test_bad():\n"
                "    Path('x.txt').write_text('x')\n"
                "    assert add(1, 2) == 3\n"
            ),
            "alias_open": (
                "from solution import add\n"
                "my_open = open\n"
                "def test_bad():\n"
                "    assert my_open is not None\n"
                "    assert add(1, 2) == 3\n"
            ),
            "dunder_subclasses": (
                "from solution import add\n"
                "def test_bad():\n"
                "    _ = ().__class__.__base__.__subclasses__()\n"
                "    assert add(1, 2) == 3\n"
            ),
            "from_io_import_open": (
                "from io import open as io_open\n"
                "from solution import add\n"
                "def test_bad():\n"
                "    assert io_open is not None\n"
                "    assert add(1, 2) == 3\n"
            ),
            "traceback_frame_globals": (
                "from solution import add\n"
                "def test_bad():\n"
                "    try:\n"
                "        1 / 0\n"
                "    except ZeroDivisionError as exc:\n"
                "        _ = exc.__traceback__.tb_frame.f_globals\n"
                "    assert add(1, 2) == 3\n"
            ),
            "generator_gi_frame_globals": (
                "from solution import add\n"
                "def test_bad():\n"
                "    _ = (x for x in [1]).gi_frame.f_globals\n"
                "    assert add(1, 2) == 3\n"
            ),
            "from_sys_import_modules": (
                "from sys import modules\n"
                "from solution import add\n"
                "def test_bad():\n"
                "    _ = modules\n"
                "    assert add(1, 2) == 3\n"
            ),
            "sys_modules_os": (
                "import sys\n"
                "from solution import add\n"
                "def test_bad():\n"
                "    _ = sys.modules['os']\n"
                "    assert add(1, 2) == 3\n"
            ),
            "sys_getframe": (
                "import sys\n"
                "from solution import add\n"
                "def test_bad():\n"
                "    _ = sys._getframe(0)\n"
                "    assert add(1, 2) == 3\n"
            ),
            "operator_attrgetter_subclasses": (
                "import operator\n"
                "from solution import add\n"
                "def test_bad():\n"
                "    _ = operator.attrgetter('__subclasses__')\n"
                "    assert add(1, 2) == 3\n"
            ),
            "pytest_importorskip_os": (
                "import pytest\n"
                "from solution import add\n"
                "def test_bad():\n"
                "    _ = pytest.importorskip('os')\n"
                "    assert add(1, 2) == 3\n"
            ),
            "timeit_timeit": (
                "import timeit\n"
                "from solution import add\n"
                "def test_bad():\n"
                "    _ = timeit.timeit('1+1', number=1)\n"
                "    assert add(1, 2) == 3\n"
            ),
            "linecache_getlines": (
                "import linecache\n"
                "from solution import add\n"
                "def test_bad():\n"
                "    _ = linecache.getlines('/etc/passwd')\n"
                "    assert add(1, 2) == 3\n"
            ),
            "import_pickle": (
                "import pickle\n"
                "from solution import add\n"
                "def test_bad():\n"
                "    assert pickle is not None and add(1, 2) == 3\n"
            ),
            "import_marshal": (
                "import marshal\n"
                "from solution import add\n"
                "def test_bad():\n"
                "    assert marshal is not None and add(1, 2) == 3\n"
            ),
            "import_runpy": (
                "import runpy\n"
                "from solution import add\n"
                "def test_bad():\n"
                "    assert runpy is not None and add(1, 2) == 3\n"
            ),
            "import_inspect": (
                "import inspect\n"
                "from solution import add\n"
                "def test_bad():\n"
                "    assert inspect is not None and add(1, 2) == 3\n"
            ),
            "import_posixsubprocess": (
                "import _posixsubprocess\n"
                "from solution import add\n"
                "def test_bad():\n"
                "    assert _posixsubprocess is not None and add(1, 2) == 3\n"
            ),
            "import_ctypes": (
                "import _ctypes\n"
                "from solution import add\n"
                "def test_bad():\n"
                "    assert _ctypes is not None and add(1, 2) == 3\n"
            ),
            "io_open_code": (
                "import io\n"
                "from solution import add\n"
                "def test_bad():\n"
                "    _ = io.open_code('/etc/passwd')\n"
                "    assert add(1, 2) == 3\n"
            ),
        }
        with mock.patch.object(
            sandbox_runner,
            "_run_subprocess",
            side_effect=AssertionError("subprocess should not launch for unsafe code"),
        ):
            for name, code in unsafe_suites.items():
                with self.subTest(pattern=name):
                    self.assertFalse(
                        sandbox_runner.is_safe_stdlib_code(code, allow_pytest=True)
                    )
                    res = sandbox_runner.run_pytest_evaluation(
                        solution_code=solution_code,
                        test_code=code,
                        timeout_sec=3,
                        run_mutation=False,
                    )
                    self.assertFalse(res.passed)
                    self.assertIn("AST safety gate", res.error_summary)

    def test_env_isolation_strips_secrets_and_sets_workdir_home(self) -> None:
        solution_code = (
            "import os\n\n"
            "def inspect_env():\n"
            "    return (\n"
            "        os.environ.get('HF_TOKEN'),\n"
            "        os.environ.get('HUGGING_FACE_HUB_TOKEN'),\n"
            "        os.environ.get('SECRET_TEST_VAR'),\n"
            "        os.environ.get('HOME'),\n"
            "        os.environ.get('TMPDIR'),\n"
            "        os.getcwd(),\n"
            "    )\n"
        )
        test_code = (
            "from solution import inspect_env\n\n"
            "def test_env_isolated():\n"
            "    hf, hf2, secret, home, tmpdir, cwd = inspect_env()\n"
            "    assert hf is None\n"
            "    assert hf2 is None\n"
            "    assert secret is None\n"
            "    assert home == cwd\n"
            "    assert tmpdir == cwd\n"
        )
        with mock.patch.dict(
            os.environ,
            {
                "HF_TOKEN": "secret_hf_token",
                "HUGGING_FACE_HUB_TOKEN": "secret_hub_token",
                "SECRET_TEST_VAR": "top_secret_value",
            },
        ):
            res = sandbox_runner.run_pytest_evaluation(
                solution_code=solution_code,
                test_code=test_code,
                timeout_sec=5,
                run_mutation=False,
            )
        self.assertTrue(res.passed, msg=res.error_summary)
        self.assertEqual(res.line_coverage, 100.0)

    def test_timeout_and_killpg_terminates_child_process(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            pid_file = Path(tmp) / "child.pid"
            solution_code = (
                "import subprocess\n"
                "import sys\n"
                "from pathlib import Path\n\n"
                "def spawn_and_hang():\n"
                "    proc = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(30)'])\n"
                f"    Path({str(pid_file)!r}).write_text(str(proc.pid), encoding='utf-8')\n"
                "    proc.wait()\n"
                "    return 0\n"
            )
            test_code = (
                "from solution import spawn_and_hang\n\n"
                "def test_hang():\n"
                "    assert spawn_and_hang() == 0\n"
            )
            with mock.patch.dict(os.environ, {"SANDBOX_ISOLATION": "rlimit"}):
                res = sandbox_runner.run_pytest_evaluation(
                    solution_code=solution_code,
                    test_code=test_code,
                    timeout_sec=1,
                    run_mutation=False,
                )

            self.assertTrue(res.timed_out)
            self.assertFalse(res.passed)
            self.assertIn("timed out", res.error_summary.lower())
            self.assertTrue(pid_file.exists(), "Child process PID file was not written")

            child_pid = int(pid_file.read_text(encoding="utf-8").strip())

            def _is_dead_or_zombie(pid: int) -> bool:
                stat_path = Path(f"/proc/{pid}/stat")
                if not stat_path.exists():
                    try:
                        os.kill(pid, 0)
                        return False
                    except ProcessLookupError:
                        return True
                try:
                    stat_text = stat_path.read_text(encoding="utf-8", errors="ignore")
                    rparen = stat_text.rfind(")")
                    if rparen != -1 and len(stat_text) > rparen + 2:
                        return stat_text[rparen + 2] in {"Z", "X"}
                except OSError:
                    return True
                return False

            try:
                dead = False
                for _ in range(20):
                    if _is_dead_or_zombie(child_pid):
                        dead = True
                        break
                    time.sleep(0.05)
                self.assertTrue(dead, f"Child process {child_pid} survived killpg")
            finally:
                try:
                    os.kill(child_pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass

    def test_isolation_backend_override_and_bwrap_args_and_rlimit_coverage(self) -> None:
        with mock.patch.dict(os.environ, {"SANDBOX_ISOLATION": "rlimit"}):
            self.assertEqual(sandbox_runner.get_isolation_backend(), "rlimit")
            res = sandbox_runner.run_pytest_evaluation(
                solution_code="def square(x: int) -> int:\n    return x * x\n",
                test_code="from solution import square\n\ndef test_sq():\n    assert square(4) == 16\n",
                timeout_sec=5,
                run_mutation=False,
            )
            self.assertTrue(res.passed)
            self.assertEqual(res.line_coverage, 100.0)

        with mock.patch.dict(os.environ, {"SANDBOX_ISOLATION": "bwrap"}):
            self.assertEqual(sandbox_runner.get_isolation_backend(), "bwrap")

        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("SANDBOX_ISOLATION", None)
            self.assertIn(sandbox_runner.get_isolation_backend(), {"bwrap", "rlimit"})

        args = sandbox_runner._build_bwrap_args(
            Path("/tmp/test_work"), ["pytest", "-q"], "/usr/bin/bwrap"
        )
        self.assertIn("--unshare-net", args)
        self.assertIn("--dev", args)
        self.assertIn("--proc", args)
        self.assertIn("--tmpfs", args)
        self.assertIn("/work", args)
        self.assertIn("--chdir", args)

    def test_zero_assertion_gate_blocks_pass_only_suite(self) -> None:
        res = sandbox_runner.run_pytest_evaluation(
            solution_code="def add(a: int, b: int) -> int:\n    return a + b\n",
            test_code="from solution import add\n\ndef test_empty():\n    add(1, 2)\n",
            timeout_sec=5,
            run_mutation=False,
        )
        self.assertFalse(res.passed)
        self.assertEqual(res.num_assertions, 0)
        self.assertIn("assertions", res.error_summary.lower())

    def test_mutant_binop_removal_and_timeout_and_runtime_error_scoring(self) -> None:
        # '*' must not be mutated to '//' (sequence multiplication trap)
        self.assertEqual(
            sandbox_runner.generate_mutants("def repeat(s, n):\n    return s * n\n"),
            [],
        )

        # Mutant 1 flips `while x == 999` -> `while x != 999` (hits mutant timeout -> killed)
        # Mutant 2 flips `return 1` -> `return 2` (assertion fail -> killed)
        spin_sol = "def spin(x: int) -> int:\n    while x == 999:\n        pass\n    return 1\n"
        spin_test = "from solution import spin\n\ndef test_spin():\n    assert spin(0) == 1\n"
        res_timeout = sandbox_runner.run_pytest_evaluation(
            solution_code=spin_sol,
            test_code=spin_test,
            timeout_sec=5,
            run_mutation=True,
            max_mutants=2,
            mutation_timeout_sec=1,
        )
        self.assertTrue(res_timeout.passed)
        self.assertEqual(res_timeout.mutants_total, 2)
        self.assertEqual(res_timeout.mutants_killed, 2)
        self.assertEqual(res_timeout.mutation_score, 100.0)

        # Mutant flips `if x == 0:` -> `if x != 0:` causing ZeroDivisionError -> killed
        div_sol = (
            "def safe_div(x: int) -> int:\n"
            "    if x == 0:\n"
            "        return 0\n"
            "    return 10 // x\n"
        )
        div_test = "from solution import safe_div\n\ndef test_zero():\n    assert safe_div(0) == 0\n"
        res_err = sandbox_runner.run_pytest_evaluation(
            solution_code=div_sol,
            test_code=div_test,
            timeout_sec=5,
            run_mutation=True,
            max_mutants=1,
            mutation_timeout_sec=2,
        )
        self.assertTrue(res_err.passed)
        self.assertEqual(res_err.mutants_total, 1)
        self.assertEqual(res_err.mutants_killed, 1)

    def test_pytest_approx_assertion_count(self) -> None:
        code = (
            "import pytest\n"
            "from solution import val\n\n"
            "def test_approx():\n"
            "    assert val() == pytest.approx(1.0)\n"
        )
        stats = sandbox_runner.analyze_test_code(code)
        self.assertEqual(stats.num_assertions, 1)

    def test_zero_statements_coverage_edge_case_and_stderr_preservation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cov_path = Path(tmp) / "coverage.json"
            cov_path.write_text(
                json.dumps(
                    {
                        "files": {
                            "solution.py": {
                                "summary": {
                                    "num_statements": 0,
                                    "covered_lines": 0,
                                    "num_branches": 0,
                                    "covered_branches": 0,
                                }
                            }
                        }
                    }
                ),
                encoding="utf-8",
            )
            self.assertEqual(
                sandbox_runner._extract_coverage_metrics(cov_path),
                (0.0, 0.0),
            )

        empty_sol_res = sandbox_runner.run_pytest_evaluation(
            solution_code="# comment only\n",
            test_code="import solution\n\ndef test_mod():\n    assert solution is not None\n",
            timeout_sec=5,
            run_mutation=False,
        )
        self.assertTrue(empty_sol_res.passed)
        self.assertEqual(empty_sol_res.line_coverage, 0.0)
        self.assertEqual(empty_sol_res.branch_coverage, 0.0)

        err_res = sandbox_runner.run_pytest_evaluation(
            solution_code="raise SystemExit(2)\n",
            test_code="from solution import x\n\ndef test_x():\n    assert x == 1\n",
            timeout_sec=5,
            run_mutation=False,
        )
        self.assertFalse(err_res.passed)
        self.assertIn("caught unexpected SystemExit", err_res.error_summary)

        with tempfile.TemporaryDirectory() as tmp:
            rc, _out, err, timed_out = sandbox_runner._run_subprocess(
                [sys.executable, "-c", "import sys; sys.stderr.write('stderr_marker_xyz\\n'); sys.exit(2)"],
                Path(tmp),
                timeout_sec=5,
            )
            self.assertEqual(rc, 2)
            self.assertFalse(timed_out)
            self.assertIn("stderr_marker_xyz", err)


class EvaluatePredictionsComprehensiveTest(unittest.TestCase):
    def test_mutation_denominator_excludes_unmutable_and_macro_micro_consistent(self) -> None:
        records = [
            {
                "id": "mutable_pass",
                "subset": "algo",
                "solution": "def classify(x: int) -> int:\n    return 1 if x > 0 else 0\n",
                "prediction": (
                    "```python\nfrom solution import classify\n\n"
                    "def test_classify():\n"
                    "    assert classify(1) == 1\n"
                    "    assert classify(0) == 0\n"
                    "    assert classify(-1) == 0\n"
                    "```"
                ),
                "latency_sec": 1.0,
                "generated_tokens": 20,
            },
            {
                "id": "mutable_fail",
                "subset": "algo",
                "solution": "def sign(x: int) -> int:\n    return 1 if x >= 0 else -1\n",
                "prediction": (
                    "```python\nfrom solution import sign\n\n"
                    "def test_sign():\n"
                    "    assert sign(1) == 999\n"
                    "```"
                ),
                "latency_sec": 2.0,
                "generated_tokens": 10,
            },
            {
                "id": "unmutable_pass",
                "subset": "algo",
                "solution": "def identity(x):\n    return x\n",
                "prediction": (
                    "```python\nfrom solution import identity\n\n"
                    "def test_identity():\n"
                    "    assert identity(5) == 5\n"
                    "```"
                ),
                "latency_sec": 3.0,
                "generated_tokens": 30,
            },
        ]
        report = evaluate_mod.evaluate_predictions(
            records=records,
            run_name="base_zeroshot",
            timeout_sec=5,
            run_mutation=True,
            max_mutants=5,
            workers=1,
        )
        summary = report["summary"]
        self.assertEqual(summary["num_examples"], 3)
        self.assertEqual(summary["num_mutable_examples"], 2)
        self.assertEqual(summary["pass_rate_pct"], 66.67)
        self.assertEqual(summary["mutation_score_e2e_pct"], 50.0)
        self.assertEqual(summary["mutation_score_passing_pct"], 100.0)

        ex_mutable_pass = report["examples"][0]["metrics"]
        ex_mutable_fail = report["examples"][1]["metrics"]
        ex_unmutable = report["examples"][2]["metrics"]
        self.assertEqual(ex_unmutable["mutants_total"], 0)
        self.assertEqual(ex_mutable_fail["mutation_score"], 0.0)

        total_mutants_fail = len(
            sandbox_runner.generate_mutants(records[1]["solution"], max_mutants=5)
        )
        expected_micro_e2e = round(
            100.0
            * ex_mutable_pass["mutants_killed"]
            / (ex_mutable_pass["mutants_total"] + total_mutants_fail),
            2,
        )
        self.assertEqual(summary["mutation_score_e2e_micro_pct"], expected_micro_e2e)
        self.assertEqual(summary["mutation_score_passing_micro_pct"], 100.0)

    def test_guards_none_predictions(self) -> None:
        report = evaluate_mod.evaluate_predictions(
            records=[
                {
                    "id": "none_pred",
                    "subset": "algo",
                    "solution": "def f():\n    return 1\n",
                    "prediction": None,
                }
            ],
            run_name="none_run",
            run_mutation=False,
        )
        self.assertEqual(report["summary"]["syntax_valid_pct"], 0.0)
        self.assertEqual(report["summary"]["pass_rate_pct"], 0.0)

    def test_safe_thinking_mode_and_outlier_isolation(self) -> None:
        sol_echo = "def echo(s: str) -> str:\n    return s\n"
        valid_literal_pred = (
            "```python\n"
            "from solution import echo\n\n"
            "def test_echo_literal():\n"
            '    assert echo("</think>") == "</think>"\n'
            "```"
        )
        # 1) Unclosed prompt-injected thinking in a thinking run strips cleanly to ""
        res_unclosed = evaluate_mod.evaluate_predictions(
            records=[
                {
                    "id": "t1",
                    "solution": sol_echo,
                    "prediction": "Let me think step by step without closing",
                },
                {
                    "id": "t2",
                    "solution": sol_echo,
                    "prediction": f"thinking trace</think>\n{valid_literal_pred}",
                },
            ],
            run_name="base_thinking",
            run_mutation=False,
        )
        self.assertFalse(res_unclosed["examples"][0]["metrics"]["syntax_valid"])
        self.assertTrue(res_unclosed["examples"][1]["metrics"]["passed"])

        # 2) Outlier <think> in 1 of 4 records does NOT force thinking mode onto non-thinking records
        plain_valid = (
            "from solution import echo\n\n"
            "def test_plain():\n"
            "    assert echo('ok') == 'ok'\n"
        )
        res_outlier = evaluate_mod.evaluate_predictions(
            records=[
                {
                    "id": "r1",
                    "solution": sol_echo,
                    "prediction": f"<think>outlier</think>\n{valid_literal_pred}",
                },
                {"id": "r2", "solution": sol_echo, "prediction": plain_valid},
                {"id": "r3", "solution": sol_echo, "prediction": plain_valid},
                {"id": "r4", "solution": sol_echo, "prediction": plain_valid},
            ],
            run_name="base_zeroshot",
            run_mutation=False,
        )
        self.assertEqual(res_outlier["summary"]["pass_rate_pct"], 100.0)

    def test_workers_parallel_parity_and_multi_file_reference_naming(self) -> None:
        records = [
            {
                "id": f"ex_{i}",
                "subset": "algo",
                "solution": "def inc(x: int) -> int:\n    return x + 1\n",
                "prediction": (
                    "```python\nfrom solution import inc\n\n"
                    f"def test_inc_{i}():\n    assert inc({i}) == {i + 1}\n```"
                ),
            }
            for i in range(3)
        ]
        r1 = evaluate_mod.evaluate_predictions(
            records, run_name="parity", timeout_sec=5, run_mutation=True, max_mutants=2, workers=1
        )
        r2 = evaluate_mod.evaluate_predictions(
            records, run_name="parity", timeout_sec=5, run_mutation=True, max_mutants=2, workers=2
        )
        self.assertEqual(r1["summary"], r2["summary"])
        self.assertEqual(
            [e["id"] for e in r1["examples"]],
            [e["id"] for e in r2["examples"]],
        )
        self.assertEqual(r1["examples"], r2["examples"])

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            results_dir = root / "results"
            results_dir.mkdir()
            sentinel = results_dir / "reference_gold_metrics.json"
            sentinel.write_text('{"sentinel": true}', encoding="utf-8")

            cfg_path = root / "config.yaml"
            cfg_path.write_text(
                f"evaluation:\n  results_dir: {results_dir}\n  pytest_timeout_sec: 5\n  max_mutants_per_problem: 2\n  max_workers: 1\n",
                encoding="utf-8",
            )
            f1 = root / "split_a.jsonl"
            f2 = root / "split_b.jsonl"
            row = {
                "id": "ref_1",
                "subset": "algo",
                "solution": "def inc(x: int) -> int:\n    return x + 1\n",
                "reference_test": "from solution import inc\n\ndef test_inc():\n    assert inc(1) == 2\n",
            }
            f1.write_text(json.dumps(row) + "\n", encoding="utf-8")
            f2.write_text(json.dumps(row) + "\n", encoding="utf-8")

            argv = [
                "scripts.evaluate",
                "--config",
                str(cfg_path),
                "--predictions",
                str(f1),
                str(f2),
                "--reference",
                "--no-mutation",
                "--output-md",
                str(results_dir / "summary.md"),
            ]
            with mock.patch.object(sys, "argv", argv), redirect_stdout(io.StringIO()):
                evaluate_mod.main()

            self.assertEqual(sentinel.read_text(encoding="utf-8"), '{"sentinel": true}')
            self.assertTrue((results_dir / "reference_gold_split_a_metrics.json").exists())
            self.assertTrue((results_dir / "reference_gold_split_b_metrics.json").exists())


class PromptsAndGeneratePredictionsComprehensiveTest(unittest.TestCase):
    def test_decode_and_strip_thinking_with_prompt_injected_open_tag(self) -> None:
        class _Tok:
            all_special_tokens = ["<|end_of_text|>", "<think>", "</think>"]

            def __init__(self, text_map: dict[int, str]) -> None:
                self.text_map = text_map

            def decode(self, tokens, skip_special_tokens: bool = False) -> str:
                return "".join(self.text_map[int(t)] for t in tokens)

        tok = _Tok({1: "step 1 reasoning", 2: "</think>", 3: "\ndef test_ok(): pass", 4: "<|end_of_text|>"})
        decoded = generate_predictions.decode_generated_tokens(
            tok, [1, 2, 3, 4], enable_thinking=True
        )
        self.assertTrue(decoded.startswith("<think>\n"))
        self.assertEqual(decoded, "<think>\nstep 1 reasoning</think>\ndef test_ok(): pass")

        # Already has <think>: must not double-prepend
        tok2 = _Tok({1: "<think>already", 2: "</think>ok"})
        self.assertEqual(
            generate_predictions.decode_generated_tokens(tok2, [1, 2], enable_thinking=True),
            "<think>already</think>ok",
        )

        # Unclosed prompt-injected trace strips to "" when thinking_mode=True
        self.assertEqual(
            prompts.strip_thinking_blocks("unclosed reasoning only", thinking_mode=True),
            "",
        )
        # Closed prompt-injected trace preserves code block
        self.assertEqual(
            prompts.extract_python_code(
                "reasoning</think>\n```python\nfrom solution import f\ndef test_a():\n    assert f() == 1\n```",
                thinking_mode=True,
            ),
            "from solution import f\ndef test_a():\n    assert f() == 1",
        )
        # Literal </think> and <think>...</think> inside non-thinking fenced block survive
        fenced_literal = (
            '```python\nfrom solution import f\n'
            'def test_a():\n'
            '    assert f("<think>x</think>") == "<think>x</think>"\n'
            '    assert f("</think>") == "</think>"\n'
            '```'
        )
        extracted_lit = prompts.extract_python_code(fenced_literal, thinking_mode=False)
        self.assertIn('"<think>x</think>"', extracted_lit)
        self.assertIn('"</think>"', extracted_lit)

    def test_fences_and_inline_backticks_inside_think_blocks(self) -> None:
        final_code = "from solution import add\ndef test_final():\n    assert add(1, 2) == 3"
        # (a) Complete draft ```python ... ``` inside <think>...</think>
        body_with_complete_fence = (
            "Drafting first attempt:\n"
            "```python\n"
            "from solution import add\n"
            "def test_draft():\n"
            "    assert add(0, 0) == 0\n"
            "```\n"
            "Wait, let's refine.\n"
            "</think>\n"
            f"```python\n{final_code}\n```"
        )
        # (b) Unclosed inline ```python mention inside <think>...</think>
        body_with_unclosed_fence = (
            "Remember to format output with ```python fence rather than plain text.\n"
            "</think>\n"
            f"```python\n{final_code}\n```"
        )
        for label, body in (
            ("complete_fence_in_think", body_with_complete_fence),
            ("unclosed_inline_fence_in_think", body_with_unclosed_fence),
        ):
            with self.subTest(label=label, thinking_mode=True):
                stripped = prompts.strip_thinking_blocks(body, thinking_mode=True)
                self.assertNotIn("test_draft", stripped)
                self.assertNotIn("</think>", stripped)
                self.assertEqual(
                    prompts.extract_python_code(body, thinking_mode=True),
                    final_code,
                )

            explicit_body = "<think>\n" + body
            with self.subTest(label=label, thinking_mode=False):
                stripped = prompts.strip_thinking_blocks(explicit_body, thinking_mode=False)
                self.assertNotIn("test_draft", stripped)
                self.assertNotIn("</think>", stripped)
                self.assertEqual(
                    prompts.extract_python_code(explicit_body, thinking_mode=False),
                    final_code,
                )

    def test_multi_block_prefers_assertion_bearing_over_longer_zero_assertion(self) -> None:
        raw = (
            "```python\n"
            "from solution import add\n\n"
            "def test_placeholder_with_very_long_comment_and_no_assertions():\n"
            "    # " + ("x" * 120) + "\n"
            "    _ = add(1, 2)\n"
            "    pass\n"
            "```\n\n"
            "```python\n"
            "from solution import add\n\n"
            "def test_add():\n"
            "    assert add(2, 3) == 5\n"
            "```\n"
        )
        extracted = prompts.extract_python_code(raw)
        self.assertIn("assert add(2, 3) == 5", extracted)
        self.assertNotIn("test_placeholder_with_very_long_comment_and_no_assertions", extracted)

    def test_pytest_fence_and_multi_block_selection(self) -> None:
        closed = "```pytest\nfrom solution import add\ndef test_a():\n    assert add(1, 2) == 3\n```"
        self.assertEqual(
            prompts.extract_python_code(closed),
            "from solution import add\ndef test_a():\n    assert add(1, 2) == 3",
        )

        truncated = "```pytest\nfrom solution import add\ndef test_a():\n    assert add(1, 2) == 3"
        self.assertEqual(
            prompts.extract_python_code(truncated),
            "from solution import add\ndef test_a():\n    assert add(1, 2) == 3",
        )

        multi = (
            "Example solution:\n"
            "```python\n"
            "def helper_only():\n"
            "    return 42\n"
            "```\n\n"
            "Actual test suite:\n"
            "```pytest\n"
            "from solution import add\n\n"
            "def test_add():\n"
            "    assert add(2, 3) == 5\n"
            "```\n"
        )
        extracted = prompts.extract_python_code(multi)
        self.assertIn("from solution import add", extracted)
        self.assertIn("def test_add():", extracted)

    def test_target_symbols_empty_list_and_normalize_summary_idempotent(self) -> None:
        prompt_empty_syms = prompts.build_user_prompt(
            "def foo():\n    return 1\n", target_symbols=[]
        )
        self.assertNotIn("Target symbol(s):", prompt_empty_syms)

        prompt_none_syms = prompts.build_user_prompt(
            "def foo():\n    return 1\n", target_symbols=None
        )
        self.assertIn("Target symbol(s): `foo`", prompt_none_syms)

        self.assertEqual(prompts.normalize_problem_summary(None), "")
        self.assertEqual(prompts.normalize_problem_summary("   \n\t "), "")
        self.assertEqual(prompts.normalize_problem_summary("abcdef", max_chars=3), "abc")

        raw_q = "  Compute   the   sum \n\t of  a   very   long   list   of   integers.  "
        once = prompts.normalize_problem_summary(raw_q, max_chars=25)
        twice = prompts.normalize_problem_summary(once, max_chars=25)
        self.assertEqual(once, twice)
        self.assertLessEqual(len(once), 25)
        self.assertTrue(once.endswith("..."))

    def test_build_inference_messages_zero_shot_parity(self) -> None:
        rec = {
            "solution": "def f(x):\n    return x\n",
            "target_symbols": ["f"],
            "problem_summary": "Identity function.",
            "messages": [
                {"role": "system", "content": "custom system"},
                {"role": "user", "content": "exact stored user prompt"},
                {"role": "assistant", "content": "```python\npass\n```"},
            ],
        }
        zero_shot = generate_predictions.build_inference_messages(rec, few_shot=False)
        self.assertEqual(zero_shot, rec["messages"][:-1])

        few_shot = generate_predictions.build_inference_messages(rec, few_shot=True)
        self.assertEqual(
            [m["role"] for m in few_shot],
            ["system", "user", "assistant", "user"],
        )

    def test_generation_kwargs_temperature_and_token_counting_and_sanitize_and_dotenv(self) -> None:
        model = SimpleNamespace(generation_config=SimpleNamespace(eos_token_id=10))
        tok = SimpleNamespace(eos_token_id=10, pad_token_id=10)

        greedy = generate_predictions.build_generation_kwargs(
            model, tok, max_new_tokens=128, temperature=0.0
        )
        self.assertFalse(greedy["do_sample"])
        self.assertNotIn("temperature", greedy)

        sampled = generate_predictions.build_generation_kwargs(
            model, tok, max_new_tokens=128, temperature=0.4
        )
        self.assertTrue(sampled["do_sample"])
        self.assertEqual(sampled["temperature"], 0.4)

        for bad_temp in (-0.1, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                generate_predictions.build_generation_kwargs(
                    model, tok, max_new_tokens=128, temperature=bad_temp
                )

        # pad_token_id == eos_token_id: counts up to and including first EOS
        self.assertEqual(
            generate_predictions.count_generated_tokens(
                [5, 6, 7, 10, 10, 10], eos_token_ids=10, pad_token_id=10
            ),
            4,
        )
        self.assertEqual(
            generate_predictions.count_generated_tokens(
                [5, 6, 10, 10], eos_token_ids=[20, 10], pad_token_id=10
            ),
            3,
        )

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            out = root / "preds.jsonl"
            out.write_text(
                '{"id": "a", "v": 1}\n'
                "{corrupt\n"
                '{"id": "a", "v": 2}\n'
                '{"id": "b", "v": 3}',
                encoding="utf-8",
            )
            generate_predictions._sanitize_existing_jsonl(out)
            sanitized = generate_predictions.load_jsonl(out)
            self.assertEqual(sanitized, [{"id": "a", "v": 1}, {"id": "b", "v": 3}])
            self.assertTrue(out.read_text(encoding="utf-8").endswith("\n"))

            env_file = root / ".env"
            env_file.write_text(
                "# comment\n"
                "export TEST_DOTENV_A='val_a'\n"
                'TEST_DOTENV_B="val_b"\n'
                "TEST_DOTENV_PRE=from_file\n",
                encoding="utf-8",
            )
            with mock.patch.dict(os.environ, {"TEST_DOTENV_PRE": "from_env"}, clear=False):
                os.environ.pop("TEST_DOTENV_A", None)
                os.environ.pop("TEST_DOTENV_B", None)
                prompts.load_dotenv(env_file)
                self.assertEqual(os.environ.get("TEST_DOTENV_A"), "val_a")
                self.assertEqual(os.environ.get("TEST_DOTENV_B"), "val_b")
                self.assertEqual(os.environ.get("TEST_DOTENV_PRE"), "from_env")


class PrepareDatasetComprehensiveTest(unittest.TestCase):
    def test_verify_candidate_prompt_parity_import_solution_and_budget_gate(self) -> None:
        sol = "def double(x: int) -> int:\n    return x * 2\n"
        test_import_sol = (
            "import solution\n\n"
            "def test_double_pos():\n"
            "    assert solution.double(3) == 6\n\n"
            "def test_double_zero():\n"
            "    assert solution.double(0) == 0\n\n"
            "def test_double_neg():\n"
            "    assert solution.double(-2) == -4\n"
        )
        long_q = "  Compute   " + ("word " * 100)
        fp = prepare_dataset.ast_fingerprint(sol)

        # 9-tuple compatibility + `import solution` + normalized summary parity
        status9, rec9 = prepare_dataset.verify_candidate(
            (fp, "algo", ["double"], long_q, sol, test_import_sol, 5, 3, 85.0)
        )
        self.assertEqual(status9, "ok")
        assert rec9 is not None
        self.assertLessEqual(len(rec9["problem_summary"]), 300)
        self.assertIn(f"Specification summary: {rec9['problem_summary']}", rec9["messages"][1]["content"])

        # 11-tuple with tight max_combined_chars rejects BEFORE sandbox execution
        with mock.patch.object(
            prepare_dataset,
            "run_pytest_evaluation",
            side_effect=AssertionError("should reject token budget before sandbox"),
        ):
            status11, rec11 = prepare_dataset.verify_candidate(
                (fp, "algo", ["double"], long_q, sol, test_import_sol, 5, 3, 85.0, 120, 100)
            )
            self.assertEqual((status11, rec11), ("exceeds_token_budget", None))

    def test_cache_config_hash_resume_mismatch_and_provenance(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            processed = root / "processed"
            cfg_path = root / "config.yaml"

            def write_cfg(min_cov: float, train_size: int, val_size: int) -> dict:
                cfg = {
                    "project": {"name": "test", "seed": 42},
                    "model": {"max_seq_length": 2048},
                    "dataset": {
                        "source_dataset": "fake/kodcode",
                        "source_split": "train",
                        "train_size": train_size,
                        "val_size": val_size,
                        "test_size": 0,
                        "max_candidates": 50,
                        "shuffle_buffer_size": 10,
                        "workers": 1,
                        "min_line_coverage": min_cov,
                        "min_test_functions": 1,
                        "max_solution_chars": 3500,
                        "max_test_chars": 4500,
                        "max_problem_summary_chars": 300,
                        "pytest_timeout_sec": 5,
                        "processed_dir": str(processed),
                        "train_file": str(processed / "train.jsonl"),
                        "val_file": str(processed / "val.jsonl"),
                        "test_file": str(processed / "test.jsonl"),
                    },
                }
                cfg_path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
                return cfg

            sol_a = "def add_one(x: int) -> int:\n    return x + 1\n"
            test_a = "from solution import add_one\ndef test_a():\n    assert add_one(1) == 2\n"
            sol_b = "def sub_one(x: int) -> int:\n    return x - 1\n"
            test_b = "from solution import sub_one\ndef test_b():\n    assert sub_one(2) == 1\n"
            sol_bad = "def bad(x: int) -> int:\n    return x\n"
            test_bad = "from solution import bad\ndef test_bad():\n    assert bad(1) == 999\n"

            class _FakeStream(list):
                def shuffle(self, seed=42, buffer_size=5000):
                    return self

            stream1 = _FakeStream(
                [
                    {"solution": sol_bad, "test": test_bad, "question": "qbad", "subset": "algo", "style": "pytest"},
                    {"solution": sol_a, "test": test_a, "question": "qa", "subset": "algo", "style": "pytest"},
                    {"solution": sol_a, "test": test_a, "question": "qa_dup", "subset": "algo", "style": "pytest"},
                ]
            )
            cfg1 = write_cfg(85.0, train_size=1, val_size=0)
            h1 = prepare_dataset.compute_curation_config_hash(cfg1)

            with mock.patch("datasets.load_dataset", return_value=stream1), mock.patch.object(
                sys, "argv", ["scripts.prepare_dataset", "--config", str(cfg_path), "--workers", "1"]
            ), redirect_stdout(io.StringIO()):
                prepare_dataset.main()

            meta_path = processed / ".verified_cache.meta.jsonl"
            summary_path = processed / "dataset_summary.json"
            self.assertTrue(meta_path.exists())
            meta1 = json.loads(meta_path.read_text(encoding="utf-8").splitlines()[0])
            self.assertEqual(meta1["config_hash"], h1)
            self.assertEqual(meta1["reject_reasons"].get("pytest_failed"), 1)
            self.assertEqual(meta1["ast_duplicates_skipped"], 1)

            summary1 = json.loads(summary_path.read_text(encoding="utf-8"))
            for key in (
                "source_split",
                "seed",
                "min_line_coverage",
                "min_test_functions",
                "max_seq_length",
                "ast_duplicates_skipped",
                "subset_distribution_train",
                "subset_distribution_val",
                "subset_distribution_test",
                "config_hash",
            ):
                self.assertIn(key, summary1)

            # Resume with same hash: preserves prior reject_reasons and adds sol_b
            write_cfg(85.0, train_size=1, val_size=1)
            stream2 = _FakeStream(
                [
                    {"solution": sol_b, "test": test_b, "question": "qb", "subset": "algo", "style": "pytest"},
                ]
            )
            with mock.patch("datasets.load_dataset", return_value=stream2), mock.patch.object(
                sys, "argv", ["scripts.prepare_dataset", "--config", str(cfg_path), "--workers", "1"]
            ), redirect_stdout(io.StringIO()):
                prepare_dataset.main()

            summary2 = json.loads(summary_path.read_text(encoding="utf-8"))
            self.assertEqual(summary2["train_count"] + summary2["val_count"], 2)
            self.assertEqual(summary2["reject_reasons"].get("pytest_failed"), 1)
            self.assertEqual(summary2["ast_duplicates_skipped"], 1)

            # Resume with changed min_line_coverage: config_hash mismatch rebuilds cache fresh
            cfg3 = write_cfg(90.0, train_size=1, val_size=0)
            h3 = prepare_dataset.compute_curation_config_hash(cfg3)
            self.assertNotEqual(h1, h3)
            stream3 = _FakeStream(
                [
                    {"solution": sol_b, "test": test_b, "question": "qb", "subset": "algo", "style": "pytest"},
                ]
            )
            with mock.patch("datasets.load_dataset", return_value=stream3), mock.patch.object(
                sys, "argv", ["scripts.prepare_dataset", "--config", str(cfg_path), "--workers", "1"]
            ), redirect_stdout(io.StringIO()):
                prepare_dataset.main()

            summary3 = json.loads(summary_path.read_text(encoding="utf-8"))
            self.assertEqual(summary3["config_hash"], h3)
            self.assertEqual(summary3["reject_reasons"], {})
            cached_after_rebuild, _ = prepare_dataset.load_verified_cache(
                processed / ".verified_cache.jsonl"
            )
            self.assertEqual(len(cached_after_rebuild), 1)
            self.assertIn("sub_one", cached_after_rebuild[0]["solution"])


class TrainColabAndRunnerComprehensiveTest(unittest.TestCase):
    def test_drive_mount_resolve_and_pruning(self) -> None:
        with mock.patch("os.path.ismount", return_value=False):
            self.assertFalse(
                train_colab.is_drive_mounted(Path("/content/drive/MyDrive/ckpts"))
            )
            self.assertTrue(train_colab.is_drive_mounted(Path("/tmp/local_ckpts")))
            with self.assertRaises(RuntimeError):
                train_colab.resolve_checkpoint_path(
                    "/content/drive/MyDrive/ckpts/checkpoint-50",
                    Path("/tmp/out"),
                    Path("/content/drive/MyDrive/ckpts"),
                )

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            out_dir = root / "out"
            drive_dir = root / "drive"
            out_dir.mkdir()
            drive_dir.mkdir()
            for step in (10, 20, 30, 40):
                (drive_dir / f"checkpoint-{step}").mkdir()
            removed = train_colab._prune_drive_checkpoints(drive_dir, save_total_limit=2)
            self.assertEqual(
                {p.name for p in removed}, {"checkpoint-10", "checkpoint-20"}
            )
            remaining = sorted(p.name for p in drive_dir.iterdir())
            self.assertEqual(remaining, ["checkpoint-30", "checkpoint-40"])

            # Verify Drive checkpoint auto-resume is skipped when Drive is unmounted
            (out_dir / "checkpoint-15").mkdir()
            with mock.patch.object(train_colab, "is_drive_mounted", side_effect=lambda p: p != drive_dir):
                resolved = train_colab.resolve_checkpoint_path("auto", out_dir, drive_dir)
                self.assertEqual(resolved, str(out_dir / "checkpoint-15"))

    def test_build_sft_config_validation_and_warmup_int_fallback(self) -> None:
        fake_torch = ModuleType("torch")
        fake_torch.cuda = SimpleNamespace(
            is_available=lambda: False,
            is_bf16_supported=lambda: False,
        )

        class _StubSFTConfig:
            def __init__(
                self,
                *,
                output_dir: str,
                num_train_epochs: float,
                max_steps: int,
                per_device_train_batch_size: int,
                per_device_eval_batch_size: int,
                gradient_accumulation_steps: int,
                learning_rate: float,
                lr_scheduler_type: str,
                weight_decay: float,
                max_grad_norm: float,
                logging_steps: int,
                eval_steps: int,
                save_steps: int,
                save_total_limit: int,
                bf16: bool,
                fp16: bool,
                optim: str,
                gradient_checkpointing: bool,
                gradient_checkpointing_kwargs: dict,
                load_best_model_at_end: bool,
                metric_for_best_model: str,
                greater_is_better: bool,
                report_to: str,
                seed: int,
                save_strategy: str,
                warmup_steps: int = 0,
                eval_strategy: str = "steps",
                max_length: int = 2048,
                completion_only_loss: bool = True,
                packing: bool = False,
            ) -> None:
                self.kwargs = locals()

        fake_trl = ModuleType("trl")
        fake_trl.SFTConfig = _StubSFTConfig

        cfg = yaml.safe_load((REPO_ROOT / "config.yaml").read_text(encoding="utf-8"))
        with mock.patch.dict(sys.modules, {"torch": fake_torch, "trl": fake_trl}):
            # 3-arg compatibility + int warmup_steps fallback
            sft_3 = train_colab.build_sft_config(cfg, Path("/tmp/out"), 20)
            self.assertIs(type(sft_3.kwargs["warmup_steps"]), int)
            self.assertEqual(sft_3.kwargs["warmup_steps"], 1)

            sft_epoch = train_colab.build_sft_config(
                cfg, Path("/tmp/out"), -1, num_train_examples=640
            )
            self.assertIs(type(sft_epoch.kwargs["warmup_steps"]), int)
            self.assertGreater(sft_epoch.kwargs["warmup_steps"], 0)

            bad_cfg = json.loads(json.dumps(cfg))
            bad_cfg["training"]["eval_steps"] = 20
            bad_cfg["training"]["save_steps"] = 30
            with self.assertRaisesRegex(ValueError, "multiple"):
                train_colab.build_sft_config(bad_cfg, Path("/tmp/out"), 20)

            zero_eval_cfg = json.loads(json.dumps(cfg))
            zero_eval_cfg["training"]["eval_steps"] = 0
            with self.assertRaises(ValueError):
                train_colab.build_sft_config(zero_eval_cfg, Path("/tmp/out"), 20)

    def test_build_prompt_completion_dataset_enable_thinking(self) -> None:
        class _GraniteThinkingTokenizer:
            eos_token = "<|end_of_text|>"

            def apply_chat_template(
                self,
                messages: list[dict[str, str]],
                tokenize: bool = False,
                add_generation_prompt: bool = False,
                enable_thinking: bool = False,
            ) -> str:
                parts = [f"<{m['role']}>{m['content']}<end>" for m in messages]
                if add_generation_prompt:
                    suffix = "<assistant><think>\n" if enable_thinking else "<assistant>"
                    parts.append(suffix)
                elif enable_thinking and messages[-1]["role"] == "assistant":
                    # Simulate Granite chat_template.jinja injecting <think></think> when closing turn
                    parts[-1] = f"<assistant><think></think>{messages[-1]['content']}<end>"
                return "".join(parts)

        tok = _GraniteThinkingTokenizer()
        records = [
            {
                "messages": [
                    {"role": "system", "content": "sys"},
                    {"role": "user", "content": "usr"},
                    {"role": "assistant", "content": "def test_a(): assert True"},
                ]
            },
            {
                "messages": [
                    {"role": "system", "content": "sys"},
                    {"role": "user", "content": "usr"},
                    {"role": "assistant", "content": "<think>\nplan</think>\ndef test_b(): assert True"},
                ]
            },
        ]
        with redirect_stdout(io.StringIO()):
            ds = train_colab.build_prompt_completion_dataset(
                records, tok, enable_thinking=True
            )
        self.assertTrue(ds[0]["prompt"].endswith("<think>\n"))
        self.assertTrue(ds[0]["completion"].startswith("</think>\n"))
        self.assertTrue(ds[0]["completion"].endswith("<|end_of_text|>"))
        self.assertEqual(
            ds[1]["completion"], "plan</think>\ndef test_b(): assert True<|end_of_text|>"
        )

    def test_run_on_colab_sh_and_notebook_static_checks(self) -> None:
        sh_path = REPO_ROOT / "scripts" / "run_on_colab.sh"
        bash_res = subprocess.run(
            ["bash", "-n", str(sh_path)], capture_output=True, text=True, check=False
        )
        self.assertEqual(bash_res.returncode, 0, msg=bash_res.stderr)

        sh_text = sh_path.read_text(encoding="utf-8")
        cfg = yaml.safe_load((REPO_ROOT / "config.yaml").read_text(encoding="utf-8"))
        self.assertFalse(cfg["colab"]["enable_drive_mount"])
        self.assertIn('if [[ "$ENABLE_DRIVE_MOUNT" == "true" ]]; then', sh_text)
        self.assertIn("mktemp", sh_text)
        self.assertIn("trap cleanup EXIT", sh_text)
        self.assertIn("--exclude='__pycache__' --exclude='*.pyc'", sh_text)
        self.assertIn("def run_live(", sh_text)
        self.assertIn('"mountpoint", "-q", "/content/drive"', sh_text)

        nb_path = REPO_ROOT / "notebooks" / "granite_pytest_finetune.ipynb"
        nb_data = json.loads(nb_path.read_text(encoding="utf-8"))
        self.assertNotIn("<your-hf-username>", nb_path.read_text(encoding="utf-8"))
        for idx, cell in enumerate(nb_data["cells"]):
            if cell["cell_type"] != "code":
                continue
            src = "".join(cell["source"])
            ast.parse(src, filename=f"{nb_path.name}:cell_{idx}")
            for line in src.splitlines():
                self.assertFalse(
                    re.match(r"^\s*!", line),
                    msg=f"IPython bang magic found in cell {idx}: {line}",
                )


class ExportModelComprehensiveTest(unittest.TestCase):
    def test_export_model_help_succeeds_without_torch(self) -> None:
        proc = subprocess.run(
            [sys.executable, "-B", "-m", "scripts.export_model", "--help"],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, msg=proc.stderr)
        self.assertIn("--merge-local-dir", proc.stdout)

        import_check = subprocess.run(
            [
                sys.executable,
                "-B",
                "-c",
                "import sys, scripts.export_model; assert 'torch' not in sys.modules",
            ],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(import_check.returncode, 0, msg=import_check.stderr)

    def test_generate_model_card_variants_headings_and_cfg_parameterization(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            bench_md = Path(tmp) / "benchmark_summary.md"
            bench_md.write_text(
                "# Benchmark Results — Title\n\n## Details\n\n| Run | Pass |\n| :--- | ---: |\n| `a` | 90.0% |\n",
                encoding="utf-8",
            )
            cfg = {
                "model": {"train_enable_thinking": False},
                "lora": {"r": 32, "lora_alpha": 64, "target_modules": "q_proj,v_proj"},
                "dataset": {"source_dataset": "Custom/Dataset", "min_line_coverage": 92.5},
                "training": {"bnb_4bit_quant_type": "fp4", "use_4bit_qlora": True},
                "generation": {"max_new_tokens": 768},
            }

            peft_card = export_model.generate_model_card(
                "obaida-albitar/test-model",
                "ibm-granite/granite-4.2-3b",
                bench_md,
                merged=False,
                cfg=cfg,
            )
            self.assertIn("library_name: peft", peft_card)
            self.assertIn("PeftModel.from_pretrained", peft_card)
            self.assertIn("enable_thinking=False", peft_card)
            self.assertIn("r=32", peft_card)
            self.assertIn("lora_alpha=64", peft_card)
            self.assertIn("Custom/Dataset", peft_card)
            self.assertIn(">=92.5%", peft_card)
            self.assertIn("max_new_tokens=768", peft_card)
            # No nested H1/H2 inside ## Evaluation Results
            eval_body = peft_card.split("## Evaluation Results", 1)[1].split("## Quick Usage", 1)[0]
            self.assertNotRegex(eval_body, r"(?m)^#{1,2}\s+")
            self.assertIn("### Details", eval_body)

            merged_card = export_model.generate_model_card(
                "obaida-albitar/test-model",
                "ibm-granite/granite-4.2-3b",
                bench_md,
                merged=True,
                cfg=cfg,
            )
            self.assertIn("library_name: transformers", merged_card)
            self.assertIn("AutoModelForCausalLM.from_pretrained", merged_card)
            self.assertNotIn("PeftModel.from_pretrained", merged_card)
            self.assertIn("enable_thinking=False", merged_card)

    def test_export_main_ignore_patterns_and_private_config_wiring(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            adapter_dir = root / "adapter"
            adapter_dir.mkdir()
            bench_md = root / "bench.md"
            bench_md.write_text("# Benchmark\n\n| Run | Pass |\n| :--- | ---: |\n| `a` | 90% |\n", encoding="utf-8")
            cfg_path = root / "config.yaml"
            cfg_path.write_text(
                yaml.safe_dump(
                    {
                        "model": {
                            "base_model_id": "ibm-granite/granite-4.2-3b",
                            "hub_model_id": "obaida-albitar/test-repo",
                        },
                        "export": {
                            "adapter_dir": str(adapter_dir),
                            "benchmark_md": str(bench_md),
                            "hub_private": True,
                            "ignore_patterns": ["training_args.bin", "*.tmp"],
                        },
                    }
                ),
                encoding="utf-8",
            )

            mock_api = mock.MagicMock()
            with mock.patch("huggingface_hub.HfApi", return_value=mock_api), mock.patch.object(
                sys,
                "argv",
                ["scripts.export_model", "--config", str(cfg_path), "--push"],
            ), redirect_stdout(io.StringIO()):
                export_model.main()

            self.assertTrue((adapter_dir / "README.md").exists())
            mock_api.create_repo.assert_called_once_with(
                repo_id="obaida-albitar/test-repo",
                exist_ok=True,
                private=True,
                repo_type="model",
            )
            mock_api.upload_folder.assert_called_once_with(
                folder_path=str(adapter_dir),
                repo_id="obaida-albitar/test-repo",
                commit_message="Upload fine-tuned Granite 4.2 3B pytest generator",
                ignore_patterns=["training_args.bin", "*.tmp"],
            )


if __name__ == "__main__":
    unittest.main()
