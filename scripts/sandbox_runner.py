"""Sandboxed pytest execution, coverage measurement, and AST mutation testing."""

from __future__ import annotations

import ast
import copy
import functools
import json
import os
import shutil
import signal
import subprocess
import sys
import tempfile
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

try:
    import resource
except ImportError:  # pragma: no cover - non-POSIX platforms
    resource = None  # type: ignore[assignment]

# Disallowed imports / calls when curating self-contained unit-test problems
BLOCKED_MODULES = {
    "_pickle",
    "asyncio",
    "bdb",
    "builtins",
    "cProfile",
    "code",
    "codeop",
    "concurrent",
    "ctypes",
    "dbm",
    "ensurepip",
    "faulthandler",
    "fcntl",
    "ftplib",
    "gc",
    "getpass",
    "glob",
    "grp",
    "http",
    "imaplib",
    "importlib",
    "inspect",
    "linecache",
    "marshal",
    "mmap",
    "modulefinder",
    "multiprocessing",
    "nt",
    "os",
    "pathlib",
    "pdb",
    "pickle",
    "pip",
    "pkgutil",
    "platform",
    "poplib",
    "posix",
    "profile",
    "pstats",
    "pty",
    "pwd",
    "resource",
    "runpy",
    "shelve",
    "shlex",
    "shutil",
    "signal",
    "smtplib",
    "socket",
    "socketserver",
    "sqlite3",
    "ssl",
    "subprocess",
    "sysconfig",
    "tarfile",
    "telnetlib",
    "tempfile",
    "termios",
    "threading",
    "timeit",
    "tracemalloc",
    "tty",
    "types",
    "urllib",
    "venv",
    "webbrowser",
    "xmlrpc",
    "zipfile",
}

BLOCKED_CALL_NAMES = {
    "__import__",
    "_current_frames",
    "_getframe",
    "attrgetter",
    "breakpoint",
    "compile",
    "delattr",
    "eval",
    "exec",
    "getattr",
    "getline",
    "getlines",
    "globals",
    "importorskip",
    "input",
    "locals",
    "methodcaller",
    "open",
    "open_code",
    "setattr",
    "vars",
}

BLOCKED_ATTR_NAMES = {
    "FileIO",
    "__base__",
    "__bases__",
    "__builtins__",
    "__class__",
    "__closure__",
    "__code__",
    "__dict__",
    "__func__",
    "__globals__",
    "__import__",
    "__mro__",
    "__self__",
    "__subclasses__",
    "__traceback__",
    "__wrapped__",
    "_current_frames",
    "_getframe",
    "ag_code",
    "ag_frame",
    "attrgetter",
    "cr_code",
    "cr_frame",
    "execle",
    "execl",
    "execlp",
    "execv",
    "execve",
    "execvp",
    "execvpe",
    "f_back",
    "f_builtins",
    "f_code",
    "f_globals",
    "f_locals",
    "fork",
    "forkpty",
    "getline",
    "getlines",
    "gi_code",
    "gi_frame",
    "import_module",
    "importorskip",
    "kill",
    "killpg",
    "methodcaller",
    "modules",
    "open",
    "open_code",
    "popen",
    "remove",
    "rmdir",
    "spawnl",
    "spawnle",
    "spawnlp",
    "spawnlpe",
    "spawnv",
    "spawnve",
    "spawnvp",
    "spawnvpe",
    "system",
    "tb_frame",
    "tb_next",
    "unlink",
    "write_bytes",
    "write_text",
}


@dataclass
class StaticTestStats:
    syntax_valid: bool
    imports_solution: bool
    num_test_functions: int
    num_assertions: int
    error: str | None = None


@dataclass
class ExecutionResult:
    syntax_valid: bool = False
    imports_solution: bool = False
    num_test_functions: int = 0
    num_assertions: int = 0
    passed: bool = False
    timed_out: bool = False
    return_code: int = -1
    line_coverage: float = 0.0
    branch_coverage: float = 0.0
    mutants_total: int = 0
    mutants_killed: int = 0
    mutation_score: float = 0.0
    error_summary: str = ""
    extra: dict[str, object] = field(default_factory=dict)


def is_safe_stdlib_code(source_code: str, allow_pytest: bool = False) -> bool:
    """Return True if `source_code` parses cleanly and only uses safe stdlib modules."""
    try:
        tree = ast.parse(source_code)
    except SyntaxError:
        return False

    allowed_modules = set(sys.stdlib_module_names) | {"solution"}
    if allow_pytest:
        allowed_modules.add("pytest")

    blocked_import_names = BLOCKED_CALL_NAMES | BLOCKED_ATTR_NAMES

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                top = alias.name.split(".")[0]
                if top.startswith("_") or top in BLOCKED_MODULES or top not in allowed_modules:
                    return False
        elif isinstance(node, ast.ImportFrom):
            if node.level > 0 or not node.module:
                return False
            top = node.module.split(".")[0]
            if top.startswith("_") or top in BLOCKED_MODULES or top not in allowed_modules:
                return False
            if any(alias.name in blocked_import_names for alias in node.names):
                return False
        elif isinstance(node, ast.Name):
            if node.id in BLOCKED_CALL_NAMES:
                return False
        elif isinstance(node, ast.Attribute):
            if node.attr in BLOCKED_ATTR_NAMES:
                return False
    return True


def analyze_test_code(test_code: str) -> StaticTestStats:
    """Statically inspect generated pytest code for validity, imports, and assertions."""
    if not test_code or not test_code.strip():
        return StaticTestStats(False, False, 0, 0, error="Empty test code")

    try:
        tree = ast.parse(test_code)
    except SyntaxError as exc:
        return StaticTestStats(False, False, 0, 0, error=f"SyntaxError: {exc}")

    imports_solution = False
    num_test_functions = 0
    num_assertions = 0

    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module == "solution":
            imports_solution = True
        elif isinstance(node, ast.Import):
            if any(alias.name == "solution" for alias in node.names):
                imports_solution = True
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            if node.name.startswith("test_"):
                num_test_functions += 1
        elif isinstance(node, ast.Assert):
            num_assertions += 1
        elif isinstance(node, ast.Call):
            # Count pytest.raises / pytest.warns / unittest assert* calls
            if isinstance(node.func, ast.Attribute) and (
                node.func.attr in {"raises", "warns"}
                or node.func.attr.startswith("assert")
            ):
                num_assertions += 1

    return StaticTestStats(
        syntax_valid=True,
        imports_solution=imports_solution,
        num_test_functions=num_test_functions,
        num_assertions=num_assertions,
    )


_MAX_AS_BYTES = 2 * 1024**3
_MAX_FSIZE_BYTES = 16 * 1024**2


def _make_rlimit_preexec(timeout_sec: int) -> Callable[[], None] | None:
    if resource is None or os.name != "posix":
        return None

    cpu_limit = max(int(timeout_sec) + 2, 5)

    def _apply_limits() -> None:
        assert resource is not None
        targets = (
            (resource.RLIMIT_AS, _MAX_AS_BYTES),
            (resource.RLIMIT_CPU, cpu_limit),
            (resource.RLIMIT_FSIZE, _MAX_FSIZE_BYTES),
        )
        for res_id, target in targets:
            try:
                _soft, hard = resource.getrlimit(res_id)
                if hard == resource.RLIM_INFINITY:
                    new_hard = target
                else:
                    new_hard = min(hard, target)
                new_soft = min(target, new_hard)
                resource.setrlimit(res_id, (new_soft, new_hard))
            except (OSError, ValueError):
                pass

    return _apply_limits


def _build_bwrap_args(cwd: Path, cmd: list[str], bwrap_bin: str) -> list[str]:
    ro_binds: list[str] = []
    seen_paths: set[str] = set()
    for raw_path in (
        "/usr",
        "/bin",
        "/lib",
        "/lib64",
        "/etc/alternatives",
        sys.base_prefix,
        sys.prefix,
    ):
        if not raw_path:
            continue
        p = str(raw_path)
        if p in seen_paths or not os.path.exists(p):
            continue
        seen_paths.add(p)
        ro_binds.extend(["--ro-bind", p, p])

    return [
        bwrap_bin,
        "--unshare-net",
        "--die-with-parent",
        *ro_binds,
        "--dev",
        "/dev",
        "--proc",
        "/proc",
        "--tmpfs",
        "/tmp",
        "--bind",
        str(cwd),
        "/work",
        "--chdir",
        "/work",
        "--",
        *cmd,
    ]


def _minimal_env(workdir: str) -> dict[str, str]:
    return {
        "PATH": os.environ.get("PATH", "/usr/local/bin:/usr/bin:/bin"),
        "PYTHONPATH": workdir,
        "PYTHONDONTWRITEBYTECODE": "1",
        "HOME": workdir,
        "TMPDIR": workdir,
        "LANG": "C.UTF-8",
        "LC_ALL": "C.UTF-8",
    }


@functools.lru_cache(maxsize=1)
def _probe_bwrap() -> str:
    bwrap_bin = shutil.which("bwrap")
    if not bwrap_bin:
        return "rlimit"
    try:
        with tempfile.TemporaryDirectory(prefix="bwrap_probe_") as tmp:
            probe_cmd = _build_bwrap_args(
                Path(tmp),
                [sys.executable, "-c", "import pytest, coverage"],
                bwrap_bin,
            )
            proc = subprocess.run(
                probe_cmd,
                env=_minimal_env("/work"),
                capture_output=True,
                text=True,
                timeout=5,
                check=False,
            )
            return "bwrap" if proc.returncode == 0 else "rlimit"
    except (OSError, subprocess.SubprocessError):
        return "rlimit"


def get_isolation_backend() -> str:
    """Return active sandbox isolation backend (`'bwrap'` or `'rlimit'`)."""
    override = os.environ.get("SANDBOX_ISOLATION", "").strip().lower()
    if override in {"bwrap", "rlimit"}:
        return override
    return _probe_bwrap()


def _run_subprocess(
    cmd: list[str], cwd: Path, timeout_sec: int
) -> tuple[int, str, str, bool]:
    backend = get_isolation_backend()
    bwrap_bin = shutil.which("bwrap") if backend == "bwrap" else None
    if backend == "bwrap" and bwrap_bin:
        run_cmd = _build_bwrap_args(cwd, cmd, bwrap_bin)
        env = _minimal_env("/work")
    else:
        run_cmd = cmd
        env = _minimal_env(str(cwd))

    popen_kwargs: dict[str, object] = {
        "cwd": str(cwd),
        "env": env,
        "stdout": subprocess.PIPE,
        "stderr": subprocess.PIPE,
        "text": True,
    }
    if os.name == "posix":
        popen_kwargs["start_new_session"] = True
        preexec = _make_rlimit_preexec(timeout_sec)
        if preexec is not None:
            popen_kwargs["preexec_fn"] = preexec

    proc = subprocess.Popen(run_cmd, **popen_kwargs)  # type: ignore[arg-type]
    try:
        stdout, stderr = proc.communicate(timeout=timeout_sec)
        return proc.returncode, stdout or "", stderr or "", False
    except subprocess.TimeoutExpired:
        try:
            if os.name == "posix":
                os.killpg(proc.pid, signal.SIGKILL)
            else:
                proc.kill()
        except (ProcessLookupError, OSError):
            try:
                proc.kill()
            except OSError:
                pass
        try:
            proc.communicate(timeout=2)
        except subprocess.TimeoutExpired:
            try:
                proc.kill()
            except OSError:
                pass
            proc.communicate()
        return -1, "", f"Timed out after {timeout_sec}s", True


def _extract_coverage_metrics(cov_json_path: Path) -> tuple[float, float]:
    """Extract (line_coverage_pct, branch_coverage_pct) for `solution.py`."""
    if not cov_json_path.exists():
        return 0.0, 0.0
    data = json.loads(cov_json_path.read_text(encoding="utf-8"))
    files = data.get("files", {})
    summary = None
    for path_key, payload in files.items():
        if Path(path_key).name == "solution.py":
            summary = payload.get("summary", {})
            break
    if not summary:
        return 0.0, 0.0

    num_stmts = summary.get("num_statements", 0)
    covered_lines = summary.get("covered_lines", 0)
    if num_stmts <= 0:
        return 0.0, 0.0
    line_cov = 100.0 * covered_lines / num_stmts

    num_branches = summary.get("num_branches", 0)
    covered_branches = summary.get("covered_branches", 0)
    if num_branches > 0:
        branch_cov = 100.0 * covered_branches / num_branches
    else:
        branch_cov = line_cov

    return round(line_cov, 2), round(branch_cov, 2)


# ---------------------------------------------------------------------------
# Lightweight AST Mutation Generator (checks if tests catch real bugs)
# ---------------------------------------------------------------------------

_CMP_SWAP: dict[type[ast.cmpop], type[ast.cmpop]] = {
    ast.Lt: ast.LtE,
    ast.LtE: ast.Lt,
    ast.Gt: ast.GtE,
    ast.GtE: ast.Gt,
    ast.Eq: ast.NotEq,
    ast.NotEq: ast.Eq,
    ast.In: ast.NotIn,
    ast.NotIn: ast.In,
}

_BOOLOP_SWAP: dict[type[ast.boolop], type[ast.boolop]] = {
    ast.And: ast.Or,
    ast.Or: ast.And,
}

_BINOP_SWAP: dict[type[ast.operator], type[ast.operator]] = {
    ast.Add: ast.Sub,
    ast.Sub: ast.Add,
}


def generate_mutants(solution_code: str, max_mutants: int = 5) -> list[str]:
    """Generate deterministic single-point AST mutants of `solution_code`."""
    try:
        base_tree = ast.parse(solution_code)
    except SyntaxError:
        return []

    # Collect mutation sites as (node_index, mutation_kind)
    # Prioritize comparisons, booleans, and returns (safe against infinite loops)
    sites: list[tuple[int, int, str]] = []
    nodes = list(ast.walk(base_tree))

    for idx, node in enumerate(nodes):
        if isinstance(node, ast.Compare) and len(node.ops) == 1:
            if type(node.ops[0]) in _CMP_SWAP:
                sites.append((0, idx, "cmp"))
        elif isinstance(node, ast.Constant) and isinstance(node.value, bool):
            sites.append((1, idx, "bool"))
        elif isinstance(node, ast.BoolOp) and type(node.op) in _BOOLOP_SWAP:
            sites.append((2, idx, "boolop"))
        elif isinstance(node, ast.Return) and isinstance(node.value, ast.Constant):
            if isinstance(node.value.value, (int, float)) and not isinstance(
                node.value.value, bool
            ):
                sites.append((3, idx, "ret_num"))
        elif isinstance(node, ast.BinOp) and type(node.op) in _BINOP_SWAP:
            sites.append((4, idx, "binop"))

    sites.sort(key=lambda item: (item[0], item[1]))

    mutants: list[str] = []
    seen_code: set[str] = {ast.unparse(base_tree)}

    for _, target_idx, kind in sites:
        if len(mutants) >= max_mutants:
            break
        mutated_tree = copy.deepcopy(base_tree)
        mutated_nodes = list(ast.walk(mutated_tree))
        target = mutated_nodes[target_idx]

        if kind == "cmp" and isinstance(target, ast.Compare):
            target.ops[0] = _CMP_SWAP[type(target.ops[0])]()
        elif kind == "bool" and isinstance(target, ast.Constant):
            target.value = not target.value
        elif kind == "boolop" and isinstance(target, ast.BoolOp):
            target.op = _BOOLOP_SWAP[type(target.op)]()
        elif (
            kind == "ret_num"
            and isinstance(target, ast.Return)
            and isinstance(target.value, ast.Constant)
        ):
            target.value.value = target.value.value + 1
        elif kind == "binop" and isinstance(target, ast.BinOp):
            target.op = _BINOP_SWAP[type(target.op)]()

        try:
            mutated_code = ast.unparse(mutated_tree)
        except Exception:
            continue

        if mutated_code not in seen_code:
            seen_code.add(mutated_code)
            mutants.append(mutated_code)

    return mutants


def run_pytest_evaluation(
    solution_code: str,
    test_code: str,
    timeout_sec: int = 5,
    run_mutation: bool = False,
    max_mutants: int = 5,
    mutation_timeout_sec: int | None = None,
) -> ExecutionResult:
    """Execute `test_code` against `solution_code` and measure pass, coverage, & mutations."""
    stats = analyze_test_code(test_code)
    result = ExecutionResult(
        syntax_valid=stats.syntax_valid,
        imports_solution=stats.imports_solution,
        num_test_functions=stats.num_test_functions,
        num_assertions=stats.num_assertions,
        error_summary=stats.error or "",
    )

    if not stats.syntax_valid:
        return result

    if stats.num_test_functions == 0:
        result.error_summary = "No pytest test_* functions found"
        return result

    if stats.num_assertions == 0:
        result.error_summary = "Test suite contains no assertions"
        return result

    if not is_safe_stdlib_code(test_code, allow_pytest=True):
        result.error_summary = "Test suite rejected by AST safety gate"
        return result

    if not stats.imports_solution:
        result.error_summary = "Test suite did not import `solution`"
        return result

    with tempfile.TemporaryDirectory(prefix="pytest_eval_") as tmp:
        tmpdir = Path(tmp)
        sol_path = tmpdir / "solution.py"
        test_path = tmpdir / "test_solution.py"
        cov_json = tmpdir / "coverage.json"

        sol_path.write_text(solution_code, encoding="utf-8")
        test_path.write_text(test_code, encoding="utf-8")

        # Run pytest under coverage.py with branch tracking
        cmd = [
            sys.executable,
            "-m",
            "coverage",
            "run",
            "--branch",
            "--include=solution.py",
            "-m",
            "pytest",
            "-q",
            "--tb=line",
            "--no-header",
            "test_solution.py",
        ]
        rc, stdout, stderr, timed_out = _run_subprocess(cmd, tmpdir, timeout_sec)
        result.return_code = rc
        result.timed_out = timed_out
        result.passed = (
            (rc == 0)
            and (not timed_out)
            and stats.imports_solution
            and (stats.num_assertions > 0)
        )

        if timed_out:
            result.error_summary = f"pytest timed out ({timeout_sec}s)"
            return result

        if rc != 0:
            combined = "\n".join(p for p in (stdout.strip(), stderr.strip()) if p)
            snippet = combined.splitlines()
            result.error_summary = " | ".join(snippet[-3:]) if snippet else f"exit={rc}"
            return result

        # Export coverage JSON using a relative path so both bwrap (/work) and rlimit write inside tmpdir
        cov_cmd = [sys.executable, "-m", "coverage", "json", "-o", "coverage.json"]
        cov_rc, _, _, _ = _run_subprocess(cov_cmd, tmpdir, timeout_sec)
        if cov_rc == 0:
            line_cov, branch_cov = _extract_coverage_metrics(cov_json)
            result.line_coverage = line_cov
            result.branch_coverage = branch_cov

        # Optional mutation testing (only run when tests pass on original code)
        if run_mutation and max_mutants > 0:
            mutants = generate_mutants(solution_code, max_mutants=max_mutants)
            result.mutants_total = len(mutants)
            killed = 0
            mutant_timeout = (
                mutation_timeout_sec
                if mutation_timeout_sec is not None
                else min(timeout_sec, 4)
            )
            for mutant_code in mutants:
                sol_path.write_text(mutant_code, encoding="utf-8")
                m_cmd = [
                    sys.executable,
                    "-m",
                    "pytest",
                    "-q",
                    "-x",
                    "--tb=no",
                    "--no-header",
                    "test_solution.py",
                ]
                m_rc, _, _, m_timeout = _run_subprocess(m_cmd, tmpdir, mutant_timeout)
                # Count timeouts and non-zero exits (assertion fail, import/collection/runtime error) as killed
                if m_timeout or m_rc != 0:
                    killed += 1
            result.mutants_killed = killed
            if result.mutants_total > 0:
                result.mutation_score = round(100.0 * killed / result.mutants_total, 2)

    return result
