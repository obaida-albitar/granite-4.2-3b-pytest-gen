"""Shared prompt templates, chat-template helpers, and Python code extraction."""

from __future__ import annotations

import ast
import os
import re
from pathlib import Path
from typing import Any

from scripts.sandbox_runner import analyze_test_code

SYSTEM_PROMPT = (
    "You are an expert Python software engineer specializing in automated unit testing. "
    "Given a Python module `solution.py`, write a thorough, clean, self-contained `pytest` "
    "test suite that imports the target code from `solution` (e.g., `from solution import ...`). "
    "Cover normal inputs, boundary values, edge cases, and error handling where appropriate. "
    "Return ONLY runnable Python `pytest` code inside a single ```python code block with no extra commentary."
)

FEW_SHOT_USER = """Write a comprehensive `pytest` test suite for the following `solution.py` module.

Target symbol(s): `clamp`

```python
def clamp(value: float, low: float, high: float) -> float:
    if low > high:
        raise ValueError("low must be <= high")
    if value < low:
        return low
    if value > high:
        return high
    return value
```"""

FEW_SHOT_ASSISTANT = """```python
import pytest
from solution import clamp


def test_clamp_within_range():
    assert clamp(5, 0, 10) == 5
    assert clamp(0.5, 0.0, 1.0) == 0.5


def test_clamp_below_and_above_bounds():
    assert clamp(-5, 0, 10) == 0
    assert clamp(25, 0, 10) == 10


def test_clamp_exact_boundaries():
    assert clamp(0, 0, 10) == 0
    assert clamp(10, 0, 10) == 10
    assert clamp(7, 7, 7) == 7


def test_clamp_invalid_bounds_raises():
    with pytest.raises(ValueError):
        clamp(5, 10, 0)
```"""


def extract_top_level_symbols(source_code: str) -> list[str]:
    """Return top-level function and class names defined in a Python module."""
    try:
        tree = ast.parse(source_code)
    except SyntaxError:
        return []
    symbols: list[str] = []
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            if not node.name.startswith("_"):
                symbols.append(node.name)
    return symbols


def load_dotenv(env_path: Path | None = None) -> dict[str, str]:
    """Load key=value pairs from a `.env` file using stdlib only; existing env vars win."""
    if env_path is not None:
        candidate = Path(env_path)
        if not candidate.is_file():
            return {}
    else:
        cwd_env = Path(".env")
        repo_env = Path(__file__).resolve().parent.parent / ".env"
        if cwd_env.is_file():
            candidate = cwd_env
        elif repo_env.is_file():
            candidate = repo_env
        else:
            return {}

    loaded: dict[str, str] = {}
    for raw_line in candidate.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if re.match(r"^export\s+", line):
            line = re.sub(r"^export\s+", "", line, count=1).lstrip()
        if "=" not in line:
            continue
        key, raw_val = line.split("=", 1)
        key = key.strip()
        if not key:
            continue
        val = raw_val.strip()
        if len(val) >= 2 and val[0] == val[-1] and val[0] in ("'", '"'):
            val = val[1:-1]
        os.environ.setdefault(key, val)
        loaded[key] = val
    return loaded


def normalize_problem_summary(
    problem_summary: str | None, max_chars: int = 300
) -> str:
    """Collapse whitespace and truncate `problem_summary` to at most `max_chars`."""
    if not problem_summary:
        return ""
    cleaned = " ".join(problem_summary.strip().split())
    if not cleaned:
        return ""
    if max_chars > 0 and len(cleaned) > max_chars:
        if max_chars > 3:
            return cleaned[: max_chars - 3].rstrip() + "..."
        return cleaned[:max_chars]
    return cleaned


def build_user_prompt(
    solution_code: str,
    target_symbols: list[str] | None = None,
    problem_summary: str | None = None,
    max_problem_summary_chars: int = 300,
) -> str:
    """Build the standardized user prompt for a `solution.py` module."""
    symbols = (
        extract_top_level_symbols(solution_code)
        if target_symbols is None
        else target_symbols
    )
    parts = [
        "Write a comprehensive `pytest` test suite for the following `solution.py` module."
    ]
    if symbols:
        formatted = ", ".join(f"`{sym}`" for sym in symbols)
        parts.append(f"\nTarget symbol(s): {formatted}")
    cleaned_summary = normalize_problem_summary(
        problem_summary, max_chars=max_problem_summary_chars
    )
    if cleaned_summary:
        parts.append(f"\nSpecification summary: {cleaned_summary}")
    parts.append(f"\n```python\n{solution_code.strip()}\n```")
    return "\n".join(parts)


def build_messages(
    solution_code: str,
    reference_test: str | None = None,
    target_symbols: list[str] | None = None,
    problem_summary: str | None = None,
    few_shot: bool = False,
    max_problem_summary_chars: int = 300,
) -> list[dict[str, str]]:
    """Construct OpenAI/HF chat messages for training or inference."""
    messages: list[dict[str, str]] = [{"role": "system", "content": SYSTEM_PROMPT}]
    if few_shot:
        messages.append({"role": "user", "content": FEW_SHOT_USER})
        messages.append({"role": "assistant", "content": FEW_SHOT_ASSISTANT})
    messages.append(
        {
            "role": "user",
            "content": build_user_prompt(
                solution_code=solution_code,
                target_symbols=target_symbols,
                problem_summary=problem_summary,
                max_problem_summary_chars=max_problem_summary_chars,
            ),
        }
    )
    if reference_test is not None:
        formatted_test = f"```python\n{reference_test.strip()}\n```"
        messages.append({"role": "assistant", "content": formatted_test})
    return messages


def apply_granite_chat_template(
    tokenizer: Any,
    messages: list[dict[str, str]],
    add_generation_prompt: bool,
    enable_thinking: bool = False,
) -> str:
    """Apply Granite 4.2's chat template safely, passing `enable_thinking` when supported."""
    kwargs: dict[str, Any] = {
        "tokenize": False,
        "add_generation_prompt": add_generation_prompt,
    }
    try:
        return tokenizer.apply_chat_template(
            messages, enable_thinking=enable_thinking, **kwargs
        )
    except TypeError:
        return tokenizer.apply_chat_template(messages, **kwargs)


_THINK_TOKEN_RE = re.compile(r"(<think>|</think>)", flags=re.IGNORECASE)
_OPEN_THINK_RE = re.compile(r"<think>", flags=re.IGNORECASE)
_CLOSE_THINK_RE = re.compile(r"</think>", flags=re.IGNORECASE)
_CODE_FENCE_RE = re.compile(
    r"```(?:pytest|python3?|py)?[ \t]*\r?\n(.*?)```",
    flags=re.DOTALL | re.IGNORECASE,
)


def has_thinking_tag_outside_fence(text: str) -> bool:
    """Return True if `<think>` or `</think>` appears before the first code fence."""
    if not text:
        return False
    fence_pos = text.find("```")
    prefix = text[:fence_pos] if fence_pos != -1 else text
    return bool(_OPEN_THINK_RE.search(prefix) or _CLOSE_THINK_RE.search(prefix))


def strip_thinking_blocks(text: str, thinking_mode: bool = False) -> str:
    """Remove `<think>...</think>` blocks, prompt-injected `</think>` prefixes, and unclosed `<think>` tails."""
    working = text
    if thinking_mode and not working.lstrip().lower().startswith("<think>"):
        working = "<think>\n" + working

    think_depth = 0
    saw_fence = False
    out_parts: list[str] = []
    pos = 0
    n = len(working)

    while pos < n:
        if think_depth > 0:
            # Inside <think>...</think>: ignore any fences/backticks until matching </think>
            tag_match = _THINK_TOKEN_RE.search(working, pos)
            if not tag_match:
                break
            if tag_match.group(1).lower() == "<think>":
                think_depth += 1
            else:
                think_depth -= 1
            pos = tag_match.end()
            continue

        tag_match = _THINK_TOKEN_RE.search(working, pos)
        fence_idx = working.find("```", pos)
        tag_idx = tag_match.start() if tag_match else n

        if fence_idx != -1 and fence_idx < tag_idx:
            if fence_idx > pos:
                out_parts.append(working[pos:fence_idx])
            close_fence = working.find("```", fence_idx + 3)
            if close_fence == -1:
                out_parts.append(working[fence_idx:])
                saw_fence = True
                break
            out_parts.append(working[fence_idx : close_fence + 3])
            saw_fence = True
            pos = close_fence + 3
        elif tag_match is not None:
            tok = tag_match.group(1).lower()
            if tok == "<think>":
                if tag_idx > pos:
                    out_parts.append(working[pos:tag_idx])
                think_depth = 1
            else:
                if not saw_fence:
                    out_parts.clear()
                elif tag_idx > pos:
                    out_parts.append(working[pos:tag_idx])
            pos = tag_match.end()
        else:
            out_parts.append(working[pos:])
            break

    return "".join(out_parts).strip()


def _code_block_score(block: str) -> tuple[bool, bool, bool, bool, int]:
    stats = analyze_test_code(block)
    return (
        stats.syntax_valid,
        stats.imports_solution,
        stats.num_test_functions > 0,
        stats.num_assertions > 0,
        len(block),
    )


def extract_python_code(raw_output: str, thinking_mode: bool = False) -> str:
    """Extract runnable Python test code from a raw model completion."""
    cleaned = strip_thinking_blocks(raw_output, thinking_mode=thinking_mode)
    matches = _CODE_FENCE_RE.findall(cleaned)
    if matches:
        blocks = [m.strip() for m in matches if m.strip()]
        if len(blocks) >= 2:
            return max(blocks, key=_code_block_score)
        if len(blocks) == 1:
            return blocks[0]
        return ""

    # Fallback: if the model started a code fence that got truncated at max_new_tokens
    if "```" in cleaned:
        after_fence = re.sub(
            r"^.*?```(?:pytest|python3?|py)?[ \t]*\r?\n?",
            "",
            cleaned,
            count=1,
            flags=re.DOTALL | re.IGNORECASE,
        )
        return after_fence.replace("```", "").strip()

    return cleaned.strip()
