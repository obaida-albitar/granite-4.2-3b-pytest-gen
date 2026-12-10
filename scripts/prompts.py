"""Shared prompt templates, chat-template helpers, and Python code extraction."""

from __future__ import annotations

import ast
import re
from typing import Any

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


def build_user_prompt(
    solution_code: str,
    target_symbols: list[str] | None = None,
    problem_summary: str | None = None,
) -> str:
    """Build the standardized user prompt for a `solution.py` module."""
    symbols = target_symbols or extract_top_level_symbols(solution_code)
    parts = [
        "Write a comprehensive `pytest` test suite for the following `solution.py` module."
    ]
    if symbols:
        formatted = ", ".join(f"`{sym}`" for sym in symbols)
        parts.append(f"\nTarget symbol(s): {formatted}")
    if problem_summary:
        cleaned = " ".join(problem_summary.strip().split())
        if len(cleaned) > 300:
            cleaned = cleaned[:297].rstrip() + "..."
        parts.append(f"\nSpecification summary: {cleaned}")
    parts.append(f"\n```python\n{solution_code.strip()}\n```")
    return "\n".join(parts)


def build_messages(
    solution_code: str,
    reference_test: str | None = None,
    target_symbols: list[str] | None = None,
    problem_summary: str | None = None,
    few_shot: bool = False,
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


_THINK_BLOCK_RE = re.compile(r"<think>.*?</think>", flags=re.DOTALL | re.IGNORECASE)
_OPEN_THINK_RE = re.compile(r"<think>", flags=re.IGNORECASE)
_CLOSE_THINK_RE = re.compile(r"</think>", flags=re.IGNORECASE)
_CODE_FENCE_RE = re.compile(
    r"```(?:python|py)?\s*\n(.*?)```", flags=re.DOTALL | re.IGNORECASE
)


def strip_thinking_blocks(text: str) -> str:
    """Remove `<think>...</think>` blocks, prompt-injected `</think>` prefixes, and unclosed `<think>` tails."""
    cleaned = _THINK_BLOCK_RE.sub("", text)
    close_matches = list(_CLOSE_THINK_RE.finditer(cleaned))
    if close_matches:
        cleaned = cleaned[close_matches[-1].end() :]
    open_match = _OPEN_THINK_RE.search(cleaned)
    if open_match:
        cleaned = cleaned[: open_match.start()]
    return cleaned.strip()


def extract_python_code(raw_output: str) -> str:
    """Extract runnable Python test code from a raw model completion."""
    cleaned = strip_thinking_blocks(raw_output)
    matches = _CODE_FENCE_RE.findall(cleaned)
    if matches:
        # Prefer the longest fenced Python block (usually the full test suite)
        return max((m.strip() for m in matches), key=len)

    # Fallback: if the model started a code fence that got truncated at max_new_tokens
    if "```" in cleaned:
        after_fence = re.sub(
            r"^.*?```(?:python|py)?\s*\n?",
            "",
            cleaned,
            count=1,
            flags=re.DOTALL | re.IGNORECASE,
        )
        return after_fence.replace("```", "").strip()

    return cleaned.strip()
