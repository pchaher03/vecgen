"""Vectorized rule parser and expression dependency extractor."""

from __future__ import annotations

import ast
import keyword
from collections.abc import Sequence
from typing import Any

import numpy as np
import pandas as pd

from vecgen._compat import NormalizedData
from vecgen.exceptions import RuleEvaluationError
from vecgen.types import BoolArray, DataType, RuleType

_BUILTIN_NAMES = frozenset(
    {
        "True",
        "False",
        "None",
        "and",
        "or",
        "not",
        "in",
        "is",
        "abs",
        "round",
        "min",
        "max",
        "sin",
        "cos",
        "tan",
        "exp",
        "log",
        "log10",
        "sqrt",
        "floor",
        "ceil",
    }
)


def extract_dependencies(expr: str, known_columns: set[str] | None = None) -> set[str]:
    """Extract referenced column identifiers from a pandas query or arithmetic expression.

    Args:
        expr: A pandas-compatible boolean query or arithmetic expression string.
        known_columns: Optional set of valid column names to filter identifiers against.
            If provided, only names present in ``known_columns`` are returned.

    Returns:
        Set of column names referenced by the expression.
    """
    if not isinstance(expr, str) or not expr.strip():
        return set()

    # Handle pandas @var syntax by stripping leading '@' so Python's AST can parse it
    sanitized = expr.replace("@", "")
    try:
        tree = ast.parse(sanitized, mode="eval")
    except SyntaxError as exc:
        raise RuleEvaluationError(f"Invalid syntax in expression {expr!r}: {exc.msg}") from exc

    names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load):
            ident = node.id
            if ident in _BUILTIN_NAMES or keyword.iskeyword(ident):
                continue
            if known_columns is None or ident in known_columns:
                names.add(ident)
    return names


def evaluate_rule(
    rule: RuleType,
    norm: NormalizedData,
    *,
    raw_input: DataType | None = None,
) -> BoolArray:
    """Evaluate a mask, callable, or query string into a 1D boolean NumPy array.

    Args:
        rule: Boolean mask, callable accepting the input container, or query string.
        norm: NormalizedData wrapper containing the working DataFrame.
        raw_input: Original container passed to callables (falls back to ``norm.frame``).

    Returns:
        1D boolean numpy array of length ``len(norm.frame)``.
    """
    n_rows = len(norm.frame)
    target_for_callable = raw_input if raw_input is not None else norm.frame

    try:
        if isinstance(rule, str):
            if not rule.strip():
                raise RuleEvaluationError("Rule string cannot be empty.")
            result = norm.frame.eval(rule)
        elif callable(rule):
            result = rule(target_for_callable)
        else:
            result = rule
    except RuleEvaluationError:
        raise
    except Exception as exc:
        raise RuleEvaluationError(f"Failed to evaluate rule {rule!r}: {exc}") from exc

    mask = _coerce_to_bool_array(result, expected_len=n_rows, rule=rule)
    return mask


def _coerce_to_bool_array(result: Any, *, expected_len: int, rule: Any) -> BoolArray:
    """Validate and convert a rule evaluation result into a 1D bool ndarray."""
    if isinstance(result, pd.Series):
        if result.isna().any():
            arr = result.fillna(False).to_numpy(dtype=np.bool_)
        else:
            arr = result.to_numpy(dtype=np.bool_)
    elif isinstance(result, np.ndarray):
        if result.ndim != 1:
            raise RuleEvaluationError(
                f"Rule {rule!r} produced a {result.ndim}D array; expected 1D boolean mask."
            )
        if np.issubdtype(result.dtype, np.floating):
            arr = np.nan_to_num(result, nan=0.0).astype(np.bool_)
        else:
            arr = result.astype(np.bool_, copy=False)
    elif isinstance(result, Sequence) and not isinstance(result, (str, bytes)):
        arr = np.asarray(result, dtype=np.bool_)
    elif isinstance(result, (bool, np.bool_)):
        arr = np.full(expected_len, bool(result), dtype=np.bool_)
    else:
        raise RuleEvaluationError(
            f"Rule {rule!r} returned unsupported mask type {type(result).__name__!r}."
        )

    if arr.shape != (expected_len,):
        raise RuleEvaluationError(
            f"Rule mask length {arr.shape[0]} does not match data length {expected_len}."
        )
    return arr