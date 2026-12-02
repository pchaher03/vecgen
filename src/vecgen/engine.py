"""Core vectorized conditional value assignment (set_values, case_when)."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, overload

import numpy as np
import pandas as pd

from vecgen._compat import NormalizedData, normalize_input, resolve_column_name, restore_output
from vecgen.exceptions import RuleEvaluationError, SchemaError
from vecgen.rules import evaluate_rule
from vecgen.types import BoolArray, ColRef, DataType, NDArrayAny, RuleType, ValueType

_UNSET = object()


@overload
def set_values(
    data: pd.DataFrame,
    *,
    col: ColRef,
    rule: RuleType,
    value: ValueType,
    default: Any = ...,
    inplace: bool = ...,
) -> pd.DataFrame: ...


@overload
def set_values(
    data: pd.Series,
    *,
    col: ColRef | None = ...,
    rule: RuleType,
    value: ValueType,
    default: Any = ...,
    inplace: bool = ...,
) -> pd.Series: ...


@overload
def set_values(
    data: NDArrayAny,
    *,
    col: ColRef | None = ...,
    rule: RuleType,
    value: ValueType,
    default: Any = ...,
    inplace: bool = ...,
    columns: Sequence[str] | None = ...,
) -> NDArrayAny: ...


def set_values(
    data: DataType,
    *,
    col: ColRef | None = None,
    rule: RuleType,
    value: ValueType,
    default: Any = _UNSET,
    inplace: bool = False,
    columns: Sequence[str] | None = None,
) -> DataType:
    """Assign values conditionally using vectorized operations (FR-1, FR-4, FR-8).

    Args:
        data: Input DataFrame, Series, or 1D/2D NumPy array.
        col: Target column name (DataFrame) or integer index (2D ndarray). Optional for 1D data.
        rule: Boolean mask, callable, or pandas query string.
        value: Scalar, array/Series, or callable used where ``rule`` is True.
        default: Value used where ``rule`` is False. If omitted, existing column values are kept
            (or NaN if creating a new column on a DataFrame).
        inplace: If True, mutates ``data`` in place when possible. Defaults to False.
        columns: Optional column names when ``data`` is a 2D ndarray using query string rules.

    Returns:
        An object of the exact same type, shape, and metadata as ``data``.
    """
    norm = normalize_input(data, columns=columns, copy=not inplace)
    target_col = resolve_column_name(norm, col)
    n_rows = len(norm.frame)

    mask = evaluate_rule(rule, norm, raw_input=data)
    true_vals = _resolve_value_array(value, norm, raw_input=data, n_rows=n_rows)

    if default is _UNSET:
        if target_col in norm.frame.columns:
            false_vals = norm.frame[target_col].to_numpy()
        else:
            false_vals = np.full(n_rows, np.nan, dtype=object)
    else:
        false_vals = _resolve_value_array(default, norm, raw_input=data, n_rows=n_rows)

    combined = _vectorized_where(mask, true_vals, false_vals)
    norm.frame[target_col] = combined

    if inplace:
        _apply_inplace_mutation(data, norm, target_col, combined)
        return data

    return restore_output(norm, norm.frame)


@overload
def case_when(
    data: pd.DataFrame,
    *,
    col: ColRef,
    cases: Sequence[tuple[RuleType, ValueType]],
    default: Any = ...,
    inplace: bool = ...,
) -> pd.DataFrame: ...


@overload
def case_when(
    data: pd.Series,
    *,
    col: ColRef | None = ...,
    cases: Sequence[tuple[RuleType, ValueType]],
    default: Any = ...,
    inplace: bool = ...,
) -> pd.Series: ...


@overload
def case_when(
    data: NDArrayAny,
    *,
    col: ColRef | None = ...,
    cases: Sequence[tuple[RuleType, ValueType]],
    default: Any = ...,
    inplace: bool = ...,
    columns: Sequence[str] | None = ...,
) -> NDArrayAny: ...


def case_when(
    data: DataType,
    *,
    col: ColRef | None = None,
    cases: Sequence[tuple[RuleType, ValueType]],
    default: Any = _UNSET,
    inplace: bool = False,
    columns: Sequence[str] | None = None,
) -> DataType:
    """Multi-condition ordered priority assignment (SQL CASE WHEN semantics) (FR-4).

    First matching condition wins.

    Args:
        data: Input DataFrame, Series, or 1D/2D NumPy array.
        col: Target column name or integer index.
        cases: Ordered sequence of ``(rule, value)`` pairs.
        default: Fallback value when no condition matches.
        inplace: If True, mutates ``data`` in place when possible.
        columns: Optional column names when ``data`` is a 2D ndarray.
    """
    if not cases:
        raise SchemaError("`cases` must contain at least one (rule, value) pair.")

    norm = normalize_input(data, columns=columns, copy=not inplace)
    target_col = resolve_column_name(norm, col)
    n_rows = len(norm.frame)

    condlist: list[BoolArray] = []
    choicelist: list[NDArrayAny] = []
    for rule, val in cases:
        condlist.append(evaluate_rule(rule, norm, raw_input=data))
        choicelist.append(_resolve_value_array(val, norm, raw_input=data, n_rows=n_rows))

    if default is _UNSET:
        if target_col in norm.frame.columns:
            default_arr = norm.frame[target_col].to_numpy()
        else:
            default_arr = np.full(n_rows, np.nan, dtype=object)
    else:
        default_arr = _resolve_value_array(default, norm, raw_input=data, n_rows=n_rows)

    combined = _vectorized_select(condlist, choicelist, default_arr)
    norm.frame[target_col] = combined

    if inplace:
        _apply_inplace_mutation(data, norm, target_col, combined)
        return data

    return restore_output(norm, norm.frame)


def _resolve_value_array(
    val: ValueType,
    norm: NormalizedData,
    *,
    raw_input: DataType,
    n_rows: int,
) -> NDArrayAny:
    """Materialize a scalar, Series, ndarray, sequence, or callable into a 1D ndarray."""
    if callable(val):
        try:
            resolved = val(raw_input)
        except Exception as exc:
            raise RuleEvaluationError(f"Failed to evaluate value callable: {exc}") from exc
    else:
        resolved = val

    if isinstance(resolved, pd.Series):
        return resolved.to_numpy()
    if isinstance(resolved, np.ndarray):
        if resolved.ndim == 0:
            return np.full(n_rows, resolved.item())
        if resolved.ndim != 1 or resolved.shape[0] != n_rows:
            raise RuleEvaluationError(
                f"Value array shape {resolved.shape} incompatible with {n_rows} rows."
            )
        return resolved
    if isinstance(resolved, Sequence) and not isinstance(resolved, (str, bytes)):
        arr = np.asarray(resolved)
        if arr.shape != (n_rows,):
            raise RuleEvaluationError(
                f"Value sequence length {len(resolved)} does not match {n_rows} rows."
            )
        return arr

    # Scalar (including None, str, int, float, bool)
    if resolved is None:
        return np.full(n_rows, None, dtype=object)
    return np.full(n_rows, resolved)


def _vectorized_where(
    mask: BoolArray,
    true_vals: NDArrayAny,
    false_vals: NDArrayAny,
) -> NDArrayAny:
    """Apply np.where while cleanly handling mixed scalar/string/object dtypes."""
    common_dtype = np.result_type(true_vals.dtype, false_vals.dtype)
    if common_dtype.kind in ("U", "S", "O"):
        return np.where(mask, true_vals.astype(object), false_vals.astype(object))
    return np.where(mask, true_vals, false_vals)


def _vectorized_select(
    condlist: list[BoolArray],
    choicelist: list[NDArrayAny],
    default_arr: NDArrayAny,
) -> NDArrayAny:
    """Apply np.select while cleanly handling mixed string/object dtypes."""
    all_arrays = [*choicelist, default_arr]
    common_dtype = np.result_type(*(arr.dtype for arr in all_arrays))
    if common_dtype.kind in ("U", "S", "O"):
        obj_choices = [arr.astype(object) for arr in choicelist]
        return np.select(condlist, obj_choices, default=default_arr.astype(object))
    return np.select(condlist, choicelist, default=default_arr)


def _apply_inplace_mutation(
    data: DataType,
    norm: NormalizedData,
    target_col: str,
    values: NDArrayAny,
) -> None:
    """Write computed column values back into the original container when inplace=True."""
    if isinstance(data, pd.DataFrame):
        data[target_col] = values
    elif isinstance(data, pd.Series):
        data.iloc[:] = values
    elif isinstance(data, np.ndarray):
        if data.ndim == 1:
            data[:] = values
        else:
            col_idx = norm.col_names.index(target_col)
            data[:, col_idx] = values