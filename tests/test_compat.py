"""Tests for input normalization, container restoration, and dtype safety (FR-1, FR-8, NFR-4)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from vecgen._compat import (
    make_nullable_if_needed,
    normalize_input,
    resolve_column_name,
    restore_output,
)
from vecgen.exceptions import SchemaError


def test_normalize_and_restore_dataframe(sample_df: pd.DataFrame) -> None:
    norm = normalize_input(sample_df, copy=True)
    assert norm.kind == "dataframe"
    norm.frame.loc["r1", "age"] = 999
    assert sample_df.loc["r1", "age"] == 17  # copy-by-default

    restored = restore_output(norm, norm.frame)
    assert isinstance(restored, pd.DataFrame)
    assert restored.index.equals(sample_df.index)


def test_normalize_and_restore_series(sample_series: pd.Series) -> None:
    norm = normalize_input(sample_series, copy=True)
    assert norm.kind == "series"
    norm.frame.iloc[0, 0] = 999.0
    assert sample_series.iloc[0] == 10.0

    restored = restore_output(norm, norm.frame)
    assert isinstance(restored, pd.Series)
    assert restored.name == "amount"
    assert restored.index.equals(sample_series.index)


def test_normalize_and_restore_1d_ndarray(sample_arr_1d: np.ndarray) -> None:
    norm = normalize_input(sample_arr_1d, copy=True)
    assert norm.kind == "ndarray_1d"
    norm.frame.iloc[0, 0] = 999.0
    assert sample_arr_1d[0] == 10.0

    restored = restore_output(norm, norm.frame)
    assert isinstance(restored, np.ndarray)
    assert restored.shape == (4,)


def test_normalize_and_restore_2d_ndarray(sample_arr_2d: np.ndarray) -> None:
    norm = normalize_input(sample_arr_2d, columns=["age", "spend"], copy=True)
    assert norm.kind == "ndarray_2d"
    assert norm.col_names == ("age", "spend")

    restored = restore_output(norm, norm.frame)
    assert isinstance(restored, np.ndarray)
    assert restored.shape == (4, 2)


def test_normalize_invalid_inputs() -> None:
    arr_3d = np.zeros((2, 2, 2))
    with pytest.raises(SchemaError, match="1D and 2D"):
        normalize_input(arr_3d)

    arr_2d = np.zeros((3, 2))
    with pytest.raises(SchemaError, match="Expected 2 column names"):
        normalize_input(arr_2d, columns=["only_one"])

    with pytest.raises(TypeError, match="Unsupported data type"):
        normalize_input([1, 2, 3])  # type: ignore[arg-type]


def test_resolve_column_name_validation(
    sample_df: pd.DataFrame,
    sample_series: pd.Series,
    sample_arr_2d: np.ndarray,
) -> None:
    s_norm = normalize_input(sample_series)
    assert resolve_column_name(s_norm, None) == "amount"
    assert resolve_column_name(s_norm, 0) == "amount"
    with pytest.raises(SchemaError):
        resolve_column_name(s_norm, "wrong_col")

    arr_norm = normalize_input(sample_arr_2d, columns=["age", "spend"])
    assert resolve_column_name(arr_norm, -1) == "spend"
    assert resolve_column_name(arr_norm, "age") == "age"
    with pytest.raises(SchemaError):
        resolve_column_name(arr_norm, None)
    with pytest.raises(SchemaError):
        resolve_column_name(arr_norm, 5)
    with pytest.raises(SchemaError):
        resolve_column_name(arr_norm, "missing")

    df_norm = normalize_input(sample_df)
    with pytest.raises(SchemaError):
        resolve_column_name(df_norm, None)
    with pytest.raises(SchemaError):
        resolve_column_name(df_norm, 0)


def test_restore_2d_shape_guard(sample_arr_2d: np.ndarray) -> None:
    norm = normalize_input(sample_arr_2d)
    norm.frame["extra"] = 1.0
    with pytest.raises(SchemaError, match="changed 2D array shape"):
        restore_output(norm, norm.frame)


def test_make_nullable_if_needed() -> None:
    s_int = pd.Series([1, 2, 3], dtype="int64")
    assert str(make_nullable_if_needed(s_int).dtype) == "Int64"

    s_bool = pd.Series([True, False], dtype="bool")
    assert str(make_nullable_if_needed(s_bool).dtype) == "boolean"

    s_nullable = pd.Series([1, pd.NA], dtype="Int64")
    assert str(make_nullable_if_needed(s_nullable).dtype) == "Int64"

    s_float = pd.Series([1.0, 2.0], dtype="float64")
    assert str(make_nullable_if_needed(s_float).dtype) == "float64"