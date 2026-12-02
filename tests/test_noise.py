"""Tests for null, outlier, and duplicate injectors across pandas and numpy (FR-6, NFR-4)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

import vecgen as vg
from vecgen.exceptions import SchemaError


def test_inject_nulls_dataframe_nullable_dtypes_and_immutability() -> None:
    idx = ["a", "b", "c", "d", "e"]
    df = pd.DataFrame(
        {
            "int_col": pd.Series([10, 20, 30, 40, 50], index=idx, dtype="int64"),
            "bool_col": pd.Series([True, False, True, False, True], index=idx, dtype="bool"),
            "float_col": pd.Series([1.5, 2.5, 3.5, 4.5, 5.5], index=idx, dtype="float64"),
        },
        index=idx,
    )
    original = df.copy(deep=True)

    dirty, report = vg.inject_nulls(df, rate=0.4, seed=42, return_report=True)
    pd.testing.assert_frame_equal(df, original)

    # Non-nullable int/bool columns promoted to nullable Int64 / boolean (NFR-4)
    assert str(dirty["int_col"].dtype) == "Int64"
    assert str(dirty["bool_col"].dtype) == "boolean"
    assert dirty["int_col"].isna().sum() == 2
    assert dirty["bool_col"].isna().sum() == 2
    assert dirty["float_col"].isna().sum() == 2
    assert len(report) == 6
    assert all(r.kind == "null" for r in report.records)


def test_inject_nulls_series_and_ndarray() -> None:
    s = pd.Series([1, 2, 3, 4], name="counts", dtype="int64")
    s_dirty = vg.inject_nulls(s, rate=0.5, seed=7)
    assert isinstance(s_dirty, pd.Series)
    assert s_dirty.name == "counts"
    assert str(s_dirty.dtype) == "Int64"
    assert s_dirty.isna().sum() == 2

    arr_1d = np.array([10, 20, 30, 40], dtype=np.int64)
    arr_1d_dirty = vg.inject_nulls(arr_1d, rate=0.25, seed=7)
    assert isinstance(arr_1d_dirty, np.ndarray)
    assert arr_1d_dirty.dtype == np.float64
    assert np.isnan(arr_1d_dirty).sum() == 1

    arr_2d = np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0], [7.0, 8.0]])
    arr_2d_dirty, rep = vg.inject_nulls(arr_2d, cols=[1], rate=0.5, seed=7, return_report=True)
    assert isinstance(arr_2d_dirty, np.ndarray)
    assert arr_2d_dirty.shape == (4, 2)
    assert np.isnan(arr_2d_dirty[:, 0]).sum() == 0
    assert np.isnan(arr_2d_dirty[:, 1]).sum() == 2
    assert len(rep) == 2


def test_inject_outliers_dataframe_and_ndarray() -> None:
    rng = np.random.default_rng(0)
    df = pd.DataFrame(
        {
            "metric": rng.normal(100.0, 5.0, size=100),
            "count": np.full(100, 10, dtype=np.int64),
            "label": ["ok"] * 100,
        }
    )

    # Auto-selects numeric non-bool columns ("metric", "count") when cols=None
    dirty, report = vg.inject_outliers(df, rate=0.05, magnitude=10.0, seed=42, return_report=True)
    assert len(report) == 10
    assert {r.column for r in report.records} == {"metric", "count"}
    assert dirty["count"].dtype == np.dtype("int64")

    for rec in report.records:
        if rec.column == "metric":
            assert abs(rec.new_value - rec.original_value) > 40.0

    # 2D ndarray
    arr = np.ones((20, 2), dtype=np.float64) * 10.0
    arr_out = vg.inject_outliers(arr, cols=[0], rate=0.1, magnitude=5.0, seed=1)
    assert np.sum(arr_out[:, 0] != 10.0) == 2
    assert np.all(arr_out[:, 1] == 10.0)


def test_inject_duplicates_preserves_initial_positions() -> None:
    df = pd.DataFrame(
        {"id": [10, 20, 30, 40], "val": ["a", "b", "c", "d"]}, 
        index=[100, 101, 102, 103]
    )
    dup_df, report = vg.inject_duplicates(df, rate=0.5, seed=42, return_report=True)

    assert len(dup_df) == 6
    assert len(report) == 2
    # Original rows stay at positions 0..3; duplicates appended at 4..5
    pd.testing.assert_frame_equal(dup_df.iloc[:4], df)
    for rec in report.records:
        assert rec.kind == "duplicate"
        assert rec.row_position in (4, 5)
        assert rec.source_row is not None
        assert dup_df.iloc[rec.row_position]["id"] == df.iloc[rec.source_row]["id"]

    # 1D ndarray
    arr = np.array([1, 2, 3, 4])
    dup_arr = vg.inject_duplicates(arr, rate=0.25, seed=42)
    assert dup_arr.shape == (5,)
    np.testing.assert_array_equal(dup_arr[:4], arr)


def test_noise_validation_and_inplace() -> None:
    df = pd.DataFrame({"x": [1.0, 2.0, 3.0, 4.0], "cat": ["a", "b", "c", "d"]})

    with pytest.raises(SchemaError, match=r"between 0\.0 and 1\.0"):
        vg.inject_nulls(df, rate=1.5)
    with pytest.raises(SchemaError, match="positive"):
        vg.inject_outliers(df, magnitude=0.0)
    with pytest.raises(SchemaError, match="non-numeric"):
        vg.inject_outliers(df, cols=["cat"], rate=0.5)

    # Inplace mutation
    ret = vg.inject_nulls(df, cols=["x"], rate=0.25, seed=42, inplace=True)
    assert ret is df
    assert df["x"].isna().sum() == 1


def test_noise_inplace_arrays_and_edge_cases() -> None:
    # Inplace Series
    s = pd.Series([1.0, 2.0, 3.0, 4.0])
    assert vg.inject_nulls(s, cols=[0], rate=0.5, seed=1, inplace=True) is s
    assert s.isna().sum() == 2

    # Inplace 1D & 2D ndarray
    a1 = np.array([1.0, 2.0, 3.0, 4.0])
    assert vg.inject_nulls(a1, rate=0.25, seed=1, inplace=True) is a1
    assert np.isnan(a1).sum() == 1

    a2 = np.array([[10.0, 20.0], [10.0, 20.0], [10.0, 20.0], [10.0, 20.0]])
    # Constant column (std == 0) fallback scale + inplace=True
    assert vg.inject_outliers(a2, cols=[0], rate=0.25, magnitude=2.0, seed=1, inplace=True) is a2
    assert np.sum(a2[:, 0] != 10.0) == 1

    # 2D ndarray duplicates
    dup_a2 = vg.inject_duplicates(a2, rate=0.5, seed=1)
    assert dup_a2.shape == (6, 2)

    # Zero-rate and empty DataFrame short-circuits
    empty_df = pd.DataFrame({"x": pd.Series([], dtype="float64")})
    assert len(vg.inject_nulls(empty_df, rate=0.5)) == 0
    assert len(vg.inject_outliers(empty_df, rate=0.5)) == 0
    assert len(vg.inject_duplicates(empty_df, rate=0.5)) == 0

    df_small = pd.DataFrame({"x": [1.0, 2.0]})
    pd.testing.assert_frame_equal(vg.inject_nulls(df_small, rate=0.0), df_small)
    pd.testing.assert_frame_equal(vg.inject_outliers(df_small, rate=0.0), df_small)
    pd.testing.assert_frame_equal(vg.inject_duplicates(df_small, rate=0.0), df_small)

    with pytest.raises(SchemaError, match="not found"):
        vg.inject_nulls(df_small, cols=["missing"])
    with pytest.raises(SchemaError, match="not found"):
        vg.inject_outliers(df_small, cols=["missing"])