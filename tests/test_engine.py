"""Tests for set_values and case_when across pandas and numpy (FR-1, FR-4, FR-8)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

import vecgen as vg
from vecgen.exceptions import RuleEvaluationError, SchemaError


def test_set_values_dataframe_immutability_and_strings(sample_df: pd.DataFrame) -> None:
    original = sample_df.copy(deep=True)
    out = vg.set_values(
        sample_df, col="tier", rule="spend >= 150", value="premium", default="standard"
    )
    pd.testing.assert_frame_equal(sample_df, original)
    assert list(out["tier"]) == ["standard", "premium", "premium", "standard", "premium"]


def test_set_values_without_default_preserves_existing(sample_df: pd.DataFrame) -> None:
    out = vg.set_values(sample_df, col="spend", rule="age >= 65", value=0.0)
    np.testing.assert_allclose(out["spend"].to_numpy(), [20.0, 150.0, 0.0, 85.0, 210.0])

    # New column without default gets NaN for False rows
    out_new = vg.set_values(sample_df, col="bonus", rule="age >= 65", value=50.0)
    assert pd.isna(out_new.loc["r1", "bonus"])
    assert out_new.loc["r3", "bonus"] == 50.0


def test_set_values_series_and_ndarray(
    sample_series: pd.Series,
    sample_arr_1d: np.ndarray,
    sample_arr_2d: np.ndarray,
) -> None:
    # Series
    s_out = vg.set_values(sample_series, rule=lambda s: s >= 80.0, value=999.0)
    assert isinstance(s_out, pd.Series)
    assert s_out.name == "amount"
    np.testing.assert_allclose(s_out.to_numpy(), [10.0, 50.0, 999.0, 999.0])

    # 1D ndarray
    a1_out = vg.set_values(sample_arr_1d, rule=sample_arr_1d < 60.0, value=0.0)
    assert isinstance(a1_out, np.ndarray)
    np.testing.assert_allclose(a1_out, [0.0, 0.0, 120.0, 80.0])
    assert sample_arr_1d[0] == 10.0

    # 2D ndarray with named columns
    a2_out = vg.set_values(
        sample_arr_2d,
        col=1,
        rule="age >= 65",
        value=0.0,
        columns=["age", "spend"],
    )
    assert isinstance(a2_out, np.ndarray)
    assert a2_out.shape == (4, 2)
    np.testing.assert_allclose(a2_out[:, 1], [20.0, 150.0, 0.0, 85.0])


def test_set_values_inplace(sample_df: pd.DataFrame, sample_arr_2d: np.ndarray) -> None:
    ret_df = vg.set_values(sample_df, col="age", rule="age < 18", value=18, inplace=True)
    assert ret_df is sample_df
    assert sample_df.loc["r1", "age"] == 18

    ret_arr = vg.set_values(
        sample_arr_2d, col=0, rule=lambda x: x[:, 0] < 18, value=18.0, inplace=True
    )
    assert ret_arr is sample_arr_2d
    assert sample_arr_2d[0, 0] == 18.0


def test_case_when_priority_and_validation(sample_df: pd.DataFrame) -> None:
    out = vg.case_when(
        sample_df,
        col="segment",
        cases=[
            ("age >= 65", "senior"),
            ("spend >= 150", "vip"),
        ],
        default="regular",
    )
    # Row r3 has age=68 AND spend=300; first matching case ("senior") must win
    assert list(out["segment"]) == ["regular", "vip", "senior", "regular", "vip"]

    with pytest.raises(SchemaError, match="at least one"):
        vg.case_when(sample_df, col="segment", cases=[])


def test_value_callable_and_shape_errors(sample_df: pd.DataFrame) -> None:
    out = vg.set_values(
        sample_df,
        col="discounted",
        rule="age >= 40",
        value=lambda d: d["spend"] * 0.5,
        default=lambda d: d["spend"],
    )
    np.testing.assert_allclose(out["discounted"].to_numpy(), [20.0, 150.0, 150.0, 42.5, 210.0])

    with pytest.raises(RuleEvaluationError, match="shape"):
        vg.set_values(sample_df, col="bad", rule="age > 0", value=np.array([1, 2]))


def test_engine_edge_cases_and_inplace_variants(
    sample_df: pd.DataFrame,
    sample_series: pd.Series,
    sample_arr_1d: np.ndarray,
) -> None:
    # case_when without default preserves existing values and fills new columns with NaN
    kept = vg.case_when(sample_df, col="spend", cases=[("age >= 65", 0.0)])
    np.testing.assert_allclose(kept["spend"].to_numpy(), [20.0, 150.0, 0.0, 85.0, 210.0])

    new_col = vg.case_when(sample_df, col="tier_new", cases=[("age >= 65", 100.0)])
    assert pd.isna(new_col.loc["r1", "tier_new"])
    assert new_col.loc["r3", "tier_new"] == 100.0

    # Inplace mutation on Series and 1D ndarray
    s_copy = sample_series.copy()
    ret_s = vg.case_when(s_copy, cases=[(s_copy >= 100.0, 0.0)], inplace=True)
    assert ret_s is s_copy
    np.testing.assert_allclose(s_copy.to_numpy(), [10.0, 50.0, 0.0, 80.0])

    a1_copy = sample_arr_1d.copy()
    ret_a1 = vg.set_values(a1_copy, rule=a1_copy < 60.0, value=np.array(0.0), inplace=True)
    assert ret_a1 is a1_copy
    np.testing.assert_allclose(a1_copy, [0.0, 0.0, 120.0, 80.0])

    # Sequence values, None values, and error branches
    seq_out = vg.set_values(
        sample_df,
        col="seq_col",
        rule="age >= 30",
        value=[10, 20, 30, 40, 50],
        default=None,
    )
    assert seq_out.loc["r1", "seq_col"] is None
    assert seq_out.loc["r3", "seq_col"] == 30

    with pytest.raises(RuleEvaluationError, match="sequence length"):
        vg.set_values(sample_df, col="bad_seq", rule="age > 0", value=[1, 2])

    with pytest.raises(RuleEvaluationError, match="value callable"):
        vg.set_values(sample_df, col="bad_fn", rule="age > 0", value=lambda d: d["missing"])