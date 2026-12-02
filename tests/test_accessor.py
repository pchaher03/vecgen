"""Tests for the registered `.gen` DataFrame and Series accessor (FR-7)."""

from __future__ import annotations

import numpy as np
import pandas as pd

import vecgen  # noqa: F401  # registers `.gen` accessor


def test_dataframe_gen_accessor(sample_df: pd.DataFrame) -> None:
    out = sample_df.gen.apply_rule(
        col="tier",
        rule="spend >= 150",
        value="premium",
        default="standard",
    )
    assert list(out["tier"]) == ["standard", "premium", "premium", "standard", "premium"]

    out_cw = out.gen.case_when(
        col="group",
        cases=[("age >= 65", "senior"), ("tier == 'premium'", "vip")],
        default="base",
    )
    assert list(out_cw["group"]) == ["base", "vip", "senior", "base", "vip"]

    dirty, report = out_cw.gen.inject_nulls(cols=["spend"], rate=0.4, seed=42, return_report=True)
    assert dirty["spend"].isna().sum() == 2
    assert len(report) == 2

    out_outliers = out_cw.gen.inject_outliers(cols=["spend"], rate=0.2, magnitude=5.0, seed=42)
    assert len(out_outliers) == 5

    out_dups = out_cw.gen.inject_duplicates(rate=0.4, seed=42)
    assert len(out_dups) == 7


def test_series_gen_accessor(sample_series: pd.Series) -> None:
    out = sample_series.gen.apply_rule(rule=lambda s: s >= 80.0, value=0.0)
    assert isinstance(out, pd.Series)
    assert out.name == "amount"
    np.testing.assert_allclose(out.to_numpy(), [10.0, 50.0, 0.0, 0.0])

    out_cw = sample_series.gen.case_when(
        cases=[(sample_series >= 100.0, 2.0), (sample_series >= 50.0, 1.0)],
        default=0.0,
    )
    np.testing.assert_allclose(out_cw.to_numpy(), [0.0, 1.0, 2.0, 1.0])