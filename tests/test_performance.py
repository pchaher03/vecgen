"""Performance benchmark tests verifying vectorization targets (NFR-1)."""

from __future__ import annotations

import time

import numpy as np
import pandas as pd

import vecgen as vg
from vecgen import DatasetBuilder


def test_five_rules_on_one_million_rows_under_500ms() -> None:
    """NFR-1: Applying 5 rules on 1,000,000 rows must complete in < 500 ms."""
    n = 1_000_000
    rng = np.random.default_rng(42)
    df = pd.DataFrame(
        {
            "age": rng.integers(18, 85, size=n),
            "spend": rng.uniform(0.0, 500.0, size=n),
            "score": rng.normal(50.0, 15.0, size=n),
        }
    )

    # Pre-built masks/callables exercise pure vectorized engine speed
    m1 = df["age"].to_numpy() >= 65
    m2 = df["spend"].to_numpy() >= 250.0
    m3 = df["score"].to_numpy() >= 70.0
    m4 = (df["age"].to_numpy() < 25) & (df["spend"].to_numpy() < 50.0)
    m5 = df["score"].to_numpy() < 30.0

    start = time.perf_counter()
    out = vg.set_values(df, col="flag_1", rule=m1, value=1, default=0)
    out = vg.set_values(out, col="flag_2", rule=m2, value=1, default=0)
    out = vg.set_values(out, col="flag_3", rule=m3, value=1, default=0)
    out = vg.set_values(out, col="flag_4", rule=m4, value=1, default=0)
    out = vg.set_values(out, col="flag_5", rule=m5, value=1, default=0)
    elapsed_ms = (time.perf_counter() - start) * 1000.0

    assert len(out) == n
    assert elapsed_ms < 500.0, f"5 rules on 1M rows took {elapsed_ms:.1f} ms (limit: 500 ms)"


def test_builder_conditional_and_dependent_one_million_rows() -> None:
    """NFR-1: Benchmark conditional & dependent DatasetBuilder at 1M rows."""
    n = 1_000_000
    builder = DatasetBuilder(rows=n, seed=42)
    builder.add_distribution("age", dist="normal", mean=35, std=10, clip=(18, 90), dtype="int64")
    builder.add_choice("country", choices=["MX", "US", "CA"], weights=[0.5, 0.3, 0.2])
    builder.add_distribution("income", dist="normal", mean="age * 800", std=6_000, clip=(0, None))
    builder.add_distribution("spend", dist="lognormal", mean=4.0, sigma=0.5, when="country == 'MX'")
    builder.add_distribution("spend", dist="normal", mean=150, std=40, when="country == 'US'")
    builder.add_distribution("spend", dist="normal", mean=120, std=30)
    builder.add_rule(
        "is_eligible",
        rule="age >= 21 and country in ['MX', 'US']",
        value=1,
        default=0,
    )

    start = time.perf_counter()
    df = builder.build()
    elapsed_ms = (time.perf_counter() - start) * 1000.0

    assert len(df) == n
    assert elapsed_ms < 2_500.0, f"1M-row conditional/dependent builder took {elapsed_ms:.1f} ms"


def test_corruption_with_report_one_million_rows() -> None:
    """NFR-1: Benchmark anomaly injection with CorruptionReport generation at 1M rows."""
    n = 1_000_000
    rng = np.random.default_rng(42)
    df = pd.DataFrame(
        {
            "metric": rng.normal(100.0, 15.0, size=n),
            "count": rng.integers(1, 50, size=n),
        }
    )

    start = time.perf_counter()
    dirty, rep_null = vg.inject_nulls(df, cols=["metric"], rate=0.01, seed=42, return_report=True)
    dirty, rep_out = vg.inject_outliers(
        dirty, cols=["count"], rate=0.01, magnitude=5.0, seed=42, return_report=True
    )
    dirty, rep_dup = vg.inject_duplicates(dirty, rate=0.01, seed=42, return_report=True)
    combined = rep_null + rep_out + rep_dup
    elapsed_ms = (time.perf_counter() - start) * 1000.0

    assert len(combined) == 30_000
    assert elapsed_ms < 2_500.0, f"1M-row corruption + report took {elapsed_ms:.1f} ms"