"""End-to-end tests for DatasetBuilder conditional & dependent columns (FR-2, FR-9, NFR-2)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from vecgen import CircularDependencyError, DatasetBuilder, SchemaError


def test_builder_conditional_and_dependent_columns() -> None:
    builder = DatasetBuilder(rows=500, seed=42)

    # Declare dependents BEFORE their upstream dependencies to verify topological sort
    builder.add_rule(
        "is_eligible",
        rule="age >= 21 and country in ['MX', 'US']",
        value=1,
        default=0,
    )
    builder.add_distribution(
        "income",
        dist="normal",
        mean="age * 800",
        std=100.0,
        clip=(0, None),
    )
    builder.add_distribution(
        "spend",
        dist="uniform",
        low=10.0,
        high=20.0,
        when="country == 'MX'",
    )
    builder.add_distribution(
        "spend",
        dist="uniform",
        low=100.0,
        high=200.0,
        when="country == 'US'",
    )
    builder.add_distribution("spend", dist="uniform", low=50.0, high=60.0)
    builder.add_choice("country", choices=["MX", "US", "CA"], weights=[0.5, 0.3, 0.2])
    builder.add_distribution("age", dist="randint", low=18, high=70)

    df = builder.build()

    # Preserves user declaration order
    assert list(df.columns) == ["is_eligible", "income", "spend", "country", "age"]
    assert len(df) == 500

    # Conditional branch invariants
    mx_spend = df.loc[df["country"] == "MX", "spend"]
    us_spend = df.loc[df["country"] == "US", "spend"]
    ca_spend = df.loc[df["country"] == "CA", "spend"]
    assert ((mx_spend >= 10.0) & (mx_spend <= 20.0)).all()
    assert ((us_spend >= 100.0) & (us_spend <= 200.0)).all()
    assert ((ca_spend >= 50.0) & (ca_spend <= 60.0)).all()

    # Dependent expression invariant
    np.testing.assert_allclose(df["income"].mean(), (df["age"] * 800).mean(), rtol=0.05)


def test_builder_column_seed_isolation() -> None:
    b1 = DatasetBuilder(rows=200, seed=99)
    b1.add_distribution("age", dist="normal", mean=35, std=10)
    b1.add_choice("country", choices=["MX", "US"])

    b2 = DatasetBuilder(rows=200, seed=99)
    b2.add_choice("country", choices=["MX", "US"])
    b2.add_distribution("unrelated", dist="uniform", low=0, high=1)
    b2.add_distribution("age", dist="normal", mean=35, std=10)

    df1 = b1.build()
    df2 = b2.build()
    pd.testing.assert_series_equal(df1["age"], df2["age"])
    pd.testing.assert_series_equal(df1["country"], df2["country"])


def test_builder_callable_with_depends_on() -> None:
    builder = DatasetBuilder(rows=50, seed=1)
    builder.add_rule(
        "doubled",
        rule=lambda d: d["x"] > 5,
        value=lambda d: d["x"] * 2,
        default=0,
        depends_on=["x"],
    )
    builder.add_distribution("x", dist="randint", low=0, high=10)
    df = builder.build()
    expected = np.where(df["x"] > 5, df["x"] * 2, 0)
    np.testing.assert_array_equal(df["doubled"].to_numpy(), expected)


def test_builder_numpy_export() -> None:
    builder = DatasetBuilder(rows=100, seed=42)
    builder.add_distribution("f1", dist="uniform", low=0.0, high=1.0)
    builder.add_distribution("f2", dist="normal", mean=0.0, std=1.0)
    builder.add_rule("y", rule="f1 > 0.5", value=1, default=0)

    full_arr = builder.build_numpy()
    assert full_arr.shape == (100, 3)

    x, y = builder.build_numpy(target="y")
    assert x.shape == (100, 2)
    assert y.shape == (100,)
    assert set(np.unique(y)).issubset({0, 1})

    with pytest.raises(SchemaError, match="not found"):
        builder.build_numpy(target="nonexistent")


def test_builder_validation_errors() -> None:
    # Unmatched rows without fallback
    b_unmatched = DatasetBuilder(rows=20, seed=42)
    b_unmatched.add_choice("country", choices=["MX", "US"])
    b_unmatched.add_distribution("spend", dist="normal", mean=10, std=1, when="country == 'MX'")
    with pytest.raises(SchemaError, match="not matched by any `when` branch"):
        b_unmatched.build()

    # Branch added after fallback
    b_after_fallback = DatasetBuilder(rows=10, seed=42)
    b_after_fallback.add_distribution("x", dist="uniform", low=0, high=1)
    with pytest.raises(SchemaError, match="already has a fallback branch"):
        b_after_fallback.add_distribution("x", dist="uniform", low=2, high=3, when="x > 0.5")

    # Circular dependency
    b_cycle = DatasetBuilder(rows=10, seed=42)
    b_cycle.add_distribution("a", dist="normal", mean="b + 1", std=1)
    b_cycle.add_distribution("b", dist="normal", mean="a + 1", std=1)
    with pytest.raises(CircularDependencyError):
        b_cycle.build()

    # Negative rows
    with pytest.raises(SchemaError, match="non-negative"):
        DatasetBuilder(rows=-5)