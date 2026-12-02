"""Tests for statistical & categorical sampling and seed determinism (FR-5, FR-9, NFR-2)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from vecgen.distributions import derive_column_rng, sample_choice, sample_distribution
from vecgen.exceptions import RuleEvaluationError, SchemaError


@pytest.mark.parametrize(
    ("dist", "params"),
    [
        ("uniform", {"low": 5.0, "high": 10.0}),
        ("normal", {"mean": 100.0, "std": 15.0}),
        ("lognormal", {"mean": 2.0, "sigma": 0.5}),
        ("exponential", {"scale": 3.0}),
        ("randint", {"low": 1, "high": 10}),
    ],
)
def test_distributions_and_determinism(dist: str, params: dict[str, float | int]) -> None:
    a = sample_distribution(dist=dist, size=500, params=params, seed=123)  # type: ignore[arg-type]
    b = sample_distribution(dist=dist, size=500, params=params, seed=123)  # type: ignore[arg-type]
    np.testing.assert_array_equal(a, b)
    assert a.shape == (500,)


def test_distribution_clip_dtype_and_zero_size() -> None:
    arr = sample_distribution(
        dist="normal",
        size=1_000,
        params={"mean": 50.0, "std": 30.0},
        clip=(18, 90),
        dtype="int64",
        seed=7,
    )
    assert arr.dtype == np.dtype("int64")
    assert arr.min() >= 18
    assert arr.max() <= 90

    empty = sample_distribution(dist="uniform", size=0, params={}, dtype="float32")
    assert empty.shape == (0,)
    assert empty.dtype == np.dtype("float32")


def test_expression_parameters() -> None:
    ctx = pd.DataFrame({"base": [10.0, 100.0, 1000.0]})
    arr = sample_distribution(
        dist="uniform",
        size=3,
        params={"low": "base", "high": "base + 1.0"},
        context=ctx,
        seed=42,
    )
    assert 10.0 <= arr[0] <= 11.0
    assert 100.0 <= arr[1] <= 101.0
    assert 1000.0 <= arr[2] <= 1001.0


def test_distribution_errors() -> None:
    with pytest.raises(SchemaError, match="requires a DataFrame context"):
        sample_distribution(dist="normal", size=5, params={"mean": "age * 10"})

    with pytest.raises(RuleEvaluationError, match="Failed to evaluate"):
        sample_distribution(
            dist="normal",
            size=2,
            params={"mean": "missing_col"},
            context=pd.DataFrame({"a": [1, 2]})
        )

    with pytest.raises(SchemaError, match="requires `low` and `high`"):
        sample_distribution(dist="randint", size=5, params={"low": 0})

    with pytest.raises(SchemaError, match="Unsupported distribution"):
        sample_distribution(dist="gamma", size=5, params={})  # type: ignore[arg-type]


def test_sample_choice_and_weights() -> None:
    out = sample_choice(choices=["A", "B", "C"], size=2_000, weights=[0.7, 0.2, 0.1], seed=42)
    freqs = pd.Series(out).value_counts(normalize=True)
    assert freqs["A"] > 0.65
    assert freqs["C"] < 0.15

    with pytest.raises(SchemaError, match="non-empty"):
        sample_choice(choices=[], size=10)
    with pytest.raises(SchemaError, match="length"):
        sample_choice(choices=["A", "B"], size=10, weights=[1.0])
    with pytest.raises(SchemaError, match="positive"):
        sample_choice(choices=["A", "B"], size=10, weights=[0.0, 0.0])


def test_derive_column_rng_isolation() -> None:
    r1 = derive_column_rng(42, "age").random(10)
    r2 = derive_column_rng(42, "age").random(10)
    r_other = derive_column_rng(42, "income").random(10)
    np.testing.assert_array_equal(r1, r2)
    assert not np.array_equal(r1, r_other)


def test_distribution_and_choice_edge_cases() -> None:
    rng = np.random.default_rng(123)
    s1 = sample_distribution(
        dist="normal",
        size=10,
        params={"mean": "2.0 + 3.0", "std": 1.0},
        context=pd.DataFrame({"a": range(10)}),
        clip=(None, None),
        seed=rng,
    )
    assert s1.shape == (10,)

    with pytest.raises(RuleEvaluationError, match="shape"):
        sample_distribution(
            dist="normal",
            size=3,
            params={"mean": "[1.0, 2.0]"},
            context=pd.DataFrame({"a": [1, 2, 3]}),
        )

    with pytest.raises(SchemaError, match="Unsupported parameter type"):
        sample_distribution(
            dist="normal",
            size=3,
            params={"mean": [1.0, 2.0, 3.0]},  # type: ignore[dict-item]
        )

    empty_choice = sample_choice(choices=["X", "Y"], size=0, dtype="object")
    assert empty_choice.shape == (0,)
    assert empty_choice.dtype == np.dtype("object")

    typed_choice = sample_choice(choices=[1, 2], size=5, dtype="float64", seed=1)
    assert typed_choice.dtype == np.dtype("float64")