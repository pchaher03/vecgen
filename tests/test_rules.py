"""Tests for rule evaluation and AST dependency extraction (FR-3, FR-9)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from vecgen._compat import normalize_input
from vecgen.exceptions import RuleEvaluationError
from vecgen.rules import evaluate_rule, extract_dependencies


def test_extract_dependencies() -> None:
    assert extract_dependencies("age >= 21 and country in ['MX', 'US']") == {"age", "country"}
    assert extract_dependencies("log(income + 1) * round(tax_rate, 2)") == {"income", "tax_rate"}
    assert extract_dependencies("age > @min_age", known_columns={"age", "spend"}) == {"age"}
    assert extract_dependencies("") == set()


def test_extract_dependencies_syntax_error() -> None:
    with pytest.raises(RuleEvaluationError, match="Invalid syntax"):
        extract_dependencies("age >= ")


def test_evaluate_rule_formats(sample_df: pd.DataFrame) -> None:
    norm = normalize_input(sample_df)

    # 1. Query string
    m_str = evaluate_rule("age >= 30 and country == 'MX'", norm)
    np.testing.assert_array_equal(m_str, np.array([False, False, False, True, False]))

    # 2. Callable
    m_fn = evaluate_rule(lambda d: d["spend"] >= 150.0, norm, raw_input=sample_df)
    np.testing.assert_array_equal(m_fn, np.array([False, True, True, False, True]))

    # 3. Boolean Series with NA
    s_mask = pd.Series([True, pd.NA, False, True, False], index=sample_df.index, dtype="boolean")
    m_ser = evaluate_rule(s_mask, norm)
    np.testing.assert_array_equal(m_ser, np.array([True, False, False, True, False]))

    # 4. Sequence of bools & scalar bool
    np.testing.assert_array_equal(
        evaluate_rule([True, False, True, False, True], norm),
        np.array([True, False, True, False, True]),
    )
    np.testing.assert_array_equal(evaluate_rule(True, norm), np.ones(5, dtype=bool))


def test_evaluate_rule_errors(sample_df: pd.DataFrame) -> None:
    norm = normalize_input(sample_df)

    with pytest.raises(RuleEvaluationError, match="empty"):
        evaluate_rule("   ", norm)

    with pytest.raises(RuleEvaluationError, match="Failed to evaluate"):
        evaluate_rule("nonexistent_col > 5", norm)

    with pytest.raises(RuleEvaluationError, match="1D boolean mask"):
        evaluate_rule(np.ones((5, 2), dtype=bool), norm)

    with pytest.raises(RuleEvaluationError, match="length"):
        evaluate_rule(np.array([True, False]), norm)

    with pytest.raises(RuleEvaluationError, match="unsupported mask type"):
        evaluate_rule(123, norm)  # type: ignore[arg-type]