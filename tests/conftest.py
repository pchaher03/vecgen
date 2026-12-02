"""Shared pytest fixtures for vecgen tests."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest


@pytest.fixture
def sample_df() -> pd.DataFrame:
    """Standard mixed-dtype DataFrame with non-default index."""
    return pd.DataFrame(
        {
            "age": [17, 25, 68, 42, 31],
            "spend": [20.0, 150.0, 300.0, 85.0, 210.0],
            "country": ["MX", "US", "CA", "MX", "US"],
        },
        index=pd.Index(["r1", "r2", "r3", "r4", "r5"], name="row_id"),
    )


@pytest.fixture
def sample_series() -> pd.Series:
    """Standard named pandas Series with custom index."""
    return pd.Series([10.0, 50.0, 120.0, 80.0], index=[100, 101, 102, 103], name="amount")


@pytest.fixture
def sample_arr_1d() -> np.ndarray:
    """Standard 1D float64 NumPy array."""
    return np.array([10.0, 50.0, 120.0, 80.0], dtype=np.float64)


@pytest.fixture
def sample_arr_2d() -> np.ndarray:
    """Standard 2D float64 NumPy array."""
    return np.array(
        [
            [17.0, 20.0],
            [25.0, 150.0],
            [68.0, 300.0],
            [42.0, 85.0],
        ],
        dtype=np.float64,
    )