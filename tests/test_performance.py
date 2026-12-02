"""Performance benchmark tests verifying vectorization targets (NFR-1)."""

from __future__ import annotations

import time

import numpy as np
import pandas as pd

import vecgen as vg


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