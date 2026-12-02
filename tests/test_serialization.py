"""Tests for DatasetBuilder JSON serialization and deserialization (FR-11, NFR-3)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from vecgen import DatasetBuilder, SchemaError


def _sample_complex_builder() -> DatasetBuilder:
    builder = DatasetBuilder(rows=250, seed=42)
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
    return builder


def test_builder_json_roundtrip_produces_identical_dataset(tmp_path: Path) -> None:
    builder = _sample_complex_builder()
    expected_df = builder.build()

    # 1. String round-trip
    json_str = builder.to_json()
    reloaded_from_str = DatasetBuilder.from_json(json_str)
    pd.testing.assert_frame_equal(reloaded_from_str.build(), expected_df)

    # 2. File path round-trip (str and Path)
    out_file = tmp_path / "orders_v1.json"
    builder.to_json(out_file)
    reloaded_from_path = DatasetBuilder.from_json(out_file)
    reloaded_from_str_path = DatasetBuilder.from_json(str(out_file))
    pd.testing.assert_frame_equal(reloaded_from_path.build(), expected_df)
    pd.testing.assert_frame_equal(reloaded_from_str_path.build(), expected_df)

    # 3. Dict round-trip
    as_dict = builder.to_dict()
    reloaded_from_dict = DatasetBuilder.from_dict(as_dict)
    pd.testing.assert_frame_equal(reloaded_from_dict.build(), expected_df)


def test_builder_serialization_rejects_callables_and_masks() -> None:
    # Callable in `when`
    b_when_fn = DatasetBuilder(rows=10, seed=1)
    b_when_fn.add_distribution("age", dist="randint", low=18, high=60)
    b_when_fn.add_distribution(
        "spend",
        dist="normal",
        mean=10,
        std=1,
        when=lambda d: d["age"] > 30,
        depends_on=["age"],
    )
    with pytest.raises(SchemaError, match="spend"):
        b_when_fn.to_json()

    # Boolean mask in `rule`
    b_mask_rule = DatasetBuilder(rows=5, seed=1)
    b_mask_rule.add_rule(
        "flag", rule=np.array([True, False, True, False, True]), value=1, default=0
    )
    with pytest.raises(SchemaError, match="flag"):
        b_mask_rule.to_dict()

    # Callable in `value`
    b_val_fn = DatasetBuilder(rows=5, seed=1)
    b_val_fn.add_distribution("x", dist="uniform", low=0, high=1)
    b_val_fn.add_rule("y", rule="x > 0.5", value=lambda d: d["x"] * 2, default=0)
    with pytest.raises(SchemaError, match="y"):
        b_val_fn.to_json()


def test_builder_deserialization_validation_errors() -> None:
    with pytest.raises(SchemaError, match="Invalid builder JSON"):
        DatasetBuilder.from_json("{not valid json")

    with pytest.raises(SchemaError, match="JSON object"):
        DatasetBuilder.from_json("[1, 2, 3]")

    with pytest.raises(SchemaError, match="integer `rows`"):
        DatasetBuilder.from_dict({"rows": "100", "columns": {}})

    with pytest.raises(SchemaError, match="`seed`"):
        DatasetBuilder.from_dict({"rows": 10, "seed": "abc", "columns": {}})

    with pytest.raises(SchemaError, match="unsupported distribution"):
        DatasetBuilder.from_dict(
            {
                "rows": 10,
                "seed": 1,
                "columns": {"x": [{"kind": "distribution", "dist": "gamma", "params": {}}]},
            }
        )

    raw = json.dumps(
        {
            "rows": 10,
            "seed": 1,
            "columns": {"x": [{"kind": "unknown_kind"}]},
        }
    )
    with pytest.raises(SchemaError, match="unsupported branch kind"):
        DatasetBuilder.from_json(raw)