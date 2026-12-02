"""Tests for CorruptionReport manifest, serialization, merging, and evaluation (FR-10)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import vecgen as vg
from vecgen.exceptions import SchemaError


def test_report_summary_frame_and_json(tmp_path: Path) -> None:
    df = pd.DataFrame(
        {"a": [1.0, 2.0, 3.0, 4.0], "b": [10.0, 20.0, 30.0, 40.0]},
        index=["r0", "r1", "r2", "r3"]
    )

    dirty1, rep_null = vg.inject_nulls(
        df,
        cols=["a"],
        rate=0.25,
        seed=1,
        return_report=True
    )
    dirty2, rep_out = vg.inject_outliers(
        dirty1,
        cols=["b"],
        rate=0.25,
        magnitude=5.0,
        seed=2,
        return_report=True
    )
    _, rep_dup = vg.inject_duplicates(dirty2, rate=0.25, seed=3, return_report=True)

    combined = rep_null + rep_out + rep_dup
    assert len(combined) == 3

    summary = combined.summary()
    assert list(summary.columns) == ["kind", "column", "count"]
    assert dict(zip(summary["kind"], summary["count"])) == {"duplicate": 1, "null": 1, "outlier": 1}

    frame = combined.to_frame()
    assert len(frame) == 3
    assert set(frame["kind"]) == {"null", "outlier", "duplicate"}

    out_path = tmp_path / "manifest.json"
    raw_json = combined.to_json(str(out_path))
    parsed = json.loads(raw_json)
    assert parsed["n_rows"] == 5
    assert len(parsed["records"]) == 3
    assert out_path.read_text(encoding="utf-8") == raw_json


def test_report_evaluate_row_and_cell_modes() -> None:
    df = pd.DataFrame({"a": [1.0, 2.0, 3.0, 4.0], "b": [10.0, 20.0, 30.0, 40.0]})
    _, report = vg.inject_nulls(df, cols=["a"], rate=0.5, seed=42, return_report=True)
    truth_rows = sorted({r.row_position for r in report.records})
    assert len(truth_rows) == 2

    # 1. Exact row position list -> precision 1.0, recall 1.0
    res_exact = report.evaluate(truth_rows)
    assert res_exact.precision == 1.0
    assert res_exact.recall == 1.0
    assert res_exact.missed == []

    # 2. Partial detection with 1 false positive -> TP=1, FP=1, FN=1
    other_row = next(i for i in range(4) if i not in truth_rows)
    res_partial = report.evaluate([truth_rows[0], other_row])
    assert res_partial.true_positives == 1
    assert res_partial.false_positives == 1
    assert res_partial.false_negatives == 1
    assert res_partial.precision == 0.5
    assert res_partial.recall == 0.5
    assert res_partial.missed == [truth_rows[1]]

    # 3. 2D cell mask (pd.DataFrame)
    cell_mask = pd.DataFrame(False, index=df.index, columns=df.columns)
    for r in truth_rows:
        cell_mask.loc[r, "a"] = True
    res_cells = report.evaluate(cell_mask)
    assert res_cells.precision == 1.0
    assert res_cells.recall == 1.0

    # 4. Kind filtering when no records match kind
    res_empty_kind = report.evaluate([], kind="outlier")
    assert res_empty_kind.precision == 1.0
    assert res_empty_kind.recall == 1.0

    # 5. Invalid 3D array raises SchemaError
    with pytest.raises(SchemaError, match="1D array"):
        report.evaluate(np.zeros((2, 2, 2), dtype=bool))


def test_report_empty_and_detection_input_variants() -> None:
    empty = vg.CorruptionReport()
    assert list(empty.summary().columns) == ["kind", "column", "count"]
    assert list(empty.to_frame().columns)[:3] == ["row_position", "index_label", "column"]
    assert empty.__add__("not_a_report") is NotImplemented  # type: ignore[operator]

    df = pd.DataFrame({"a": [1.0, 2.0, 3.0, 4.0], "b": [10.0, 20.0, 30.0, 40.0]})
    dirty, rep_null = vg.inject_nulls(df, cols=["a"], rate=0.5, seed=42, return_report=True)
    _, rep_dup = vg.inject_duplicates(dirty, rate=0.25, seed=42, return_report=True)
    combined = rep_null + rep_dup

    null_rows = sorted({r.row_position for r in rep_null.records})
    bool_row_mask = np.array([i in null_rows for i in range(4)], dtype=bool)

    # 1. Boolean Series, int Series, 1D bool ndarray, 1D int ndarray, and bool list
    assert rep_null.evaluate(pd.Series(bool_row_mask)).recall == 1.0
    assert rep_null.evaluate(pd.Series(null_rows)).recall == 1.0
    assert rep_null.evaluate(bool_row_mask).recall == 1.0
    assert rep_null.evaluate(np.array(null_rows)).recall == 1.0
    assert rep_null.evaluate(bool_row_mask.tolist()).recall == 1.0
    assert rep_null.evaluate([]).recall == 0.0

    # 2. 2D boolean ndarray cell mask including duplicate row (column=None)
    cell_arr = np.zeros((5, 2), dtype=bool)
    for r in null_rows:
        cell_arr[r, 0] = True
    cell_arr[4, :] = True
    res_2d = combined.evaluate(cell_arr)
    assert res_2d.precision == 1.0
    assert res_2d.recall == 1.0