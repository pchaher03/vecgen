"""Ground-truth manifest and evaluation metrics for data corruption (FR-10)."""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any, Literal, cast

import numpy as np
import pandas as pd

from vecgen.exceptions import SchemaError
from vecgen.types import BoolArray

CorruptionKind = Literal["null", "duplicate", "outlier"]


@dataclass(frozen=True)
class CorruptionRecord:
    """Single row/cell change recorded by an anomaly injector."""

    row_position: int
    index_label: Any
    column: str | None
    kind: CorruptionKind
    original_value: Any
    new_value: Any
    source_row: int | None = None


@dataclass(frozen=True)
class EvaluationResult:
    """Precision/recall comparison between pipeline flags and a CorruptionReport."""

    precision: float
    recall: float
    true_positives: int
    false_positives: int
    false_negatives: int
    missed: list[int]


@dataclass
class CorruptionReport:
    """Ground-truth manifest of injected corruptions (FR-10)."""

    records: list[CorruptionRecord] = field(default_factory=list)
    n_rows: int = 0
    columns: tuple[str, ...] = ()

    def __len__(self) -> int:
        return len(self.records)

    def __add__(self, other: CorruptionReport) -> CorruptionReport:
        if not isinstance(other, CorruptionReport):
            return NotImplemented
        merged_cols = tuple(dict.fromkeys([*self.columns, *other.columns]))
        return CorruptionReport(
            records=[*self.records, *other.records],
            n_rows=max(self.n_rows, other.n_rows),
            columns=merged_cols,
        )

    def summary(self) -> pd.DataFrame:
        """Return counts grouped by corruption ``kind`` and ``column``."""
        if not self.records:
            return cast(pd.DataFrame, pd.DataFrame(columns=["kind", "column", "count"]))
        df = self.to_frame()
        df["column"] = df["column"].fillna("<row>")
        grouped: pd.DataFrame = (
            df.groupby(["kind", "column"], dropna=False, sort=True)
            .size()
            .reset_index(name="count")
        )
        return grouped

    def to_frame(self) -> pd.DataFrame:
        """Convert the manifest into a ``pd.DataFrame`` of individual changes."""
        cols = [
            "row_position",
            "index_label",
            "column",
            "kind",
            "original_value",
            "new_value",
            "source_row",
        ]
        if not self.records:
            return cast(pd.DataFrame, pd.DataFrame(columns=cols))
        rows = [
            {
                "row_position": r.row_position,
                "index_label": r.index_label,
                "column": r.column,
                "kind": r.kind,
                "original_value": r.original_value,
                "new_value": r.new_value,
                "source_row": r.source_row,
            }
            for r in self.records
        ]
        return cast(pd.DataFrame, pd.DataFrame(rows, columns=cols))

    def to_json(self, path: str | None = None, *, indent: int = 2) -> str:
        """Serialize the manifest to a JSON string (and optionally write to ``path``)."""
        payload = {
            "n_rows": self.n_rows,
            "columns": list(self.columns),
            "records": [
                {
                    "row_position": r.row_position,
                    "index_label": _json_safe(r.index_label),
                    "column": r.column,
                    "kind": r.kind,
                    "original_value": _json_safe(r.original_value),
                    "new_value": _json_safe(r.new_value),
                    "source_row": r.source_row,
                }
                for r in self.records
            ],
        }
        serialized = json.dumps(payload, indent=indent)
        if path is not None:
            with open(path, "w", encoding="utf-8") as fh:
                fh.write(serialized)
        return serialized

    def evaluate(
        self,
        detected: BoolArray | pd.Series | pd.DataFrame | Sequence[int],
        *,
        kind: CorruptionKind | None = None,
    ) -> EvaluationResult:
        """Compare detector flags against ground-truth corruptions (FR-10).

        Args:
            detected: Boolean 1D row mask, boolean 2D cell mask (matching ``n_rows x n_cols``),
                or sequence of integer row positions flagged by a detector.
            kind: Optional filter to evaluate only ``"null"``, ``"duplicate"``, or ``"outlier"``.
        """
        filtered = [r for r in self.records if kind is None or r.kind == kind]

        if isinstance(detected, pd.DataFrame):
            cell_mask = detected.to_numpy(dtype=np.bool_)
            return self._evaluate_cell_mask(cell_mask, filtered)

        if isinstance(detected, np.ndarray) and detected.ndim == 2:
            return self._evaluate_cell_mask(detected.astype(np.bool_, copy=False), filtered)

        # Row-level evaluation (1D boolean mask or sequence of integer row positions)
        truth_rows = {r.row_position for r in filtered}
        flagged_rows = self._coerce_detected_rows(detected)

        tp = len(truth_rows & flagged_rows)
        fp = len(flagged_rows - truth_rows)
        fn = len(truth_rows - flagged_rows)
        missed = sorted(truth_rows - flagged_rows)

        precision = tp / (tp + fp) if (tp + fp) > 0 else (1.0 if fn == 0 else 0.0)
        recall = tp / (tp + fn) if (tp + fn) > 0 else 1.0
        return EvaluationResult(
            precision=precision,
            recall=recall,
            true_positives=tp,
            false_positives=fp,
            false_negatives=fn,
            missed=missed,
        )

    def _evaluate_cell_mask(
        self,
        cell_mask: BoolArray,
        records: list[CorruptionRecord],
    ) -> EvaluationResult:
        col_to_idx = {col: i for i, col in enumerate(self.columns)}
        truth_cells: set[tuple[int, int]] = set()
        for r in records:
            if r.column is None:
                for c_idx in range(len(self.columns)):
                    truth_cells.add((r.row_position, c_idx))
            elif r.column in col_to_idx:
                truth_cells.add((r.row_position, col_to_idx[r.column]))

        row_indices, col_indices = np.nonzero(cell_mask)
        flagged_cells = {(int(r), int(c)) for r, c in zip(row_indices, col_indices)}

        tp = len(truth_cells & flagged_cells)
        fp = len(flagged_cells - truth_cells)
        fn = len(truth_cells - flagged_cells)
        missed = sorted({r for r, _ in (truth_cells - flagged_cells)})

        precision = tp / (tp + fp) if (tp + fp) > 0 else (1.0 if fn == 0 else 0.0)
        recall = tp / (tp + fn) if (tp + fn) > 0 else 1.0
        return EvaluationResult(
            precision=precision,
            recall=recall,
            true_positives=tp,
            false_positives=fp,
            false_negatives=fn,
            missed=missed,
        )

    def _coerce_detected_rows(
        self,
        detected: BoolArray | pd.Series | Sequence[int],
    ) -> set[int]:
        if isinstance(detected, pd.Series):
            arr = detected.to_numpy()
            if arr.dtype == np.bool_:
                return {int(i) for i in np.nonzero(arr)[0]}
            return {int(v) for v in arr}

        if isinstance(detected, np.ndarray):
            if detected.ndim != 1:
                raise SchemaError(
                    f"Expected 1D array for row detection, got {detected.ndim}D."
                )
            if detected.dtype == np.bool_:
                return {int(i) for i in np.nonzero(detected)[0]}
            return {int(v) for v in detected}

        seq = list(detected)
        if not seq:
            return set()
        if all(isinstance(x, (bool, np.bool_)) for x in seq):
            return {i for i, flag in enumerate(seq) if flag}
        return {int(x) for x in seq}


def _json_safe(val: Any) -> Any:
    """Convert NumPy/pandas scalars and NA values into JSON-serializable Python values."""
    if val is None or val is pd.NA:
        return None
    if isinstance(val, (float, np.floating)) and np.isnan(val):
        return None
    if isinstance(val, np.generic):
        return val.item()
    return val