"""Anomaly and noise injectors with optional ground-truth CorruptionReport (FR-6, FR-10)."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, Literal, overload

import numpy as np
import pandas as pd

from vecgen._compat import (
    NormalizedData,
    make_nullable_if_needed,
    normalize_input,
    resolve_column_name,
    restore_output,
)
from vecgen.distributions import resolve_rng
from vecgen.exceptions import SchemaError
from vecgen.report import CorruptionRecord, CorruptionReport
from vecgen.types import ColRef, DataType, NDArrayAny, SeedType


def _validate_rate(rate: float) -> None:
    if not (0.0 <= rate <= 1.0):
        raise SchemaError(f"`rate` must be between 0.0 and 1.0, got {rate}.")


def _resolve_target_columns(norm: NormalizedData, cols: Sequence[ColRef] | None) -> list[str]:
    if norm.kind in ("series", "ndarray_1d"):
        if cols is not None:
            return [resolve_column_name(norm, c) for c in cols]
        return [norm.col_names[0]]

    if cols is None:
        return list(norm.frame.columns)
    return [resolve_column_name(norm, c) for c in cols]


def _numpy_dtype_of(dtype: Any) -> np.dtype[Any]:
    """Return the NumPy dtype backing a NumPy or pandas nullable numeric dtype."""
    np_dtype = getattr(dtype, "numpy_dtype", dtype)
    resolved: np.dtype[Any] = np.dtype(np_dtype)
    return resolved


# ---------------------------------------------------------------------------
# inject_nulls
# ---------------------------------------------------------------------------


@overload
def inject_nulls(
    data: pd.DataFrame,
    *,
    cols: Sequence[ColRef] | None = ...,
    rate: float = ...,
    seed: SeedType = ...,
    inplace: bool = ...,
    return_report: Literal[False] = ...,
) -> pd.DataFrame: ...


@overload
def inject_nulls(
    data: pd.DataFrame,
    *,
    cols: Sequence[ColRef] | None = ...,
    rate: float = ...,
    seed: SeedType = ...,
    inplace: bool = ...,
    return_report: Literal[True],
) -> tuple[pd.DataFrame, CorruptionReport]: ...


@overload
def inject_nulls(
    data: pd.Series,
    *,
    cols: Sequence[ColRef] | None = ...,
    rate: float = ...,
    seed: SeedType = ...,
    inplace: bool = ...,
    return_report: Literal[False] = ...,
) -> pd.Series: ...


@overload
def inject_nulls(
    data: pd.Series,
    *,
    cols: Sequence[ColRef] | None = ...,
    rate: float = ...,
    seed: SeedType = ...,
    inplace: bool = ...,
    return_report: Literal[True],
) -> tuple[pd.Series, CorruptionReport]: ...


@overload
def inject_nulls(
    data: NDArrayAny,
    *,
    cols: Sequence[ColRef] | None = ...,
    rate: float = ...,
    seed: SeedType = ...,
    inplace: bool = ...,
    return_report: Literal[False] = ...,
) -> NDArrayAny: ...


@overload
def inject_nulls(
    data: NDArrayAny,
    *,
    cols: Sequence[ColRef] | None = ...,
    rate: float = ...,
    seed: SeedType = ...,
    inplace: bool = ...,
    return_report: Literal[True],
) -> tuple[NDArrayAny, CorruptionReport]: ...


def inject_nulls(
    data: DataType,
    *,
    cols: Sequence[ColRef] | None = None,
    rate: float = 0.05,
    seed: SeedType = None,
    inplace: bool = False,
    return_report: bool = False,
) -> DataType | tuple[DataType, CorruptionReport]:
    """Inject missing values (NaN / pd.NA) at ``rate`` into specified columns (FR-6, FR-10)."""
    _validate_rate(rate)
    norm = normalize_input(data, copy=not inplace)
    target_cols = _resolve_target_columns(norm, cols)
    n_rows = len(norm.frame)
    rng = resolve_rng(seed)

    records: list[CorruptionRecord] = []
    index_vals = norm.frame.index.to_numpy()
    updated_cols: dict[Any, pd.Series] = {}

    for col in target_cols:
        if col not in norm.frame.columns:
            raise SchemaError(f"Column {col!r} not found.")
        if n_rows == 0 or rate == 0.0:
            continue

        n_corrupt = round(n_rows * rate)
        if n_corrupt == 0:
            continue

        chosen_rows = np.sort(rng.choice(n_rows, size=n_corrupt, replace=False))
        series = norm.frame[col]

        # Promote integer/bool Series to nullable pandas dtypes so NaN/NA is preserved (NFR-4)
        if norm.kind in ("dataframe", "series"):
            series = make_nullable_if_needed(series)
        elif not pd.api.types.is_float_dtype(series.dtype) and not pd.api.types.is_object_dtype(
            series.dtype
        ):
            series = series.astype(np.float64)

        is_ext = isinstance(series.dtype, pd.api.extensions.ExtensionDtype)
        null_sentinel: Any = pd.NA if is_ext else np.nan

        if return_report:
            orig_vals = series.iloc[chosen_rows].astype(object).to_numpy()
            for row_pos, orig in zip(chosen_rows, orig_vals):
                records.append(
                    CorruptionRecord(
                        row_position=int(row_pos),
                        index_label=index_vals[row_pos],
                        column=col,
                        kind="null",
                        original_value=orig,
                        new_value=null_sentinel,
                    )
                )

        if is_ext:
            ext_arr = series.array.copy()
            ext_arr[chosen_rows] = pd.NA
            series = pd.Series(ext_arr, index=series.index, name=series.name, dtype=series.dtype)
        else:
            np_arr = series.to_numpy(copy=True)
            np_arr[chosen_rows] = np.nan
            series = pd.Series(np_arr, index=series.index, name=series.name, dtype=series.dtype)

        updated_cols[col] = series

    if updated_cols:
        new_frame = pd.DataFrame(
            {
                c: updated_cols[c] if c in updated_cols else norm.frame[c]
                for c in norm.frame.columns
            },
            index=norm.frame.index,
        )
        norm = NormalizedData(
            kind=norm.kind,
            frame=new_frame,
            original=norm.original,
            series_name=norm.series_name,
            col_names=norm.col_names,
        )

    out = _finalize_output(data, norm, inplace=inplace)
    if return_report:
        report = CorruptionReport(
            records=records,
            n_rows=n_rows,
            columns=tuple(norm.frame.columns.astype(str)),
        )
        return out, report
    return out


# ---------------------------------------------------------------------------
# inject_outliers
# ---------------------------------------------------------------------------


@overload
def inject_outliers(
    data: pd.DataFrame,
    *,
    cols: Sequence[ColRef] | None = ...,
    rate: float = ...,
    magnitude: float = ...,
    seed: SeedType = ...,
    inplace: bool = ...,
    return_report: Literal[False] = ...,
) -> pd.DataFrame: ...


@overload
def inject_outliers(
    data: pd.DataFrame,
    *,
    cols: Sequence[ColRef] | None = ...,
    rate: float = ...,
    magnitude: float = ...,
    seed: SeedType = ...,
    inplace: bool = ...,
    return_report: Literal[True],
) -> tuple[pd.DataFrame, CorruptionReport]: ...


@overload
def inject_outliers(
    data: pd.Series,
    *,
    cols: Sequence[ColRef] | None = ...,
    rate: float = ...,
    magnitude: float = ...,
    seed: SeedType = ...,
    inplace: bool = ...,
    return_report: Literal[False] = ...,
) -> pd.Series: ...


@overload
def inject_outliers(
    data: pd.Series,
    *,
    cols: Sequence[ColRef] | None = ...,
    rate: float = ...,
    magnitude: float = ...,
    seed: SeedType = ...,
    inplace: bool = ...,
    return_report: Literal[True],
) -> tuple[pd.Series, CorruptionReport]: ...


@overload
def inject_outliers(
    data: NDArrayAny,
    *,
    cols: Sequence[ColRef] | None = ...,
    rate: float = ...,
    magnitude: float = ...,
    seed: SeedType = ...,
    inplace: bool = ...,
    return_report: Literal[False] = ...,
) -> NDArrayAny: ...


@overload
def inject_outliers(
    data: NDArrayAny,
    *,
    cols: Sequence[ColRef] | None = ...,
    rate: float = ...,
    magnitude: float = ...,
    seed: SeedType = ...,
    inplace: bool = ...,
    return_report: Literal[True],
) -> tuple[NDArrayAny, CorruptionReport]: ...


def inject_outliers(
    data: DataType,
    *,
    cols: Sequence[ColRef] | None = None,
    rate: float = 0.05,
    magnitude: float = 5.0,
    seed: SeedType = None,
    inplace: bool = False,
    return_report: bool = False,
) -> DataType | tuple[DataType, CorruptionReport]:
    """Inject numeric outliers shifted by ``±magnitude * std`` into numeric columns."""
    _validate_rate(rate)
    if magnitude <= 0:
        raise SchemaError(f"`magnitude` must be positive, got {magnitude}.")

    norm = normalize_input(data, copy=not inplace)
    if cols is None:
        target_cols = [
            str(c)
            for c in norm.frame.columns
            if pd.api.types.is_numeric_dtype(norm.frame[c].dtype)
            and not pd.api.types.is_bool_dtype(norm.frame[c].dtype)
        ]
    else:
        target_cols = _resolve_target_columns(norm, cols)

    n_rows = len(norm.frame)
    rng = resolve_rng(seed)
    records: list[CorruptionRecord] = []
    index_vals = norm.frame.index.to_numpy()

    for col in target_cols:
        if col not in norm.frame.columns:
            raise SchemaError(f"Column {col!r} not found.")
        series = norm.frame[col]
        if not pd.api.types.is_numeric_dtype(series.dtype) or pd.api.types.is_bool_dtype(
            series.dtype
        ):
            raise SchemaError(f"Cannot inject numeric outliers into non-numeric column {col!r}.")

        if n_rows == 0 or rate == 0.0:
            continue
        n_corrupt = round(n_rows * rate)
        if n_corrupt == 0:
            continue

        chosen_rows = np.sort(rng.choice(n_rows, size=n_corrupt, replace=False))
        signs = rng.choice(np.array([-1.0, 1.0]), size=n_corrupt)

        col_vals = series.to_numpy(dtype=np.float64, na_value=np.nan)
        std = float(np.nanstd(col_vals))
        scale = std if std > 0.0 else (float(np.nanmean(np.abs(col_vals))) or 1.0)
        deltas = signs * magnitude * scale

        orig_slice = series.iloc[chosen_rows].to_numpy()
        new_slice = col_vals[chosen_rows] + deltas

        target_np_dtype = _numpy_dtype_of(series.dtype)
        if pd.api.types.is_integer_dtype(series.dtype):
            casted_new: NDArrayAny = np.round(new_slice).astype(target_np_dtype)
        else:
            casted_new = new_slice.astype(target_np_dtype)

        if return_report:
            for row_pos, orig, updated in zip(chosen_rows, orig_slice, casted_new):
                records.append(
                    CorruptionRecord(
                        row_position=int(row_pos),
                        index_label=index_vals[row_pos],
                        column=col,
                        kind="outlier",
                        original_value=orig,
                        new_value=updated,
                    )
                )

        series.iloc[chosen_rows] = casted_new
        norm.frame[col] = series

    out = _finalize_output(data, norm, inplace=inplace)
    if return_report:
        report = CorruptionReport(
            records=records,
            n_rows=n_rows,
            columns=tuple(norm.frame.columns.astype(str)),
        )
        return out, report
    return out


# ---------------------------------------------------------------------------
# inject_duplicates
# ---------------------------------------------------------------------------


@overload
def inject_duplicates(
    data: pd.DataFrame,
    *,
    rate: float = ...,
    seed: SeedType = ...,
    return_report: Literal[False] = ...,
) -> pd.DataFrame: ...


@overload
def inject_duplicates(
    data: pd.DataFrame,
    *,
    rate: float = ...,
    seed: SeedType = ...,
    return_report: Literal[True],
) -> tuple[pd.DataFrame, CorruptionReport]: ...


@overload
def inject_duplicates(
    data: pd.Series,
    *,
    rate: float = ...,
    seed: SeedType = ...,
    return_report: Literal[False] = ...,
) -> pd.Series: ...


@overload
def inject_duplicates(
    data: pd.Series,
    *,
    rate: float = ...,
    seed: SeedType = ...,
    return_report: Literal[True],
) -> tuple[pd.Series, CorruptionReport]: ...


@overload
def inject_duplicates(
    data: NDArrayAny,
    *,
    rate: float = ...,
    seed: SeedType = ...,
    return_report: Literal[False] = ...,
) -> NDArrayAny: ...


@overload
def inject_duplicates(
    data: NDArrayAny,
    *,
    rate: float = ...,
    seed: SeedType = ...,
    return_report: Literal[True],
) -> tuple[NDArrayAny, CorruptionReport]: ...


def inject_duplicates(
    data: DataType,
    *,
    rate: float = 0.05,
    seed: SeedType = None,
    return_report: bool = False,
) -> DataType | tuple[DataType, CorruptionReport]:
    """Append duplicated rows at the end so earlier row positions remain valid (FR-6, FR-10)."""
    _validate_rate(rate)
    norm = normalize_input(data, copy=True)
    n_rows = len(norm.frame)
    rng = resolve_rng(seed)

    records: list[CorruptionRecord] = []
    if n_rows > 0 and rate > 0.0:
        n_dups = round(n_rows * rate)
        if n_dups > 0:
            source_positions = rng.choice(n_rows, size=n_dups, replace=True)
            dup_rows = norm.frame.iloc[source_positions].copy()
            combined = pd.concat([norm.frame, dup_rows], axis=0)

            if return_report:
                orig_index = norm.frame.index.to_numpy()
                for offset, src_pos in enumerate(source_positions):
                    out_pos = n_rows + offset
                    records.append(
                        CorruptionRecord(
                            row_position=int(out_pos),
                            index_label=orig_index[src_pos],
                            column=None,
                            kind="duplicate",
                            original_value=None,
                            new_value=int(src_pos),
                            source_row=int(src_pos),
                        )
                    )
            norm = NormalizedData(
                kind=norm.kind,
                frame=combined,
                original=norm.original,
                series_name=norm.series_name,
                col_names=norm.col_names,
            )

    out = _restore_with_new_length(norm)
    if return_report:
        report = CorruptionReport(
            records=records,
            n_rows=len(norm.frame),
            columns=tuple(norm.frame.columns.astype(str)),
        )
        return out, report
    return out


def _finalize_output(data: DataType, norm: NormalizedData, *, inplace: bool) -> DataType:
    if inplace:
        if isinstance(data, pd.DataFrame):
            for col in norm.frame.columns:
                data[col] = norm.frame[col]
            return data
        if isinstance(data, pd.Series):
            data.iloc[:] = norm.frame[norm.col_names[0]].to_numpy()
            return data
        if isinstance(data, np.ndarray):
            if data.ndim == 1:
                data[:] = norm.frame[norm.col_names[0]].to_numpy()
            else:
                data[:, :] = norm.frame.to_numpy()
            return data
    return restore_output(norm, norm.frame)


def _restore_with_new_length(norm: NormalizedData) -> DataType:
    if norm.kind == "ndarray_2d":
        return norm.frame.to_numpy()
    return restore_output(norm, norm.frame)