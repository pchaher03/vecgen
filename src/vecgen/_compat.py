"""Internal adapters normalizing DataFrame, Series, and 1D/2D ndarray I/O."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
import pandas as pd

from vecgen.exceptions import SchemaError
from vecgen.types import ColRef, DataType

ContainerKind = Literal["dataframe", "series", "ndarray_1d", "ndarray_2d"]


@dataclass(frozen=True)
class NormalizedData:
    """Internal representation wrapping any supported DataType."""

    kind: ContainerKind
    frame: pd.DataFrame
    original: DataType
    series_name: Any = None
    col_names: tuple[str, ...] = ()


def normalize_input(
    data: DataType,
    *,
    columns: Sequence[str] | None = None,
    copy: bool = True,
) -> NormalizedData:
    """Convert a DataFrame, Series, or 1D/2D ndarray into a working DataFrame.

    Args:
        data: Input container (DataFrame, Series, or 1D/2D ndarray).
        columns: Optional column names when ``data`` is a 2D ndarray (or name for 1D/Series).
        copy: If True, ensures the working DataFrame owns a copy of the data (FR-8).
    """
    if isinstance(data, pd.DataFrame):
        frame = data.copy(deep=True) if copy else data
        return NormalizedData(
            kind="dataframe",
            frame=frame,
            original=data,
        )

    if isinstance(data, pd.Series):
        s = data.copy(deep=True) if copy else data
        col_label = columns[0] if columns else (s.name if s.name is not None else "__value__")
        frame = s.to_frame(name=col_label)
        return NormalizedData(
            kind="series",
            frame=frame,
            original=data,
            series_name=s.name,
            col_names=(str(col_label),),
        )

    if isinstance(data, np.ndarray):
        arr = data.copy() if copy else data
        if arr.ndim == 1:
            col_label = columns[0] if columns else "__value__"
            frame = pd.DataFrame({col_label: arr})
            return NormalizedData(
                kind="ndarray_1d",
                frame=frame,
                original=data,
                col_names=(col_label,),
            )
        if arr.ndim == 2:
            n_cols = arr.shape[1]
            if columns is not None:
                if len(columns) != n_cols:
                    raise SchemaError(
                        f"Expected {n_cols} column names for 2D array, got {len(columns)}."
                    )
                col_names = tuple(columns)
            else:
                col_names = tuple(f"col_{i}" for i in range(n_cols))
            frame = pd.DataFrame(arr, columns=list(col_names))
            return NormalizedData(
                kind="ndarray_2d",
                frame=frame,
                original=data,
                col_names=col_names,
            )
        raise SchemaError(f"Only 1D and 2D numpy arrays are supported, got {arr.ndim}D.")

    raise TypeError(
        f"Unsupported data type {type(data).__name__!r}. "
        "Expected pd.DataFrame, pd.Series, or 1D/2D np.ndarray."
    )


def resolve_column_name(norm: NormalizedData, col: ColRef | None) -> str:
    """Resolve a user-supplied column reference to the working DataFrame's column label."""
    if norm.kind in ("series", "ndarray_1d"):
        if col is not None and col != 0 and col != norm.col_names[0]:
            raise SchemaError(
                f"Cannot reference column {col!r} on a 1D {norm.kind}. "
                "Omit `col` or pass `col=0`."
            )
        return norm.col_names[0]

    if norm.kind == "ndarray_2d":
        if col is None:
            raise SchemaError("`col` must be specified when modifying a 2D numpy array.")
        if isinstance(col, int):
            if col < 0:
                col = len(norm.col_names) + col
            if not (0 <= col < len(norm.col_names)):
                raise SchemaError(
                    f"Column index {col} out of bounds for array with "
                    f"{len(norm.col_names)} columns."
                )
            return norm.col_names[col]
        if col in norm.frame.columns:
            return col
        raise SchemaError(f"Column {col!r} not found in 2D array columns {norm.col_names}.")

    # DataFrame
    if col is None:
        raise SchemaError("`col` must be specified when modifying a DataFrame.")
    if isinstance(col, int) and col not in norm.frame.columns:
        raise SchemaError(
            f"Column {col!r} not found in DataFrame. Pass a string column name."
        )
    return str(col)


def restore_output(norm: NormalizedData, frame: pd.DataFrame) -> DataType:
    """Convert the working DataFrame back into the exact original container type and metadata."""
    if norm.kind == "dataframe":
        return frame

    if norm.kind == "series":
        col_label = norm.col_names[0]
        out = frame[col_label]
        out.name = norm.series_name
        return out

    if norm.kind == "ndarray_1d":
        col_label = norm.col_names[0]
        return frame[col_label].to_numpy()

    # ndarray_2d
    assert isinstance(norm.original, np.ndarray)
    arr_out = frame.to_numpy()
    if arr_out.shape != norm.original.shape:
        raise SchemaError(
            f"Operation changed 2D array shape from {norm.original.shape} to {arr_out.shape}."
        )
    return arr_out


def make_nullable_if_needed(series: pd.Series) -> pd.Series:
    """Promote non-nullable integer/bool Series to pandas nullable dtypes before NaN injection."""
    if isinstance(series.dtype, pd.api.extensions.ExtensionDtype):
        return series
    if pd.api.types.is_integer_dtype(series.dtype):
        return series.astype("Int64")
    if pd.api.types.is_bool_dtype(series.dtype):
        return series.astype("boolean")
    return series