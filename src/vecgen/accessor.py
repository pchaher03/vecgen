"""Custom pandas DataFrame and Series `.gen` accessor registration (FR-1, FR-7)."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, Literal, overload

import pandas as pd

from vecgen.engine import _UNSET, case_when, set_values
from vecgen.noise import inject_duplicates, inject_nulls, inject_outliers
from vecgen.report import CorruptionReport
from vecgen.types import ColRef, RuleType, SeedType, ValueType


@pd.api.extensions.register_dataframe_accessor("gen")
class VecgenDataFrameAccessor:
    """Ergonomic ``df.gen.*`` accessor wrapping vecgen transformations (FR-7)."""

    def __init__(self, pandas_obj: pd.DataFrame) -> None:
        self._obj = pandas_obj

    def apply_rule(
        self,
        *,
        col: ColRef,
        rule: RuleType,
        value: ValueType,
        default: Any = _UNSET,
        inplace: bool = False,
    ) -> pd.DataFrame:
        """Apply a single conditional rule to produce or update ``col``."""
        return set_values(
            self._obj,
            col=col,
            rule=rule,
            value=value,
            default=default,
            inplace=inplace,
        )

    def case_when(
        self,
        *,
        col: ColRef,
        cases: Sequence[tuple[RuleType, ValueType]],
        default: Any = _UNSET,
        inplace: bool = False,
    ) -> pd.DataFrame:
        """Apply ordered multi-condition CASE WHEN rules to ``col``."""
        return case_when(
            self._obj,
            col=col,
            cases=cases,
            default=default,
            inplace=inplace,
        )

    @overload
    def inject_nulls(
        self,
        *,
        cols: Sequence[ColRef] | None = ...,
        rate: float = ...,
        seed: SeedType = ...,
        inplace: bool = ...,
        return_report: Literal[False] = ...,
    ) -> pd.DataFrame: ...

    @overload
    def inject_nulls(
        self,
        *,
        cols: Sequence[ColRef] | None = ...,
        rate: float = ...,
        seed: SeedType = ...,
        inplace: bool = ...,
        return_report: Literal[True],
    ) -> tuple[pd.DataFrame, CorruptionReport]: ...

    def inject_nulls(
        self,
        *,
        cols: Sequence[ColRef] | None = None,
        rate: float = 0.05,
        seed: SeedType = None,
        inplace: bool = False,
        return_report: bool = False,
    ) -> pd.DataFrame | tuple[pd.DataFrame, CorruptionReport]:
        """Inject missing values into specified columns."""
        if return_report:
            return inject_nulls(
                self._obj, cols=cols, rate=rate, seed=seed, inplace=inplace, return_report=True
            )
        return inject_nulls(
            self._obj, cols=cols, rate=rate, seed=seed, inplace=inplace, return_report=False
        )

    @overload
    def inject_outliers(
        self,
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
        self,
        *,
        cols: Sequence[ColRef] | None = ...,
        rate: float = ...,
        magnitude: float = ...,
        seed: SeedType = ...,
        inplace: bool = ...,
        return_report: Literal[True],
    ) -> tuple[pd.DataFrame, CorruptionReport]: ...

    def inject_outliers(
        self,
        *,
        cols: Sequence[ColRef] | None = None,
        rate: float = 0.05,
        magnitude: float = 5.0,
        seed: SeedType = None,
        inplace: bool = False,
        return_report: bool = False,
    ) -> pd.DataFrame | tuple[pd.DataFrame, CorruptionReport]:
        """Inject numeric outliers into specified columns."""
        if return_report:
            return inject_outliers(
                self._obj,
                cols=cols,
                rate=rate,
                magnitude=magnitude,
                seed=seed,
                inplace=inplace,
                return_report=True,
            )
        return inject_outliers(
            self._obj,
            cols=cols,
            rate=rate,
            magnitude=magnitude,
            seed=seed,
            inplace=inplace,
            return_report=False,
        )

    @overload
    def inject_duplicates(
        self,
        *,
        rate: float = ...,
        seed: SeedType = ...,
        return_report: Literal[False] = ...,
    ) -> pd.DataFrame: ...

    @overload
    def inject_duplicates(
        self,
        *,
        rate: float = ...,
        seed: SeedType = ...,
        return_report: Literal[True],
    ) -> tuple[pd.DataFrame, CorruptionReport]: ...

    def inject_duplicates(
        self,
        *,
        rate: float = 0.05,
        seed: SeedType = None,
        return_report: bool = False,
    ) -> pd.DataFrame | tuple[pd.DataFrame, CorruptionReport]:
        """Append duplicated rows at the end of the DataFrame."""
        if return_report:
            return inject_duplicates(self._obj, rate=rate, seed=seed, return_report=True)
        return inject_duplicates(self._obj, rate=rate, seed=seed, return_report=False)


@pd.api.extensions.register_series_accessor("gen")
class VecgenSeriesAccessor:
    """Ergonomic ``s.gen.*`` accessor wrapping vecgen Series transformations (FR-7)."""

    def __init__(self, pandas_obj: pd.Series) -> None:
        self._obj = pandas_obj

    def apply_rule(
        self,
        *,
        rule: RuleType,
        value: ValueType,
        default: Any = _UNSET,
        inplace: bool = False,
    ) -> pd.Series:
        """Apply a single conditional rule to the Series."""
        return set_values(
            self._obj,
            rule=rule,
            value=value,
            default=default,
            inplace=inplace,
        )

    def case_when(
        self,
        *,
        cases: Sequence[tuple[RuleType, ValueType]],
        default: Any = _UNSET,
        inplace: bool = False,
    ) -> pd.Series:
        """Apply ordered multi-condition CASE WHEN rules to the Series."""
        return case_when(
            self._obj,
            cases=cases,
            default=default,
            inplace=inplace,
        )