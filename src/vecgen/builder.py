"""Declarative DatasetBuilder with conditional branches and column dependency resolution."""

from __future__ import annotations

import os
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal, overload

import numpy as np
import pandas as pd

from vecgen._compat import NormalizedData
from vecgen._graph import resolve_execution_order
from vecgen.distributions import derive_column_rng, sample_choice, sample_distribution
from vecgen.engine import _resolve_value_array
from vecgen.exceptions import SchemaError
from vecgen.rules import evaluate_rule, extract_dependencies
from vecgen.types import BoolArray, DistName, NDArrayAny, RuleType, ValueType

BranchKind = Literal["distribution", "choice", "rule"]


@dataclass
class _ColumnBranch:
    """Single conditional or fallback definition for a column."""

    kind: BranchKind
    when: RuleType | None = None
    depends_on: set[str] = field(default_factory=set)
    # Distribution fields
    dist: DistName | None = None
    params: dict[str, int | float | str] = field(default_factory=dict)
    clip: tuple[float | None, float | None] | None = None
    dtype: str | None = None
    # Choice fields
    choices: list[Any] = field(default_factory=list)
    weights: list[float] | None = None
    # Rule fields
    rule: RuleType | None = None
    value: ValueType = None
    default: ValueType = None


class DatasetBuilder:
    """Declarative generator for synthetic DataFrames and NumPy arrays (FR-2, FR-9)."""

    def __init__(self, rows: int, *, seed: int | None = None) -> None:
        if rows < 0:
            raise SchemaError(f"`rows` must be non-negative, got {rows}.")
        self.rows = rows
        self.seed = seed
        self._columns: dict[str, list[_ColumnBranch]] = {}

    def add_distribution(
        self,
        col: str,
        *,
        dist: DistName,
        when: RuleType | None = None,
        depends_on: Sequence[str] | None = None,
        clip: tuple[float | None, float | None] | None = None,
        dtype: str | None = None,
        **params: int | float | str,
    ) -> DatasetBuilder:
        """Add a statistical distribution branch for ``col``."""
        deps = self._collect_branch_deps(
            when=when,
            depends_on=depends_on,
            expressions=[v for v in params.values() if isinstance(v, str)],
        )
        branch = _ColumnBranch(
            kind="distribution",
            when=when,
            depends_on=deps,
            dist=dist,
            params=dict(params),
            clip=clip,
            dtype=dtype,
        )
        self._register_branch(col, branch)
        return self

    def add_choice(
        self,
        col: str,
        *,
        choices: Sequence[Any],
        weights: Sequence[float] | None = None,
        when: RuleType | None = None,
        depends_on: Sequence[str] | None = None,
        dtype: str | None = None,
    ) -> DatasetBuilder:
        """Add a discrete categorical choice branch for ``col``."""
        deps = self._collect_branch_deps(when=when, depends_on=depends_on, expressions=[])
        branch = _ColumnBranch(
            kind="choice",
            when=when,
            depends_on=deps,
            choices=list(choices),
            weights=list(weights) if weights is not None else None,
            dtype=dtype,
        )
        self._register_branch(col, branch)
        return self

    def add_rule(
        self,
        col: str,
        *,
        rule: RuleType,
        value: ValueType,
        default: ValueType = None,
        when: RuleType | None = None,
        depends_on: Sequence[str] | None = None,
    ) -> DatasetBuilder:
        """Add a conditional rule-based assignment branch for ``col``."""
        exprs = [rule] if isinstance(rule, str) else []
        deps = self._collect_branch_deps(when=when, depends_on=depends_on, expressions=exprs)
        branch = _ColumnBranch(
            kind="rule",
            when=when,
            depends_on=deps,
            rule=rule,
            value=value,
            default=default,
        )
        self._register_branch(col, branch)
        return self

    def build(self, *, rows: int | None = None) -> pd.DataFrame:
        """Generate the synthetic dataset as a ``pd.DataFrame`` (FR-2, FR-9)."""
        n_rows = self.rows if rows is None else rows
        if n_rows < 0:
            raise SchemaError(f"`rows` must be non-negative, got {n_rows}.")

        if not self._columns:
            empty: pd.DataFrame = pd.DataFrame(index=pd.RangeIndex(n_rows))
            return empty

        col_order = list(self._columns.keys())
        dep_map: dict[str, set[str]] = {
            col: set().union(*(b.depends_on for b in branches))
            for col, branches in self._columns.items()
        }
        exec_order = resolve_execution_order(col_order, dep_map)

        frame = pd.DataFrame(index=pd.RangeIndex(n_rows))
        for col in exec_order:
            col_rng = derive_column_rng(self.seed, col)
            frame[col] = self._evaluate_column(col, frame=frame, n_rows=n_rows, rng=col_rng)

        # Return columns in user declaration order
        result: pd.DataFrame = frame[col_order]
        return result

    @overload
    def build_numpy(
        self,
        *,
        target: None = None,
        rows: int | None = None,
        dtype: str | np.dtype[Any] | None = None,
    ) -> NDArrayAny: ...

    @overload
    def build_numpy(
        self,
        *,
        target: str,
        rows: int | None = None,
        dtype: str | np.dtype[Any] | None = None,
    ) -> tuple[NDArrayAny, NDArrayAny]: ...

    def build_numpy(
        self,
        *,
        target: str | None = None,
        rows: int | None = None,
        dtype: str | np.dtype[Any] | None = None,
    ) -> NDArrayAny | tuple[NDArrayAny, NDArrayAny]:
        """Generate the dataset as a 2D NumPy array or ``(X, y)`` tuple (FR-2)."""
        df = self.build(rows=rows)
        if target is None:
            arr = df.to_numpy(dtype=dtype) if dtype is not None else df.to_numpy()
            return arr

        if target not in df.columns:
            raise SchemaError(f"Target column {target!r} not found in generated columns.")

        y = df[target].to_numpy()
        feature_df: pd.DataFrame = df.drop(columns=[target])
        x = feature_df.to_numpy(dtype=dtype) if dtype is not None else feature_df.to_numpy()
        return x, y

    def _register_branch(self, col: str, branch: _ColumnBranch) -> None:
        branches = self._columns.setdefault(col, [])
        if branches and branches[-1].when is None:
            raise SchemaError(
                f"Column {col!r} already has a fallback branch (without `when`); "
                "cannot add another branch after a fallback."
            )
        branches.append(branch)

    def to_dict(self) -> dict[str, Any]:
        """Serialize this builder definition to a JSON-compatible dictionary (FR-11)."""
        from vecgen.serialization import builder_to_dict

        return builder_to_dict(self)

    def to_json(self, path: str | os.PathLike[str] | None = None, *, indent: int = 2) -> str:
        """Serialize this builder definition to JSON and optionally write to ``path`` (FR-11)."""
        from vecgen.serialization import builder_to_json

        return builder_to_json(self, path=path, indent=indent)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> DatasetBuilder:
        """Reconstruct a ``DatasetBuilder`` from a serialized dictionary (FR-11)."""
        from vecgen.serialization import builder_from_dict

        return builder_from_dict(data)

    @classmethod
    def from_json(cls, source: str | os.PathLike[str]) -> DatasetBuilder:
        """Load a ``DatasetBuilder`` from a JSON string or ``.json`` file path (FR-11)."""
        from vecgen.serialization import builder_from_json

        return builder_from_json(source)

    @staticmethod
    def _collect_branch_deps(
        *,
        when: RuleType | None,
        depends_on: Sequence[str] | None,
        expressions: Sequence[str],
    ) -> set[str]:
        deps: set[str] = set(depends_on) if depends_on is not None else set()
        if isinstance(when, str):
            deps |= extract_dependencies(when)
        for expr in expressions:
            deps |= extract_dependencies(expr)
        return deps

    def _evaluate_column(
        self,
        col: str,
        *,
        frame: pd.DataFrame,
        n_rows: int,
        rng: np.random.Generator,
    ) -> NDArrayAny:
        branches = self._columns[col]
        norm = NormalizedData(kind="dataframe", frame=frame, original=frame)

        assigned: BoolArray = np.zeros(n_rows, dtype=np.bool_)
        branch_outputs: list[tuple[BoolArray, NDArrayAny]] = []

        for branch in branches:
            if branch.when is None:
                active_mask = ~assigned
            else:
                raw_mask = evaluate_rule(branch.when, norm, raw_input=frame)
                active_mask = raw_mask & (~assigned)

            matched_count = int(active_mask.sum())
            if matched_count > 0 or n_rows == 0:
                sub_frame = frame.iloc[active_mask].reset_index(drop=True)
                sub_values = self._sample_branch(
                    branch, sub_frame=sub_frame, count=matched_count, rng=rng
                )
                branch_outputs.append((active_mask, sub_values))
                assigned |= active_mask

        if not np.all(assigned):
            unmatched = int((~assigned).sum())
            raise SchemaError(
                f"Column {col!r} has {unmatched} row(s) not matched by any `when` branch "
                "and no fallback branch was defined."
            )

        if len(branch_outputs) == 1:
            return branch_outputs[0][1]

        out_dtype = np.result_type(*(vals.dtype for _, vals in branch_outputs))
        if out_dtype.kind in ("U", "S", "O"):
            result: NDArrayAny = np.empty(n_rows, dtype=object)
        else:
            result = np.empty(n_rows, dtype=out_dtype)

        for mask, vals in branch_outputs:
            result[mask] = vals

        return result

    @staticmethod
    def _sample_branch(
        branch: _ColumnBranch,
        *,
        sub_frame: pd.DataFrame,
        count: int,
        rng: np.random.Generator,
    ) -> NDArrayAny:
        if branch.kind == "distribution":
            assert branch.dist is not None
            return sample_distribution(
                dist=branch.dist,
                size=count,
                params=branch.params,
                context=sub_frame,
                clip=branch.clip,
                dtype=branch.dtype,
                seed=rng,
            )

        if branch.kind == "choice":
            return sample_choice(
                choices=branch.choices,
                size=count,
                weights=branch.weights,
                dtype=branch.dtype,
                seed=rng,
            )

        # branch.kind == "rule"
        assert branch.rule is not None
        sub_norm = NormalizedData(kind="dataframe", frame=sub_frame, original=sub_frame)
        rule_mask = evaluate_rule(branch.rule, sub_norm, raw_input=sub_frame)
        true_vals = _resolve_value_array(
            branch.value, sub_norm, raw_input=sub_frame, n_rows=count
        )
        false_vals = _resolve_value_array(
            branch.default, sub_norm, raw_input=sub_frame, n_rows=count
        )
        common_dtype = np.result_type(true_vals.dtype, false_vals.dtype)
        if common_dtype.kind in ("U", "S", "O"):
            return np.where(rule_mask, true_vals.astype(object), false_vals.astype(object))
        return np.where(rule_mask, true_vals, false_vals)