"""Builder <-> dict/JSON conversion using stdlib json only (FR-11, NFR-3)."""

from __future__ import annotations

import json
import os
from collections.abc import Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

from vecgen.exceptions import SchemaError
from vecgen.types import DistName

if TYPE_CHECKING:
    from vecgen.builder import DatasetBuilder, _ColumnBranch

_SCHEMA_VERSION = 1
_VALID_DISTS = frozenset({"uniform", "normal", "lognormal", "exponential", "randint"})


def builder_to_dict(builder: DatasetBuilder) -> dict[str, Any]:
    """Serialize a ``DatasetBuilder`` definition into a JSON-compatible dictionary."""
    columns_payload: dict[str, list[dict[str, Any]]] = {}
    for col, branches in builder._columns.items():
        columns_payload[col] = [_serialize_branch(col, branch) for branch in branches]

    return {
        "vecgen_schema_version": _SCHEMA_VERSION,
        "rows": builder.rows,
        "seed": builder.seed,
        "columns": columns_payload,
    }


def builder_to_json(
    builder: DatasetBuilder,
    path: str | os.PathLike[str] | None = None,
    *,
    indent: int = 2,
) -> str:
    """Serialize a ``DatasetBuilder`` to a JSON string and optionally write to ``path``."""
    payload = builder_to_dict(builder)
    serialized = json.dumps(payload, indent=indent)
    if path is not None:
        Path(path).write_text(serialized, encoding="utf-8")
    return serialized


def builder_from_dict(data: Mapping[str, Any]) -> DatasetBuilder:
    """Reconstruct a ``DatasetBuilder`` from a serialized dictionary."""
    from vecgen.builder import DatasetBuilder

    if not isinstance(data, Mapping):
        raise SchemaError(f"Expected a mapping for builder schema, got {type(data).__name__!r}.")

    if "rows" not in data or not isinstance(data["rows"], int) or isinstance(data["rows"], bool):
        raise SchemaError("Serialized builder schema must include an integer `rows` field.")

    seed = data.get("seed")
    if seed is not None and (not isinstance(seed, int) or isinstance(seed, bool)):
        raise SchemaError("Serialized builder `seed` must be an integer or null.")

    raw_columns = data.get("columns")
    if not isinstance(raw_columns, Mapping):
        raise SchemaError("Serialized builder schema must include a `columns` mapping.")

    builder = DatasetBuilder(rows=data["rows"], seed=seed)
    for col, raw_branches in raw_columns.items():
        if not isinstance(col, str) or not col:
            raise SchemaError(f"Invalid column name {col!r} in serialized schema.")
        if not isinstance(raw_branches, list) or not raw_branches:
            raise SchemaError(f"Column {col!r} must have a non-empty list of branches.")

        for raw_branch in raw_branches:
            branch: _ColumnBranch = _deserialize_branch(col, raw_branch)
            builder._register_branch(col, branch)

    return builder


def builder_from_json(source: str | os.PathLike[str]) -> DatasetBuilder:
    """Load a ``DatasetBuilder`` from a JSON string or a path to a ``.json`` file."""
    raw_text: str
    
    if isinstance(source, os.PathLike):
        raw_text = Path(source).read_text(encoding="utf-8")
    elif isinstance(source, str):
        stripped = source.lstrip()
        if stripped.startswith(("{", "[")):
            raw_text = source
        else:
            raw_text = Path(source).read_text(encoding="utf-8")
    else:
        raise SchemaError(f"Expected JSON string or path, got {type(source).__name__!r}.")

    try:
        parsed = json.loads(raw_text)
    except json.JSONDecodeError as exc:
        raise SchemaError(f"Invalid builder JSON: {exc.msg}") from exc

    if not isinstance(parsed, Mapping):
        raise SchemaError("Top-level builder JSON must be a JSON object.")

    return builder_from_dict(parsed)


def _serialize_branch(col: str, branch: _ColumnBranch) -> dict[str, Any]:
    when_val = _validate_rule_serializable(col, branch.when, field_name="when")
    base: dict[str, Any] = {
        "kind": branch.kind,
        "when": when_val,
        "depends_on": sorted(branch.depends_on),
    }

    if branch.kind == "distribution":
        if branch.dist is None:
            raise SchemaError(f"Column {col!r} distribution branch is missing `dist`.")
        params_out: dict[str, int | float | str] = {}
        for k, v in branch.params.items():
            if not isinstance(v, (int, float, str)) or isinstance(v, bool):
                raise SchemaError(
                    f"Column {col!r} parameter {k!r} has non-JSON-serializable type "
                    f"{type(v).__name__!r}."
                )
            params_out[k] = v
        base["dist"] = branch.dist
        base["params"] = params_out
        base["clip"] = list(branch.clip) if branch.clip is not None else None
        base["dtype"] = branch.dtype
        return base

    if branch.kind == "choice":
        _ensure_json_primitive_list(col, branch.choices, field_name="choices")
        base["choices"] = list(branch.choices)
        base["weights"] = list(branch.weights) if branch.weights is not None else None
        base["dtype"] = branch.dtype
        return base

    # branch.kind == "rule"
    rule_val = _validate_rule_serializable(col, branch.rule, field_name="rule")
    if rule_val is None:
        raise SchemaError(f"Column {col!r} rule branch cannot have `rule=None`.")
    val_out = _validate_scalar_serializable(col, branch.value, field_name="value")
    def_out = _validate_scalar_serializable(col, branch.default, field_name="default")
    base["rule"] = rule_val
    base["value"] = val_out
    base["default"] = def_out
    return base


def _deserialize_branch(col: str, raw: Any) -> _ColumnBranch:
    from vecgen.builder import DatasetBuilder, _ColumnBranch

    if not isinstance(raw, Mapping):
        raise SchemaError(f"Column {col!r} branch must be a JSON object.")

    kind = raw.get("kind")
    when = raw.get("when")
    if when is not None and not isinstance(when, str):
        raise SchemaError(f"Column {col!r} `when` condition must be a query string or null.")

    raw_deps = raw.get("depends_on", [])
    if not isinstance(raw_deps, list) or not all(isinstance(d, str) for d in raw_deps):
        raise SchemaError(f"Column {col!r} `depends_on` must be a list of strings.")

    if kind == "distribution":
        dist = raw.get("dist")
        if dist not in _VALID_DISTS:
            raise SchemaError(f"Column {col!r} has unsupported distribution {dist!r}.")
        params = raw.get("params", {})
        if not isinstance(params, Mapping) or not all(
            isinstance(k, str) and isinstance(v, (int, float, str)) and not isinstance(v, bool)
            for k, v in params.items()
        ):
            raise SchemaError(f"Column {col!r} `params` must map names to scalars or expressions.")

        raw_clip = raw.get("clip")
        clip: tuple[float | None, float | None] | None = None
        if raw_clip is not None:
            if not isinstance(raw_clip, list) or len(raw_clip) != 2:
                raise SchemaError(f"Column {col!r} `clip` must be a 2-element list or null.")
            clip = (raw_clip[0], raw_clip[1])

        dtype = raw.get("dtype")
        if dtype is not None and not isinstance(dtype, str):
            raise SchemaError(f"Column {col!r} `dtype` must be a string or null.")

        deps = DatasetBuilder._collect_branch_deps(
            when=when,
            depends_on=raw_deps,
            expressions=[v for v in params.values() if isinstance(v, str)],
        )
        return _ColumnBranch(
            kind="distribution",
            when=when,
            depends_on=deps,
            dist=cast(DistName, dist),
            params=dict(params),
            clip=clip,
            dtype=dtype,
        )

    if kind == "choice":
        choices = raw.get("choices")
        if not isinstance(choices, list) or not choices:
            raise SchemaError(f"Column {col!r} `choices` must be a non-empty list.")
        weights = raw.get("weights")
        if weights is not None and (
            not isinstance(weights, list)
            or not all(isinstance(w, (int, float)) and not isinstance(w, bool) for w in weights)
        ):
            raise SchemaError(f"Column {col!r} `weights` must be a list of numbers or null.")
        dtype = raw.get("dtype")
        if dtype is not None and not isinstance(dtype, str):
            raise SchemaError(f"Column {col!r} `dtype` must be a string or null.")

        deps = DatasetBuilder._collect_branch_deps(
            when=when, depends_on=raw_deps, expressions=[]
        )
        return _ColumnBranch(
            kind="choice",
            when=when,
            depends_on=deps,
            choices=list(choices),
            weights=[float(w) for w in weights] if weights is not None else None,
            dtype=dtype,
        )

    if kind == "rule":
        rule = raw.get("rule")
        if not isinstance(rule, str) or not rule.strip():
            raise SchemaError(f"Column {col!r} rule branch requires a non-empty string `rule`.")
        value = raw.get("value")
        default = raw.get("default")
        _validate_scalar_serializable(col, value, field_name="value")
        _validate_scalar_serializable(col, default, field_name="default")

        deps = DatasetBuilder._collect_branch_deps(
            when=when, depends_on=raw_deps, expressions=[rule]
        )
        return _ColumnBranch(
            kind="rule",
            when=when,
            depends_on=deps,
            rule=rule,
            value=value,
            default=default,
        )

    raise SchemaError(f"Column {col!r} has unsupported branch kind {kind!r}.")


def _validate_rule_serializable(col: str, rule: Any, *, field_name: str) -> str | None:
    if rule is None:
        return None
    if isinstance(rule, str):
        return rule
    raise SchemaError(
        f"Cannot serialize column {col!r}: `{field_name}` must be a query string, "
        f"got {type(rule).__name__!r} (callables and boolean masks are not JSON-serializable)."
    )


def _validate_scalar_serializable(col: str, val: Any, *, field_name: str) -> Any:
    if val is None or isinstance(val, (bool, int, float, str)):
        return val
    raise SchemaError(
        f"Cannot serialize column {col!r}: `{field_name}` must be a JSON scalar "
        f"(int, float, str, bool, or None), got {type(val).__name__!r}."
    )


def _ensure_json_primitive_list(col: str, items: list[Any], *, field_name: str) -> None:
    for item in items:
        if item is not None and not isinstance(item, (bool, int, float, str)):
            raise SchemaError(
                f"Cannot serialize column {col!r}: `{field_name}` contains non-JSON-serializable "
                f"value of type {type(item).__name__!r}."
            )