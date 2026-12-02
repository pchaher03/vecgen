"""Seeded NumPy statistical & categorical sampling with scalar or expression parameters."""

from __future__ import annotations

import hashlib
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import pandas as pd

from vecgen.exceptions import RuleEvaluationError, SchemaError
from vecgen.types import DistName, NDArrayAny, SeedType


def resolve_rng(seed: SeedType = None) -> np.random.Generator:
    """Normalize an int, SeedSequence, Generator, or None into a np.random.Generator."""
    if isinstance(seed, np.random.Generator):
        return seed
    return np.random.default_rng(seed)


def derive_column_rng(master_seed: int | None, column_name: str) -> np.random.Generator:
    """Derive a deterministic per-column RNG stream from master_seed and column_name (NFR-2)."""
    if master_seed is None:
        return np.random.default_rng()
    digest = hashlib.sha256(f"{master_seed}:{column_name}".encode()).digest()
    col_entropy = int.from_bytes(digest[:16], "little")
    seq = np.random.SeedSequence([master_seed, col_entropy])
    return np.random.default_rng(seq)


def resolve_param(
    param: int | float | str,
    context: pd.DataFrame | None,
    *,
    n_rows: int,
    param_name: str,
) -> float | int | NDArrayAny:
    """Evaluate a distribution parameter that may be a scalar or a column expression."""
    if isinstance(param, (int, float, np.number)):
        return float(param) if isinstance(param, (float, np.floating)) else int(param)

    if isinstance(param, str):
        if context is None:
            raise SchemaError(
                f"Expression parameter {param_name}={param!r} requires a DataFrame context."
            )
        try:
            evaluated: Any = context.eval(param)
        except Exception as exc:
            raise RuleEvaluationError(
                f"Failed to evaluate parameter expression {param_name}={param!r}: {exc}"
            ) from exc

        if isinstance(evaluated, pd.Series):
            arr = evaluated.to_numpy()
        elif isinstance(evaluated, np.ndarray):
            arr = evaluated
        elif isinstance(evaluated, (int, float, np.number)):
            return (
                float(evaluated) 
                if isinstance(evaluated, (float, np.floating)) 
                else int(evaluated)
            )
        elif isinstance(evaluated, Sequence) and not isinstance(evaluated, (str, bytes)):
            arr = np.asarray(evaluated)
        else:
            raise RuleEvaluationError(
                f"Parameter {param_name}={param!r} evaluated to unsupported type "
                f"{type(evaluated).__name__!r}."
            )

        if arr.shape != (n_rows,):
            raise RuleEvaluationError(
                f"Parameter {param_name}={param!r} evaluated to shape {arr.shape}, "
                f"expected ({n_rows},)."
            )
        return arr

    raise SchemaError(
        f"Unsupported parameter type {type(param).__name__!r} for {param_name!r}."
    )


def sample_distribution(
    *,
    dist: DistName,
    size: int,
    params: Mapping[str, int | float | str],
    context: pd.DataFrame | None = None,
    clip: tuple[float | None, float | None] | None = None,
    dtype: str | np.dtype[Any] | None = None,
    seed: SeedType = None,
) -> NDArrayAny:
    """Sample ``size`` values from a statistical distribution (FR-5, FR-9)."""
    if size == 0:
        out_dtype = np.dtype(dtype) if dtype is not None else np.dtype(np.float64)
        return np.empty(0, dtype=out_dtype)

    rng = resolve_rng(seed)
    samples: NDArrayAny

    if dist == "uniform":
        low = resolve_param(params.get("low", 0.0), context, n_rows=size, param_name="low")
        high = resolve_param(params.get("high", 1.0), context, n_rows=size, param_name="high")
        samples = rng.uniform(low=low, high=high, size=size)
    elif dist == "normal":
        mean = resolve_param(params.get("mean", 0.0), context, n_rows=size, param_name="mean")
        std = resolve_param(params.get("std", 1.0), context, n_rows=size, param_name="std")
        samples = rng.normal(loc=mean, scale=std, size=size)
    elif dist == "lognormal":
        mean = resolve_param(params.get("mean", 0.0), context, n_rows=size, param_name="mean")
        sigma = resolve_param(params.get("sigma", 1.0), context, n_rows=size, param_name="sigma")
        samples = rng.lognormal(mean=mean, sigma=sigma, size=size)
    elif dist == "exponential":
        scale = resolve_param(params.get("scale", 1.0), context, n_rows=size, param_name="scale")
        samples = rng.exponential(scale=scale, size=size)
    elif dist == "randint":
        if "low" not in params or "high" not in params:
            raise SchemaError("`randint` distribution requires `low` and `high` parameters.")
        low_i = resolve_param(params["low"], context, n_rows=size, param_name="low")
        high_i = resolve_param(params["high"], context, n_rows=size, param_name="high")
        samples = rng.integers(low=low_i, high=high_i, size=size)  # type: ignore[arg-type]
    else:
        raise SchemaError(f"Unsupported distribution {dist!r}.")

    arr: NDArrayAny = np.asarray(samples)
    if clip is not None:
        lo, hi = clip
        if lo is not None or hi is not None:
            arr = np.clip(arr, a_min=lo, a_max=hi)

    if dtype is not None:
        arr = arr.astype(dtype)

    return arr


def sample_choice(
    *,
    choices: Sequence[Any],
    size: int,
    weights: Sequence[float] | None = None,
    dtype: str | np.dtype[Any] | None = None,
    seed: SeedType = None,
) -> NDArrayAny:
    """Sample ``size`` values from discrete choices with optional probability weights (FR-5)."""
    if not choices:
        raise SchemaError("`choices` must be a non-empty sequence.")

    choices_arr = np.asarray(choices)
    if size == 0:
        out_dtype = np.dtype(dtype) if dtype is not None else choices_arr.dtype
        return np.empty(0, dtype=out_dtype)

    probs: NDArrayAny | None = None
    if weights is not None:
        if len(weights) != len(choices):
            raise SchemaError(
                f"`weights` length ({len(weights)}) must match `choices` length ({len(choices)})."
            )
        probs = np.asarray(weights, dtype=np.float64)
        total = float(probs.sum())
        if total <= 0:
            raise SchemaError("`weights` must sum to a positive number.")
        probs = probs / total

    rng = resolve_rng(seed)
    idx = rng.choice(len(choices_arr), size=size, replace=True, p=probs)
    arr: NDArrayAny = choices_arr[idx]

    if dtype is not None:
        arr = arr.astype(dtype)

    return arr