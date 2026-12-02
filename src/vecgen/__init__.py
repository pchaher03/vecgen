"""vecgen: Declarative, reproducible synthetic datasets with dependent columns."""

from __future__ import annotations

import vecgen.accessor as _accessor  # noqa: F401
from vecgen.builder import DatasetBuilder
from vecgen.distributions import sample_choice, sample_distribution
from vecgen.engine import case_when, set_values
from vecgen.exceptions import (
    CircularDependencyError,
    RuleEvaluationError,
    SchemaError,
    VecgenError,
)
from vecgen.noise import inject_duplicates, inject_nulls, inject_outliers
from vecgen.report import CorruptionRecord, CorruptionReport, EvaluationResult

__version__ = "0.2.0"

__all__ = [
    "CircularDependencyError",
    "CorruptionRecord",
    "CorruptionReport",
    "DatasetBuilder",
    "EvaluationResult",
    "RuleEvaluationError",
    "SchemaError",
    "VecgenError",
    "__version__",
    "case_when",
    "inject_duplicates",
    "inject_nulls",
    "inject_outliers",
    "sample_choice",
    "sample_distribution",
    "set_values",
]