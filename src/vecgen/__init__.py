"""vecgen: Declarative, reproducible synthetic datasets with dependent columns."""

from __future__ import annotations

from vecgen.builder import DatasetBuilder
from vecgen.distributions import sample_choice, sample_distribution
from vecgen.engine import case_when, set_values
from vecgen.exceptions import (
    CircularDependencyError,
    RuleEvaluationError,
    SchemaError,
    VecgenError,
)

__version__ = "0.1.0"

__all__ = [
    "CircularDependencyError",
    "DatasetBuilder",
    "RuleEvaluationError",
    "SchemaError",
    "VecgenError",
    "__version__",
    "case_when",
    "sample_choice",
    "sample_distribution",
    "set_values",
]