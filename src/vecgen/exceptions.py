"""Custom exceptions for vecgen."""

from __future__ import annotations


class VecgenError(Exception):
    """Base exception for all vecgen errors."""


class RuleEvaluationError(VecgenError):
    """Raised when a rule mask, callable, or query string cannot be evaluated."""


class SchemaError(VecgenError):
    """Raised when a DatasetBuilder definition, branch, or serialization config is invalid."""


class CircularDependencyError(SchemaError):
    """Raised when column definitions contain a dependency cycle."""