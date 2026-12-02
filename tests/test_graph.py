"""Tests for column dependency topological sorting and cycle detection (FR-9)."""

from __future__ import annotations

import pytest

from vecgen._graph import resolve_execution_order
from vecgen.exceptions import CircularDependencyError, SchemaError


def test_topological_order_independent_of_declaration() -> None:
    cols = ["eligible", "income", "age", "country"]
    deps = {
        "eligible": {"age", "country"},
        "income": {"age"},
        "age": set(),
        "country": set(),
    }
    order = resolve_execution_order(cols, deps)
    assert order.index("age") < order.index("income")
    assert order.index("age") < order.index("eligible")
    assert order.index("country") < order.index("eligible")


def test_self_dependency_and_cycle_detection() -> None:
    with pytest.raises(CircularDependencyError, match="depends on itself"):
        resolve_execution_order(["a"], {"a": {"a"}})

    with pytest.raises(CircularDependencyError, match="a -> c -> b -> a"):
        resolve_execution_order(
            ["a", "b", "c"],
            {"a": {"c"}, "b": {"a"}, "c": {"b"}},
        )


def test_undefined_dependency_error() -> None:
    with pytest.raises(SchemaError, match="undefined column"):
        resolve_execution_order(["income"], {"income": {"age"}})


def test_cycle_with_upstream_root_and_forward_path() -> None:
    with pytest.raises(CircularDependencyError, match="a -> b -> a"):
        resolve_execution_order(
            ["root", "dead_end", "a", "b"],
            {
                "root": set(),
                "dead_end": {"root", "a"},
                "a": {"b"},
                "b": {"a"},
            },
        )