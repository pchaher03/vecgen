"""Column dependency graph: topological sorting and cycle detection (FR-9)."""

from __future__ import annotations

from collections import deque
from collections.abc import Mapping, Sequence

from vecgen.exceptions import CircularDependencyError, SchemaError


def resolve_execution_order(
    columns: Sequence[str],
    dependencies: Mapping[str, set[str]],
) -> list[str]:
    """Compute a deterministic topological execution order for dataset columns.

    Preserves declaration order as a tie-breaker whenever multiple columns have
    all dependencies satisfied.

    Args:
        columns: Ordered sequence of column names in declaration order.
        dependencies: Mapping from ``col_name`` -> set of upstream column names it depends on.

    Returns:
        List of column names ordered so every dependency appears before its dependents.

    Raises:
        SchemaError: If a column references an unknown dependency not in ``columns``.
        CircularDependencyError: If a dependency cycle (including self-dependency) exists.
    """
    col_set = set(columns)
    declaration_rank = {col: idx for idx, col in enumerate(columns)}

    in_degree: dict[str, int] = {col: 0 for col in columns}
    dependents: dict[str, list[str]] = {col: [] for col in columns}

    for col in columns:
        deps = dependencies.get(col, set())
        if col in deps:
            raise CircularDependencyError(
                f"Circular dependency detected: column {col!r} depends on itself."
            )
        unknown = deps - col_set
        if unknown:
            unknown_str = ", ".join(repr(u) for u in sorted(unknown))
            raise SchemaError(
                f"Column {col!r} depends on undefined column(s): {unknown_str}."
            )
        in_degree[col] = len(deps)
        for upstream in deps:
            dependents[upstream].append(col)

    # Ready queue ordered by original declaration position for deterministic tie-breaking
    initial = [col for col, deg in in_degree.items() if deg == 0]
    ready = deque(sorted(initial, key=declaration_rank.__getitem__))
    order: list[str] = []

    while ready:
        current = ready.popleft()
        order.append(current)
        newly_ready: list[str] = []
        for downstream in dependents[current]:
            in_degree[downstream] -= 1
            if in_degree[downstream] == 0:
                newly_ready.append(downstream)
        if newly_ready:
            # Merge newly unlocked nodes while maintaining declaration-order stability
            merged = sorted([*ready, *newly_ready], key=declaration_rank.__getitem__)
            ready = deque(merged)

    if len(order) != len(columns):
        cycle_nodes = [col for col in columns if col not in set(order)]
        cycle_path = _find_cycle_path(cycle_nodes, dependencies)
        raise CircularDependencyError(
            f"Circular dependency detected among columns: {' -> '.join(cycle_path)}."
        )

    return order


def _find_cycle_path(
    candidates: Sequence[str],
    dependencies: Mapping[str, set[str]],
) -> list[str]:
    """Trace an explicit cycle path for clear error reporting."""
    candidate_set = set(candidates)
    visited: set[str] = set()
    stack: list[str] = []
    on_stack: set[str] = set()

    def dfs(node: str) -> list[str] | None:
        visited.add(node)
        stack.append(node)
        on_stack.add(node)
        for dep in sorted(dependencies.get(node, set())):
            if dep not in candidate_set:
                continue
            if dep in on_stack:
                start_idx = stack.index(dep)
                return [*stack[start_idx:], dep]
            if dep not in visited:
                found = dfs(dep)
                if found is not None:
                    return found
        stack.pop()
        on_stack.remove(node)
        return None

    for start in candidates:
        if start not in visited:
            cycle = dfs(start)
            if cycle is not None:
                return cycle
    return list(candidates)