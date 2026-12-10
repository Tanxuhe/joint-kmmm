from __future__ import annotations

from fractions import Fraction
from itertools import combinations
from typing import Iterable

from .model import Instance, PolicyPair


def _q(value: int | float | Fraction) -> Fraction:
    return value if isinstance(value, Fraction) else Fraction(str(value))


def top_budget(values: Iterable[Fraction], gamma: Fraction) -> Fraction:
    remaining = max(Fraction(0), gamma)
    total = Fraction(0)
    for value in sorted(values, reverse=True):
        if remaining <= 0:
            break
        weight = min(Fraction(1), remaining)
        total += weight * value
        remaining -= weight
    return total


def robust_value(instance: Instance, pair: PolicyPair) -> Fraction:
    """Exact finite-breakpoint evaluation of one policy pair."""
    x, y = pair
    n = instance.n
    if not x.issubset(range(n)) or not y.issubset(range(n)):
        raise ValueError("policy index outside instance")
    c = [_q(v) for v in instance.c]
    d = [Fraction(v) for v in instance.d]
    intercept = [d[i] * (1 if i in y else 0) for i in range(n)]
    slope = [d[i] * ((1 if i in x else 0) - (1 if i in y else 0)) for i in range(n)]
    breaks = {Fraction(0), Fraction(1)}
    for i, j in combinations(range(n), 2):
        if slope[i] != slope[j]:
            alpha = (intercept[j] - intercept[i]) / (slope[i] - slope[j])
            if Fraction(0) <= alpha <= Fraction(1):
                breaks.add(alpha)
    best: Fraction | None = None
    gamma = _q(instance.gamma)
    for alpha in breaks:
        exposure = [intercept[i] + alpha * slope[i] for i in range(n)]
        nominal = sum(
            c[i] * (alpha * (i in x) + (1 - alpha) * (i in y)) for i in range(n)
        )
        value = nominal + top_budget(exposure, gamma)
        if best is None or value < best:
            best = value
    assert best is not None
    return best


def _min_knapsack_nominal(instance: Instance) -> frozenset[int]:
    import math

    from .cplex_adapter import solve_sparse_milp

    assert instance.weights is not None
    n = instance.n
    rows = [
        (
            {i: float(instance.weights[i]) for i in range(n)},
            float(instance.capacity),
            math.inf,
        )
    ]
    res = solve_sparse_milp(
        list(instance.c), [1] * n, [0.0] * n, [1.0] * n, rows, threads=1
    )
    if not res.optimal or res.x is None:
        raise RuntimeError("min_knapsack nominal MIP failed to solve")
    return frozenset(i for i in range(n) if res.x[i] >= 0.5)


def nominal_policy(instance: Instance) -> frozenset[int]:
    if instance.problem_type == "selection":
        return frozenset(
            sorted(range(instance.n), key=lambda i: (instance.c[i], i))[: instance.p]
        )
    if instance.problem_type == "unconstrained_binary":
        return frozenset(i for i, c in enumerate(instance.c) if c < 0)
    if instance.problem_type == "min_knapsack":
        return _min_knapsack_nominal(instance)
    raise ValueError("path nominal policy is supplied by the path solver")


def _path_nominal(
    instance: Instance, node: dict, costs: tuple[float, ...]
) -> frozenset[int]:
    if node["type"] == "edge":
        return frozenset({int(node["edge"])})
    children = [_path_nominal(instance, child, costs) for child in node["children"]]
    values = []
    for child in children:
        values.append(sum(costs[i] for i in child))
    if node["type"] == "series":
        out: set[int] = set()
        for child in children:
            out.update(child)
        return frozenset(out)
    return children[min(range(len(children)), key=lambda j: values[j])]


def nominal_pair(instance: Instance) -> PolicyPair:
    if instance.problem_type == "series_parallel_path":
        if instance.sp_tree is None:
            raise ValueError("missing path decomposition")
        path = _path_nominal(instance, instance.sp_tree, instance.c)
    else:
        path = nominal_policy(instance)
    return path, path
