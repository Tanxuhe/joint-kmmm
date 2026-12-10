from __future__ import annotations

from fractions import Fraction
from typing import Iterable

from .model import Instance


def coordination_costs(instance: Instance, alpha: Fraction, theta: Fraction):
    """Return the PCoord vectors ``a,b,pi`` exactly in the parameters."""
    af = float(alpha)
    tf = float(theta)
    beta = 1.0 - af
    a: list[float] = []
    b: list[float] = []
    pi: list[float] = []
    for c, d in zip(instance.c, instance.d):
        ad = af * d
        bd = beta * d
        ai = af * c + max(0.0, ad - tf)
        bi = beta * c + max(0.0, bd - tf)
        pen = max(0.0, d - tf) - max(0.0, ad - tf) - max(0.0, bd - tf)
        # The model guarantees pi >= 0.  Do not hide a real violation, but
        # remove a few ulps of negative noise at an exact breakpoint.
        if pen < 0.0 and pen > -1e-10 * max(1.0, abs(d)):
            pen = 0.0
        if pen < -1e-8:
            raise ArithmeticError(f"negative interaction penalty {pen}")
        a.append(ai)
        b.append(bi)
        pi.append(max(0.0, pen))
    return a, b, pi


def knapsack_lp_lower_bound(
    costs: Iterable[float], weights: Iterable[int], capacity: int
) -> float:
    """Exact O(n log n) Dantzig fractional LP relaxation for Min-Knapsack (w^T x >= W)."""
    c_list = list(costs)
    w_list = list(weights)
    rem = float(capacity)
    total = 0.0
    pos: list[int] = []
    for i, (ci, wi) in enumerate(zip(c_list, w_list)):
        if ci <= 0.0:
            total += ci
            rem -= wi
        elif wi > 0:
            pos.append(i)
    if rem <= 0.0:
        return total
    pos.sort(key=lambda i: (c_list[i] / w_list[i], i))
    for i in pos:
        wi = float(w_list[i])
        if wi <= rem:
            total += c_list[i]
            rem -= wi
        else:
            total += c_list[i] * (rem / wi)
            rem = 0.0
            break
    return total


def cheap_lower_bound(instance: Instance, alpha: Fraction, theta: Fraction) -> float:
    a, b, pi = coordination_costs(instance, alpha, theta)
    if instance.problem_type == "selection":
        p = instance.p
        return sum(sorted(a)[:p]) + sum(sorted(b)[:p])
    if instance.problem_type == "unconstrained_binary":
        return sum(min(0.0, ai, bi, ai + bi + pp) for ai, bi, pp in zip(a, b, pi))
    if instance.problem_type == "min_knapsack":
        assert instance.weights is not None
        return knapsack_lp_lower_bound(
            a, instance.weights, instance.capacity
        ) + knapsack_lp_lower_bound(b, instance.weights, instance.capacity)
    raise NotImplementedError("path lower bound is supplied by the path oracle")
