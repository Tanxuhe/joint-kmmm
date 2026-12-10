"""Implement GSGD23 Algorithm 2 for the two-solution min-max-min subproblem."""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from fractions import Fraction
from typing import Any

from .cplex_adapter import CplexResult, solve_sparse_milp
from .exact_costs import lower_float, rational, upper_float
from .model import Instance, PolicyPair, pair_to_dict
from .robust import nominal_pair, top_budget

SOURCE_DOI = "10.1016/j.cor.2023.106243"


@dataclass
class _Budget:
    limit: float
    threads: int
    started: float
    calls: int = 0
    last: CplexResult | None = None
    pool_calls: int = 0
    separation_calls: int = 0
    generation_calls: int = 0

    def remaining(self) -> float:
        remaining = self.limit - (time.perf_counter() - self.started)
        if remaining <= 0.001:
            raise TimeoutError("double-oracle global time budget exhausted")
        return remaining

    def solve(self, kind, objective, integrality, lower, upper, rows):
        remaining = self.remaining()
        self.calls += 1
        if kind == "pool":
            self.pool_calls += 1
        elif kind == "separation":
            self.separation_calls += 1
        else:
            self.generation_calls += 1
        result = solve_sparse_milp(
            objective,
            integrality,
            lower,
            upper,
            rows,
            threads=self.threads,
            time_limit=remaining,
            deadline=self.started + self.limit,
            mip_rel_gap=0.0 if kind == "separation" else 1e-8,
            mip_abs_gap=0.0 if kind == "separation" else 1e-8,
        )
        self.last = result
        return result


def _cost(instance: Instance, policy: frozenset[int], scenario) -> float:
    return math.fsum(instance.c[i] + instance.d[i] * scenario[i] for i in policy)


def _sp_extreme_cost(
    tree: dict[str, Any], weights: list[float], *, maximize: bool
) -> float:
    """Iterative SP tree DP returning min or max s-t path weight."""
    order: list[tuple[dict[str, Any], list[int]]] = []
    indices: dict[int, int] = {}
    stack = [(tree, False)]
    while stack:
        node, visited = stack.pop()
        if not visited and node["type"] != "edge":
            stack.append((node, True))
            for child in reversed(node["children"]):
                stack.append((child, False))
        else:
            indices[id(node)] = len(order)
            child_ids = (
                []
                if node["type"] == "edge"
                else [indices[id(c)] for c in node["children"]]
            )
            order.append((node, child_ids))
    vals = [0.0] * len(order)
    for idx, (node, child_ids) in enumerate(order):
        kind = node["type"]
        if kind == "edge":
            vals[idx] = weights[int(node["edge"])]
        elif kind == "series":
            vals[idx] = math.fsum(vals[c] for c in child_ids)
        else:
            vals[idx] = (
                max(vals[c] for c in child_ids)
                if maximize
                else min(vals[c] for c in child_ids)
            )
    return vals[-1]


def _extreme_policy_cost(
    instance: Instance, weights: list[float], *, maximize: bool
) -> float:
    """Exact min_{y in X} w^T y or max_{y in X} w^T y over the actual feasible set X."""
    if instance.problem_type == "selection":
        ordered = sorted(weights, reverse=maximize)
        return math.fsum(ordered[: instance.p])
    if instance.problem_type == "unconstrained_binary":
        if maximize:
            return math.fsum(w for w in weights if w > 0.0)
        return math.fsum(w for w in weights if w < 0.0)
    if instance.problem_type == "series_parallel_path":
        assert instance.sp_tree is not None
        return _sp_extreme_cost(instance.sp_tree, weights, maximize=maximize)
    if instance.problem_type == "min_knapsack":
        from .costs import knapsack_lp_lower_bound

        assert instance.weights is not None
        if maximize:
            return -knapsack_lp_lower_bound(
                [-w for w in weights], instance.weights, instance.capacity
            )
        return knapsack_lp_lower_bound(weights, instance.weights, instance.capacity)
    raise NotImplementedError(instance.problem_type)


def _limits(instance: Instance) -> tuple[float, float]:
    """Feasible-set-aware bounds [min_{y in X} c^T y, max_{y in X} (c+d)^T y]."""
    lo = _extreme_policy_cost(instance, list(instance.c), maximize=False)
    hi = _extreme_policy_cost(
        instance,
        [float(ci) + float(di) for ci, di in zip(instance.c, instance.d)],
        maximize=True,
    )
    pad = max(1e-6, 1e-9 * max(abs(lo), abs(hi), 1.0))
    return lo - pad, hi + pad


def _pool_master(instance, policies, scenarios, budget, k=2):
    """Equation (7), binary opening and scenario-assignment variables."""
    count, scenario_count = len(policies), len(scenarios)
    radius = count + count * scenario_count
    size = radius + 1
    low, high = _limits(instance)
    objective = [0.0] * size
    objective[radius] = 1.0
    integrality = [1] * radius + [0]
    lower = [0.0] * radius + [low]
    upper = [1.0] * radius + [high]
    rows = [
        ({j: 1.0 for j in range(count)}, float(min(k, count)), float(min(k, count)))
    ]
    for h, scenario in enumerate(scenarios):
        assignment = {count + h * count + j: 1.0 for j in range(count)}
        rows.append((assignment, 1.0, 1.0))
        costs = {
            count + h * count + j: _cost(instance, policy, scenario)
            for j, policy in enumerate(policies)
        }
        costs[radius] = -1.0
        rows.append((costs, -math.inf, 0.0))
        for j in range(count):
            rows.append(({count + h * count + j: 1.0, j: -1.0}, -math.inf, 0.0))
    result = budget.solve("pool", objective, integrality, lower, upper, rows)
    pair = None
    if result.x is not None:
        chosen = [policies[j] for j in range(count) if result.x[j] > 0.5]
        if len(chosen) != min(k, count):
            raise ArithmeticError("DO opening decisions failed integrality check")
        pair = tuple((chosen + [chosen[-1]] * k)[:k])
    return result, pair


def _separation(instance: Instance, pair: PolicyPair, budget: _Budget):
    """Equation (8): minimize -eta, with continuous budget variables."""
    n = instance.n
    lo, hi = _limits(instance)
    objective = [0.0] * n + [-1.0]
    rows = [({i: 1.0 for i in range(n)}, -math.inf, instance.gamma)]
    for policy in pair:
        coefficients = {i: -float(instance.d[i]) for i in policy if instance.d[i]}
        coefficients[n] = 1.0
        rows.append((coefficients, -math.inf, math.fsum(instance.c[i] for i in policy)))
    result = budget.solve(
        "separation", objective, [0] * (n + 1), [0.0] * n + [lo], [1.0] * n + [hi], rows
    )
    scenario = None
    if result.x is not None:
        scenario = [min(1.0, max(0.0, float(value))) for value in result.x[:n]]
        total = math.fsum(scenario)
        if total > instance.gamma and total:
            scenario = [value * instance.gamma / total for value in scenario]
    return result, scenario


def _solution_generation(instance: Instance, scenarios, budget: _Budget, k=2):
    """Equation (9), full feasible-set variables, with DO23 p.4 tight per-scenario M_h."""
    from .baselines import _spec

    n, scenario_count = instance.n, len(scenarios)
    radius = k * n + k * scenario_count
    size = radius + 1
    low = _extreme_policy_cost(instance, list(instance.c), maximize=False)
    scenario_weights = [
        [
            float(ci) + float(di) * float(scenario[i])
            for i, (ci, di) in enumerate(zip(instance.c, instance.d))
        ]
        for scenario in scenarios
    ]
    scenario_max = [
        _extreme_policy_cost(instance, weights, maximize=True)
        for weights in scenario_weights
    ]
    high = max(scenario_max, default=low)
    pad = max(1e-6, 1e-9 * max(abs(low), abs(high), 1.0))
    objective = [0.0] * size
    objective[radius] = 1.0
    lower, upper = [0.0] * radius + [low - pad], [1.0] * radius + [max(high, low) + pad]
    rows = []
    for j in range(k):
        rows.extend(_spec(instance).policy_rows(instance, size, j * n))
    for h, (weights, u_h) in enumerate(zip(scenario_weights, scenario_max)):
        # DO23 p. 4: M_h > max_{y in X} (c + d o xi^h)^T y - gamma_lower.
        big_m_h = max(0.0, u_h - low) + 1.0
        assignment = {}
        for j in range(k):
            assign = k * n + h * k + j
            assignment[assign] = 1.0
            costs = {j * n + i: w for i, w in enumerate(weights)}
            costs[assign] = big_m_h
            costs[radius] = -1.0
            rows.append((costs, -math.inf, big_m_h))
        rows.append((assignment, 1.0, 1.0))
    result = budget.solve(
        "generation", objective, [1] * radius + [0], lower, upper, rows
    )
    pair = None
    if result.x is not None:
        pair = tuple(
            frozenset(i for i in range(n) if result.x[j * n + i] > 0.5)
            for j in range(k)
        )
    return result, pair


def solve_double_oracle(
    instance: Instance,
    limit_seconds: float = 30.0,
    *,
    solver_threads: int = 1,
    tolerance: float = 1e-7,
    max_iterations: int = 10000,
) -> dict[str, Any]:
    if limit_seconds < 0 or solver_threads < 1 or tolerance <= 0 or max_iterations < 1:
        raise ValueError("invalid double-oracle resource/tolerance settings")
    started = time.perf_counter()
    budget = _Budget(float(limit_seconds), int(solver_threads), started)
    initial = nominal_pair(instance)
    nominal = initial[0]
    upper = upper_float(
        sum(rational(instance.c[i]) for i in nominal)
        + top_budget(
            (Fraction(instance.d[i]) for i in nominal), rational(instance.gamma)
        )
    )
    lower = lower_float(sum(rational(instance.c[i]) for i in nominal))
    incumbent = initial
    policies = [nominal]
    seen_policies = {nominal}
    if limit_seconds > 0:
        from .baselines import _spec

        # Algorithm 2 permits an arbitrary initial feasible pool. Stream at
        # most two candidates to reach K distinct policies when they exist.
        for policy in _spec(instance).enumerate_policies(instance):
            if policy not in seen_policies:
                policies.append(policy)
                seen_policies.add(policy)
            if len(policies) >= 2:
                break
    scenarios = [tuple(0.0 for _ in range(instance.n))]
    seen_scenarios = {scenarios[0]}
    trace, warnings = [], []
    status = "ITERATION_LIMIT"
    iterations = 0

    def gap_tolerance():
        return tolerance * max(1.0, abs(upper), abs(lower))

    try:
        for iteration in range(max_iterations):
            iterations = iteration + 1
            budget.remaining()
            while True:
                pool, pair = _pool_master(instance, policies, scenarios, budget)
                if not pool.optimal or pair is None:
                    status = "TIME_LIMIT" if pool.budget_limited else "SOLVER_STOPPED"
                    break
                separated, scenario = _separation(instance, pair, budget)
                if not separated.optimal or separated.x is None or scenario is None:
                    status = (
                        "TIME_LIMIT" if separated.budget_limited else "SOLVER_STOPPED"
                    )
                    break
                robust_upper = float(separated.x[-1])
                if robust_upper < upper:
                    upper, incumbent = robust_upper, pair
                radius = float(pool.objective)
                if robust_upper <= radius + gap_tolerance():
                    break
                key = tuple(round(value, 12) for value in scenario)
                if key in seen_scenarios:
                    status = "NUMERICAL_STALL"
                    warnings.append(
                        "violating separation repeated an existing scenario"
                    )
                    break
                seen_scenarios.add(key)
                scenarios.append(tuple(scenario))
            if status in {"TIME_LIMIT", "SOLVER_STOPPED", "NUMERICAL_STALL"}:
                break
            if upper - lower <= gap_tolerance():
                status = "OPTIMAL_TOL"
                break
            generated, pair = _solution_generation(instance, scenarios, budget)
            if generated.objective_bound is not None and math.isfinite(
                generated.objective_bound
            ):
                lower = max(lower, float(generated.objective_bound))
            if not generated.optimal or pair is None:
                status = "TIME_LIMIT" if generated.budget_limited else "SOLVER_STOPPED"
                break
            # The native best bound, not a time-limited incumbent, is the
            # global lower bound of P(Y, Xi'). The stored upper pair continues
            # to belong to the completed adversary call, not this new master.
            if generated.objective_bound is None:
                lower = max(lower, float(generated.objective))
            new = [policy for policy in pair if policy not in seen_policies]
            for policy in new:
                if policy not in seen_policies:
                    seen_policies.add(policy)
                    policies.append(policy)
            trace.append(
                {
                    "iteration": iteration + 1,
                    "lower_bound": lower,
                    "upper_bound": upper,
                    "policies": len(policies),
                    "scenarios": len(scenarios),
                    "seconds": time.perf_counter() - started,
                }
            )
            if lower > upper + gap_tolerance():
                status = "NUMERICAL_INCONSISTENCY"
                warnings.append(
                    "global lower bound exceeded upper bound beyond tolerance"
                )
                break
            if upper - lower <= gap_tolerance():
                status = "OPTIMAL_TOL"
                break
            if not new:
                status = "NUMERICAL_STALL"
                warnings.append(
                    "solution generation added no new policy before bound closure"
                )
                break
    except TimeoutError:
        status = "TIME_LIMIT"
    last = budget.last
    return {
        "schema_version": "do23-1.0",
        "method": "do23",
        "instance_id": instance.id,
        "problem_type": instance.problem_type,
        "source_doi": SOURCE_DOI,
        "source_algorithm": "Section 2.2 Algorithm 2; equations (7),(8),(9)",
        "implementation_provenance": "paper-model port; not author-code replication",
        "status": status,
        "exact_certificate": status == "OPTIMAL_TOL",
        "certificate_semantics": "CPLEX and stated relative gap tolerance; not symbolic exactness",
        "upper_bound": upper,
        "lower_bound": min(lower, upper),
        "raw_lower_bound": lower,
        "state": pair_to_dict(incumbent),
        "wall_seconds": time.perf_counter() - started,
        "solver": "CPLEX",
        "solver_threads": solver_threads,
        "algorithm_workers": 1,
        "core_budget": solver_threads,
        "limit_seconds": float(limit_seconds),
        "gap_tolerance": tolerance,
        "iterations": iterations,
        "policy_count": len(policies),
        "scenario_count": len(scenarios),
        "solver_calls": budget.calls,
        "pool_master_calls": budget.pool_calls,
        "separation_calls": budget.separation_calls,
        "solution_generation_calls": budget.generation_calls,
        "native_status": None if last is None else last.status_string,
        "native_status_code": None if last is None else last.status_code,
        "solver_parameters": {} if last is None else last.settings,
        "trace": trace,
        "warnings": warnings,
    }
