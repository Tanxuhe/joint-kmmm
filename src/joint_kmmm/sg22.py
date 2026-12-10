"""Implement APS22 exact scenario generation and the finite-pool heuristic (Algorithms 4 and 5)."""

from __future__ import annotations

import math
import time
from fractions import Fraction
from typing import Iterable, Iterator, Sequence

import numpy as np

from .cplex_adapter import CplexResult, solve_lp, solve_milp, solve_sparse_milp
from .model import Instance, PolicyPair, pair_to_dict

SG_TOL = 1e-7
SG_DEFAULT_MAX_SOLUTIONS = 10_000
SG_DEFAULT_POOL_SIZE = 128
SG_DEFAULT_MAX_SCENARIOS = 256


def _top(values: Iterable[float], gamma: float) -> float:
    ordered = sorted((float(v) for v in values), reverse=True)
    integer = min(len(ordered), int(gamma))
    fractional = gamma - integer
    return sum(ordered[:integer]) + (
        fractional * ordered[integer] if integer < len(ordered) else 0.0
    )


class _Budget:
    def __init__(self, limit_seconds: float, threads: int) -> None:
        self.started = time.perf_counter()
        self.limit_seconds = float(limit_seconds)
        self.deadline = self.started + self.limit_seconds
        self.threads = int(threads)
        self.calls = 0
        self.master_calls = 0
        self.separation_calls = 0
        self.heuristic_init_calls = 0
        self.seconds = 0.0
        self.nodes = 0
        self.last: CplexResult | None = None
        self.last_kind: str | None = None
        self.last_master: CplexResult | None = None
        self.last_separation: CplexResult | None = None

    def check(self) -> None:
        if time.perf_counter() >= self.deadline:
            raise TimeoutError("sg22 budget exhausted")

    def remaining(self) -> float:
        left = self.deadline - time.perf_counter()
        if left <= 0.001:
            raise TimeoutError("sg22 budget exhausted")
        return left

    def milp(self, *args, kind: str = "master") -> CplexResult:
        self.calls += 1
        self.master_calls += kind == "master"
        begin = time.perf_counter()
        result = solve_milp(
            *args,
            threads=self.threads,
            time_limit=self.remaining(),
            deadline=self.deadline,
            mip_rel_gap=1e-8,
            mip_abs_gap=1e-8,
        )
        self.seconds += time.perf_counter() - begin
        self.nodes += int(result.node_count or 0)
        self.last = result
        self.last_kind = kind
        self.last_master = result
        return result

    def sparse_milp(
        self, objective, integrality, lower, upper, rows, *, kind: str = "master"
    ) -> CplexResult:
        self.calls += 1
        self.master_calls += kind == "master"
        begin = time.perf_counter()
        result = solve_sparse_milp(
            objective,
            integrality,
            lower,
            upper,
            rows,
            threads=self.threads,
            time_limit=self.remaining(),
            deadline=self.deadline,
            mip_rel_gap=1e-8,
            mip_abs_gap=1e-8,
        )
        self.seconds += time.perf_counter() - begin
        self.nodes += int(result.node_count or 0)
        self.last = result
        self.last_kind = kind
        self.last_master = result
        return result

    def lp(self, *args) -> CplexResult:
        self.calls += 1
        self.separation_calls += 1
        begin = time.perf_counter()
        result = solve_lp(
            *args,
            threads=self.threads,
            time_limit=self.remaining(),
            deadline=self.deadline,
        )
        self.seconds += time.perf_counter() - begin
        self.last = result
        self.last_kind = "separation_lp"
        self.last_separation = result
        return result


def _spec(instance: Instance):
    # Import lazily so baselines.py can dispatch to this module without an
    # import cycle while its ProblemSpec declarations are still loading.
    from .baselines import _spec as get_spec

    return get_spec(instance)


def _enumerate_policies(instance: Instance) -> Iterator[frozenset[int]]:
    from .baselines import _enumerate_policies as enumerate_policies

    yield from enumerate_policies(instance)


def _nominal_lower_bound(instance: Instance) -> float:
    if instance.problem_type == "selection":
        return float(sum(sorted(instance.c)[: instance.p]))
    if instance.problem_type == "unconstrained_binary":
        return float(sum(value for value in instance.c if value < 0.0))
    if instance.problem_type == "series_parallel_path":
        path = _deterministic_policy(instance, np.zeros(instance.n))
        return float(sum(instance.c[i] for i in path))
    if instance.problem_type == "min_knapsack":
        from .costs import knapsack_lp_lower_bound

        assert instance.weights is not None
        return float(
            knapsack_lp_lower_bound(instance.c, instance.weights, instance.capacity)
        )
    raise NotImplementedError(instance.problem_type)


def _nominal_cost(instance: Instance, policy: frozenset[int]) -> float:
    return float(sum(instance.c[i] for i in policy))


def _policy_cost(
    instance: Instance, policy: frozenset[int], scenario: Sequence[float]
) -> float:
    return float(
        sum(instance.c[i] + instance.d[i] * float(scenario[i]) for i in policy)
    )


def _deterministic_policy(
    instance: Instance, scenario: Sequence[float]
) -> frozenset[int]:
    """Solve the deterministic nominal problem for one generated scenario."""
    costs = [
        float(c) + float(d) * float(scenario[i])
        for i, (c, d) in enumerate(zip(instance.c, instance.d))
    ]
    if instance.problem_type == "selection":
        return frozenset(
            sorted(range(instance.n), key=lambda i: (costs[i], i))[: instance.p]
        )
    if instance.problem_type == "unconstrained_binary":
        return frozenset(i for i, value in enumerate(costs) if value < 0.0)
    if instance.problem_type == "min_knapsack":
        assert instance.weights is not None
        n = instance.n
        rows = [
            (
                {i: float(instance.weights[i]) for i in range(n)},
                float(instance.capacity),
                math.inf,
            )
        ]
        res = solve_sparse_milp(costs, [1] * n, [0.0] * n, [1.0] * n, rows, threads=1)
        if not res.optimal or res.x is None:
            raise TimeoutError("SG22 min_knapsack deterministic subproblem failed")
        return frozenset(i for i in range(n) if res.x[i] >= 0.5)
    if instance.problem_type != "series_parallel_path" or instance.sp_tree is None:
        raise NotImplementedError(instance.problem_type)

    def shortest(node: dict) -> tuple[float, frozenset[int]]:
        if node["type"] == "edge":
            i = int(node["edge"])
            return costs[i], frozenset({i})
        children = [shortest(child) for child in node["children"]]
        if node["type"] == "series":
            return (
                sum(value for value, _ in children),
                frozenset().union(*(path for _, path in children)),
            )
        return min(children, key=lambda item: (item[0], sorted(item[1])))

    return shortest(instance.sp_tree)[1]


def _policy_neighbors(
    instance: Instance, policy: frozenset[int], cap: int
) -> list[frozenset[int]]:
    """Problem-specific local neighbourhood used by SG22 Algorithm 5."""
    result: list[frozenset[int]] = [policy]
    seen = {policy}

    def add(candidate: frozenset[int]) -> None:
        if candidate not in seen and len(result) < cap:
            seen.add(candidate)
            result.append(candidate)

    if instance.problem_type == "selection":
        outside = [i for i in range(instance.n) if i not in policy]
        for removed in policy:
            for added in outside:
                add(frozenset((set(policy) - {removed}) | {added}))
                if len(result) >= cap:
                    return result
        return result
    if instance.problem_type == "unconstrained_binary":
        for i in range(instance.n):
            add(frozenset(set(policy) ^ {i}))
            if len(result) >= cap:
                return result
        return result
    if instance.problem_type == "series_parallel_path":
        # For paths, the recursive feasible-set generator is the natural
        # neighbourhood oracle.  Stop at the requested pool cap; no complete
        # path enumeration is performed in heuristic mode.
        for candidate in _enumerate_policies(instance):
            add(candidate)
            if len(result) >= cap:
                break
        return result
    if instance.problem_type == "min_knapsack":
        assert instance.weights is not None
        w = instance.weights
        cap_w = instance.capacity
        cur_w = sum(w[i] for i in policy)
        outside = [i for i in range(instance.n) if i not in policy]
        for removed in policy:
            if cur_w - w[removed] >= cap_w:
                add(frozenset(policy - {removed}))
                if len(result) >= cap:
                    return result
        for added in outside:
            add(frozenset(policy | {added}))
            if len(result) >= cap:
                return result
        for removed in policy:
            for added in outside:
                if cur_w - w[removed] + w[added] >= cap_w:
                    add(frozenset((set(policy) - {removed}) | {added}))
                    if len(result) >= cap:
                        return result
        return result
    raise NotImplementedError(instance.problem_type)


def _initial_heuristic_pool(instance: Instance, cap: int) -> list[frozenset[int]]:
    """SG22 Algorithm 5 initial partial pool: leave room for scenario-driven enrichment."""
    nominal = _deterministic_policy(instance, np.zeros(instance.n))
    seed_cap = max(2, min(16, cap // 4))
    result = _policy_neighbors(instance, nominal, min(cap, seed_cap))
    seen = set(result)
    if len(result) < min(cap, seed_cap):
        for policy in _enumerate_policies(instance):
            if policy not in seen:
                seen.add(policy)
                result.append(policy)
                if len(result) >= min(cap, seed_cap):
                    break
    return result


def _enumerate_exact_pool(
    instance: Instance,
    space,
    incumbent: Fraction,
    best_pair: PolicyPair,
    budget: _Budget,
    max_solutions: int,
) -> tuple[list[frozenset[int]] | None, str | None]:
    """SG22 Algorithm 4 Line 2 & §3.1: bound-pruned enumeration of X_0(UB*)."""
    policies: list[frozenset[int]] = []
    seen: set[frozenset[int]] = set()
    try:
        for policy in space.below(incumbent, check=budget.check):
            policies.append(policy)
            seen.add(policy)
            if len(policies) > max_solutions:
                return None, "exact_policy_cap_exceeded"
    except TimeoutError:
        return None, "time_limit_during_enumeration"
    # Retain the incumbent policies explicitly so the pool is always nonempty
    # (including at Gamma=0 where X_0(UB*) is empty) and preserves feasibility.
    for policy in best_pair:
        if policy not in seen:
            policies.append(policy)
            seen.add(policy)
    if not policies:
        return None, "empty_exact_policy_set"
    return policies, None


def _classical_robust_value(instance: Instance, policy: frozenset[int]) -> float:
    """Classical single-policy robust value used for the SG22 UB* filter."""
    if not policy:
        return 0.0
    return _nominal_cost(instance, policy) + _top(
        [instance.d[i] for i in policy], instance.gamma
    )


def _master_radius(
    cost_mat: np.ndarray,
    radius: float,
    budget: _Budget,
    k: int = 2,
    tolerance: float = SG_TOL,
) -> tuple[bool, list[int], CplexResult | None]:
    """SG22 Algorithm 3: coverage matrix dominance removal + sparse covering MILP."""
    n_policy, n_scenario = cost_mat.shape
    if n_policy == 0 or n_scenario == 0:
        raise ValueError("SG22 master needs at least one policy and scenario")
    budget.check()
    cov = cost_mat <= (radius + tolerance)
    if not np.all(np.any(cov, axis=0)):
        return False, [], None

    # Build exact scenario-coverage bitmasks per policy row.
    if n_scenario <= 63:
        weights = np.uint64(1) << np.arange(n_scenario, dtype=np.uint64)
        raw_masks = (cov.astype(np.uint64) @ weights).tolist()
    else:
        raw_masks = [0] * n_policy
        for c0 in range(0, n_scenario, 60):
            c1 = min(n_scenario, c0 + 60)
            weights = np.uint64(1) << np.arange(c1 - c0, dtype=np.uint64)
            chunk = (cov[:, c0:c1].astype(np.uint64) @ weights).tolist()
            if c0 == 0:
                raw_masks = chunk
            else:
                for idx, val in enumerate(chunk):
                    if val:
                        raw_masks[idx] |= val << c0

    full_mask = (1 << n_scenario) - 1
    mask_to_pol: dict[int, int] = {}
    for s_idx, mk in enumerate(raw_masks):
        if mk == full_mask:
            return True, [s_idx, s_idx], None
        if mk and mk not in mask_to_pol:
            mask_to_pol[mk] = s_idx

    # Algorithm 3 Line 3: remove dominated solution rows (mask_a subset of mask_b).
    unique_masks = sorted(mask_to_pol.keys(), key=int.bit_count, reverse=True)
    nd_masks: list[int] = []
    for mk in unique_masks:
        if not any((mk & other) == mk for other in nd_masks):
            nd_masks.append(mk)

    # Algorithm 3 Line 4: remove dominated scenario columns (col_a subset of col_b).
    nr = len(nd_masks)
    col_masks_set: set[int] = set()
    for j_idx in range(n_scenario):
        cm = 0
        bit = 1 << j_idx
        for s_i, mk in enumerate(nd_masks):
            if mk & bit:
                cm |= 1 << s_i
        col_masks_set.add(cm)
    unique_cols = sorted(col_masks_set, key=int.bit_count)
    nd_cols: list[int] = []
    for cm in unique_cols:
        if not any((harder & cm) == harder for harder in nd_cols):
            nd_cols.append(cm)

    # Algorithm 3 Line 5: reduced set-covering feasibility MILP (Eqs. 19-22).
    nc = len(nd_cols)
    nvar = nr + nc
    objective = [0.0] * nr + [1.0] * nc
    integrality = [1] * nr + [0] * nc
    lower = [0.0] * nvar
    upper = [1.0] * nvar
    rows: list[tuple[dict[int, float], float, float]] = [
        ({s_i: 1.0 for s_i in range(nr)}, -math.inf, float(k))
    ]
    for c_idx, cm in enumerate(nd_cols):
        entries: dict[int, float] = {nr + c_idx: 1.0}
        bits = cm
        while bits:
            lsb = bits & -bits
            s_i = lsb.bit_length() - 1
            entries[s_i] = 1.0
            bits ^= lsb
        rows.append((entries, 1.0, math.inf))

    result = budget.sparse_milp(
        objective, integrality, lower, upper, rows, kind="master"
    )
    if result.budget_limited:
        raise TimeoutError("SG22 master radius solve reached the time limit")
    if not result.optimal or result.x is None:
        return False, [], result
    if result.objective is not None and result.objective > tolerance:
        return False, [], result
    selected = [mask_to_pol[nd_masks[s_i]] for s_i in range(nr) if result.x[s_i] >= 0.5]
    return bool(selected), selected, result


def _solve_restricted_master(
    cost_mat: np.ndarray,
    budget: _Budget,
    tolerance: float,
    *,
    init_lower: float | None = None,
    init_upper: float | None = None,
    k: int = 2,
) -> tuple[float, float, list[int], CplexResult | None]:
    lower = float(np.max(np.min(cost_mat, axis=0)))
    upper = float(np.min(np.max(cost_mat, axis=1)))
    if init_lower is not None:
        lower = max(lower, init_lower)
    if init_upper is not None:
        upper = min(upper, init_upper)
    if upper < lower:
        upper = lower
    selected: list[int] = []
    last_result: CplexResult | None = None
    scale_tol = tolerance * max(1.0, abs(upper), abs(lower))
    for _ in range(80):
        if upper - lower <= scale_tol:
            break
        radius = 0.5 * (lower + upper)
        feasible, selected_now, result = _master_radius(
            cost_mat, radius, budget, k=k, tolerance=tolerance
        )
        if result is not None:
            last_result = result
        if feasible:
            upper = radius
            selected = selected_now
        else:
            lower = radius
    if not selected:
        feasible, selected_now, result = _master_radius(
            cost_mat, upper + scale_tol, budget, k=k, tolerance=tolerance
        )
        if result is not None:
            last_result = result
        if feasible:
            selected = selected_now
    if not selected:
        raise TimeoutError("SG22 restricted master did not recover a policy tuple")
    return lower, upper, selected, last_result


def _separate(
    instance: Instance,
    pair: PolicyPair,
    budget: _Budget,
) -> tuple[float, np.ndarray, CplexResult]:
    n = instance.n
    x, y = pair
    xx = np.asarray([1.0 if i in x else 0.0 for i in range(n)])
    yy = np.asarray([1.0 if i in y else 0.0 for i in range(n)])
    c = np.asarray(instance.c, dtype=float)
    d = np.asarray(instance.d, dtype=float)
    matrix = np.zeros((3, n + 1), dtype=float)
    matrix[0, :n] = -d * xx
    matrix[0, -1] = 1.0
    matrix[1, :n] = -d * yy
    matrix[1, -1] = 1.0
    matrix[2, :n] = 1.0
    result = budget.lp(
        [0.0] * n + [-1.0],
        matrix,
        [-math.inf, -math.inf, -math.inf],
        [float(c @ xx), float(c @ yy), float(instance.gamma)],
        [0.0] * n + [-math.inf],
        [1.0] * n + [math.inf],
    )
    if not result.optimal or result.x is None or result.objective is None:
        raise TimeoutError("SG22 separation LP was not solved to optimality")
    return -float(result.objective), np.clip(result.x[:n], 0.0, 1.0), result


def _scenario_key(scenario: Sequence[float]) -> tuple[float, ...]:
    return tuple(round(float(value), 10) for value in scenario)


def _base_record(instance: Instance, limit: float, threads: int) -> dict:
    return {
        "schema_version": "new-0.3",
        "method": "sg22",
        "problem_type": instance.problem_type,
        "instance_id": instance.id,
        "limit_seconds": float(limit),
        "solver": "CPLEX",
        "solver_threads": int(threads),
        "algorithm_workers": 1,
        "core_budget": int(threads),
        "warnings": [],
    }


def _native_fields(record: dict, budget: _Budget) -> None:
    if budget.last is None:
        record.update(
            {
                "native_status": None,
                "native_status_code": None,
                "native_objective_bound": None,
                "native_mip_gap": None,
                "native_incumbent_objective": None,
                "native_solver_call_kind": None,
                "solver_parameters": {},
            }
        )
        for label in ("master", "separation"):
            record.update(
                {
                    f"{label}_native_status": None,
                    f"{label}_native_status_code": None,
                    f"{label}_native_objective_bound": None,
                    f"{label}_native_mip_gap": None,
                    f"{label}_native_incumbent_objective": None,
                }
            )
        return
    record.update(
        {
            "native_status": budget.last.status_string,
            "native_status_code": budget.last.status_code,
            "native_objective_bound": budget.last.objective_bound,
            "native_mip_gap": budget.last.mip_gap,
            "native_incumbent_objective": budget.last.objective,
            "native_solver_call_kind": budget.last_kind,
            "solver_parameters": budget.last.settings,
        }
    )
    for label, result in (
        ("master", budget.last_master),
        ("separation", budget.last_separation),
    ):
        record.update(
            {
                f"{label}_native_status": None
                if result is None
                else result.status_string,
                f"{label}_native_status_code": None
                if result is None
                else result.status_code,
                f"{label}_native_objective_bound": None
                if result is None
                else result.objective_bound,
                f"{label}_native_mip_gap": None if result is None else result.mip_gap,
                f"{label}_native_incumbent_objective": None
                if result is None
                else result.objective,
            }
        )


def solve_sg22(
    instance: Instance,
    limit_seconds: float = 30.0,
    *,
    solver_threads: int = 1,
    mode: str = "auto",
    max_solutions: int = SG_DEFAULT_MAX_SOLUTIONS,
    pool_size: int = SG_DEFAULT_POOL_SIZE,
    max_scenarios: int = SG_DEFAULT_MAX_SCENARIOS,
    tolerance: float = SG_TOL,
) -> dict:
    """Run SG22 exact, heuristic, or automatically selected mode."""
    _spec(instance)
    if mode not in {"auto", "exact", "heuristic"}:
        raise ValueError("sg22 mode must be 'auto', 'exact', or 'heuristic'")
    if limit_seconds <= 0 or solver_threads < 1:
        raise ValueError("limit_seconds must be positive and solver_threads >= 1")
    if max_solutions < 1 or pool_size < 2 or max_scenarios < 1:
        raise ValueError("max_solutions, pool_size, and max_scenarios are invalid")

    budget = _Budget(limit_seconds, solver_threads)
    record = _base_record(instance, limit_seconds, solver_threads)
    from .ea_support import (
        EABudget,
        PolicySpace,
        classical_robust,
        local_search,
        single_cost,
    )

    space = PolicySpace(instance)
    nom_val, nom_pol, _ = space.optimize()
    ub_exact: Fraction = single_cost(instance, nom_pol)
    best_pair: PolicyPair = (nom_pol, nom_pol)

    def update_ub(val: Fraction, pair: PolicyPair) -> None:
        nonlocal ub_exact, best_pair
        if val < ub_exact:
            ub_exact = val
            best_pair = pair

    execution_mode = "heuristic"
    fallback_reason: str | None = None
    policies: list[frozenset[int]] | None = None
    init_begin = time.perf_counter()

    if mode in {"auto", "exact"}:
        # SG22 Algorithm 4 Line 1 & §4.1.1: obtain a tight initial UB* via
        # classical robust + bounded local search before enumerating X_0(UB*).
        try:
            classical_robust(space, budget.check, lambda v, p: update_ub(v, (p, p)), {})
            ls_deadline = min(
                budget.deadline, time.perf_counter() + max(0.5, 0.25 * limit_seconds)
            )
            ls_budget = EABudget(ls_deadline, solver_threads)
            try:
                local_search(instance, space, ls_budget, update_ub, {})
            except TimeoutError:
                pass
            budget.calls += ls_budget.calls
            budget.heuristic_init_calls += ls_budget.calls
            budget.seconds += ls_budget.seconds
            budget.nodes += ls_budget.nodes
            if ls_budget.last is not None:
                budget.last = ls_budget.last
                budget.last_kind = ls_budget.last_kind
            budget.check()
            policies, fallback_reason = _enumerate_exact_pool(
                instance, space, ub_exact, best_pair, budget, int(max_solutions)
            )
        except TimeoutError:
            policies, fallback_reason = None, "time_limit_during_enumeration"
        if policies is not None:
            execution_mode = "exact"
        elif mode == "exact":
            record.update(
                {
                    "status": "RESOURCE_LIMIT"
                    if fallback_reason == "exact_policy_cap_exceeded"
                    else "TIME_LIMIT",
                    "execution_mode": "exact",
                    "exact_certificate": False,
                    "fallback_reason": fallback_reason,
                    "policy_count": 0,
                    "scenario_count": 0,
                    "upper_bound": float(ub_exact),
                    "lower_bound": float(nom_val),
                    "state": pair_to_dict(best_pair),
                    "wall_seconds": time.perf_counter() - budget.started,
                    "solver_calls": budget.calls,
                    "master_calls": budget.master_calls,
                    "separation_calls": budget.separation_calls,
                    "heuristic_init_calls": budget.heuristic_init_calls,
                    "mip_node_count": budget.nodes,
                }
            )
            _native_fields(record, budget)
            return record

    initial_ub_seconds = time.perf_counter() - init_begin
    incumbent = float(ub_exact)

    if policies is None:
        execution_mode = "heuristic"
        if fallback_reason is None and mode == "heuristic":
            fallback_reason = "heuristic_requested"
        try:
            policies = _initial_heuristic_pool(instance, int(pool_size))
        except TimeoutError:
            policies = [best_pair[0]]
    else:
        fallback_reason = None

    # Precompute vectorized policy-cost structures for fast scenario evaluation.
    n = instance.n
    c_vec = np.asarray(instance.c, dtype=np.float64)
    d_vec = np.asarray(instance.d, dtype=np.float64)

    def _build_policy_matrix(
        pols: Sequence[frozenset[int]],
    ) -> tuple[np.ndarray, np.ndarray]:
        p_mat = np.zeros((len(pols), n), dtype=np.float64)
        for s_idx, pol in enumerate(pols):
            for i in pol:
                p_mat[s_idx, i] = 1.0
        return p_mat, p_mat @ c_vec

    P_mat, nom_costs = _build_policy_matrix(policies)
    policy_set = set(policies)

    # The exact policy set is fixed.  In heuristic mode it is enriched after
    # every violating separation scenario, just as Algorithm 5 prescribes.
    scenarios: list[np.ndarray] = [np.zeros(n, dtype=np.float64)]
    scenario_keys = {_scenario_key(scenarios[0])}
    converged = False
    timed_out = False
    global_lb = float(nom_val)
    trace: list[dict] = []

    try:
        while len(scenarios) < max_scenarios:
            budget.check()
            scen_mat = np.column_stack([d_vec * sc for sc in scenarios])
            cost_mat = nom_costs[:, None] + (P_mat @ scen_mat)
            lower, upper, selected, _master_result = _solve_restricted_master(
                cost_mat,
                budget,
                tolerance,
                init_lower=global_lb if execution_mode == "exact" else None,
                init_upper=incumbent if execution_mode == "exact" else None,
            )
            if execution_mode == "exact":
                global_lb = max(global_lb, lower)
            selected_policies = [policies[i] for i in selected[:2]]
            if len(selected_policies) == 1:
                selected_policies.append(selected_policies[0])
            pair = (selected_policies[0], selected_policies[1])
            worst, scenario, _sep_result = _separate(instance, pair, budget)
            if worst < incumbent - tolerance:
                incumbent = worst
                best_pair = pair
                trace.append(
                    {
                        "seconds": time.perf_counter() - budget.started,
                        "upper_bound": incumbent,
                        "scenario_count": len(scenarios),
                    }
                )
            violation = worst - upper
            if violation <= tolerance * max(1.0, abs(worst), abs(upper)):
                converged = True
                if worst < incumbent + tolerance:
                    incumbent = min(incumbent, worst)
                break
            key = _scenario_key(scenario)
            if key in scenario_keys:
                record["warnings"].append("separation returned a repeated scenario")
                break
            scenario_keys.add(key)
            scenarios.append(scenario)
            if execution_mode == "heuristic" and len(policies) < pool_size:
                new_policy = _deterministic_policy(instance, scenario)
                step_cap = min(
                    pool_size - len(policies), max(2, min(8, pool_size // 8))
                )
                added = False
                for candidate in _policy_neighbors(instance, new_policy, step_cap):
                    if candidate not in policy_set:
                        policy_set.add(candidate)
                        policies.append(candidate)
                        added = True
                        if len(policies) >= pool_size:
                            break
                if added:
                    P_mat, nom_costs = _build_policy_matrix(policies)
        else:
            record["warnings"].append("maximum scenario count reached")
    except TimeoutError:
        timed_out = True

    if converged and execution_mode == "exact":
        status = "OPTIMAL_TOL"
        lower_bound = incumbent
        exact_certificate = True
    elif timed_out:
        status = "TIME_LIMIT"
        lower_bound = global_lb if execution_mode == "exact" else float(nom_val)
        exact_certificate = False
    elif execution_mode == "exact":
        status = "RESOURCE_LIMIT"
        lower_bound = global_lb
        exact_certificate = False
    else:
        status = "HEURISTIC"
        lower_bound = float(nom_val)
        exact_certificate = False

    record.update(
        {
            "status": status,
            "execution_mode": execution_mode,
            "requested_mode": mode,
            "exact_certificate": exact_certificate,
            "fallback_reason": fallback_reason,
            "policy_count": len(policies),
            "scenario_count": len(scenarios),
            "upper_bound": incumbent,
            "lower_bound": min(float(lower_bound), incumbent),
            "state": pair_to_dict(best_pair),
            "trace": trace,
            "wall_seconds": time.perf_counter() - budget.started,
            "initial_ub_seconds": initial_ub_seconds,
            "solver_calls": budget.calls,
            "master_calls": budget.master_calls,
            "separation_calls": budget.separation_calls,
            "heuristic_init_calls": budget.heuristic_init_calls,
            "mip_node_count": budget.nodes,
            "implementation": "arslan_poss_silva_2022_scenario_generation_v2",
            "master_method": "vertex_p_center_binary_search_dominance_reduced",
            "separation_method": "budgeted_uncertainty_CPLEX_LP",
        }
    )
    _native_fields(record, budget)
    return record
