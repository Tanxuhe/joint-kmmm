from __future__ import annotations

import heapq
import itertools
import math
import time
from fractions import Fraction
from math import gcd
from typing import Any, Iterable

import numpy as np

from .cplex_adapter import CplexResult, SolverDeadlineExpired, solve_lp, solve_milp
from .model import Instance, PolicyPair, pair_to_dict
from .robust import nominal_pair

MIP_REL_GAP = 1e-8
MIP_ABS_GAP = 1e-8
BB_TOL = 5e-8


def _top(values: Iterable[float], gamma: float) -> float:
    ordered = sorted((float(v) for v in values), reverse=True)
    integer = min(len(ordered), int(gamma))
    fractional = gamma - integer
    return sum(ordered[:integer]) + (
        fractional * ordered[integer] if integer < len(ordered) else 0.0
    )


def _state(x: np.ndarray, y: np.ndarray) -> dict[str, list[int]]:
    return {
        "x": [int(i) for i, value in enumerate(x) if round(float(value))],
        "y": [int(i) for i, value in enumerate(y) if round(float(value))],
    }


def _pair(data: dict[str, list[int]]) -> PolicyPair:
    return frozenset(data["x"]), frozenset(data["y"])


def _base(
    instance: Instance, method: str, limit: float, threads: int
) -> dict[str, Any]:
    return {
        "schema_version": "new-0.2",
        "method": method,
        "problem_type": instance.problem_type,
        "instance_id": instance.id,
        "limit_seconds": float(limit),
        "solver": "CPLEX",
        "solver_threads": int(threads),
        "algorithm_workers": 1,
        "core_budget": int(threads),
        "warnings": [],
    }


def _finish(
    record: dict[str, Any],
    started: float,
    status: str,
    upper: float | None,
    lower: float | None,
    state: dict[str, list[int]] | None,
    native: CplexResult | None = None,
) -> dict[str, Any]:
    record.update(
        {
            "status": status,
            "native_status": None if native is None else native.status_string,
            "native_status_code": None if native is None else native.status_code,
            "upper_bound": upper,
            "lower_bound": lower,
            "state": state,
            "wall_seconds": time.perf_counter() - started,
        }
    )
    if native is not None:
        record.update(
            {
                "native_incumbent_objective": native.objective,
                "native_objective_bound": native.objective_bound,
                "native_mip_gap": native.mip_gap,
                "mip_node_count": native.node_count,
                "solver_parameters": native.settings,
            }
        )
    return record


class SelectionSpec:
    """Problem adapter for the current cardinality-selection baseline."""

    name = "selection"

    @staticmethod
    def add_policy_constraints(
        rows: list[list[float]],
        lo: list[float],
        hi: list[float],
        n: int,
        p: int,
        offset: int,
    ) -> None:
        row = [0.0] * (offset + 1)
        row[:n] = [1.0] * n
        rows.append(row)
        lo.append(float(p))
        hi.append(float(p))

    @staticmethod
    def initial_solution(instance: Instance) -> PolicyPair:
        return nominal_pair(instance)

    @staticmethod
    def policy_rows(
        instance: Instance, size: int, offset: int
    ) -> list[tuple[dict[int, float], float, float]]:
        return [
            (
                {offset + i: 1.0 for i in range(instance.n)},
                float(instance.p),
                float(instance.p),
            )
        ]

    @staticmethod
    def enumerate_policies(instance: Instance):
        return (
            frozenset(combo)
            for combo in itertools.combinations(range(instance.n), instance.p)
        )


class UnconstrainedBinarySpec:
    name = "unconstrained_binary"

    @staticmethod
    def policy_rows(
        instance: Instance, size: int, offset: int
    ) -> list[tuple[dict[int, float], float, float]]:
        return []

    @staticmethod
    def enumerate_policies(instance: Instance):
        for mask in range(1 << instance.n):
            yield frozenset(i for i in range(instance.n) if mask & (1 << i))

    @staticmethod
    def initial_solution(instance: Instance) -> PolicyPair:
        return nominal_pair(instance)


def _path_arcs(tree: dict[str, Any]):
    """Extract network-balance rows from the two-terminal series-parallel tree."""
    arcs: list[tuple[int, int, int]] = []
    next_node = 0

    def new_node() -> int:
        nonlocal next_node
        value = next_node
        next_node += 1
        return value

    def build(
        node: dict[str, Any], source: int | None = None, sink: int | None = None
    ) -> tuple[int, int]:
        s = new_node() if source is None else source
        t = new_node() if sink is None else sink
        kind = node["type"]
        if kind == "edge":
            arcs.append((int(node["edge"]), s, t))
        elif kind == "parallel":
            for child in node["children"]:
                build(child, s, t)
        elif kind == "series":
            children = node["children"]
            left = s
            for index, child in enumerate(children):
                right = t if index == len(children) - 1 else new_node()
                build(child, left, right)
                left = right
        else:
            raise ValueError(f"unknown series-parallel node {kind!r}")
        return s, t

    source, sink = build(tree)
    return next_node, source, sink, arcs


class SeriesParallelPathSpec:
    name = "series_parallel_path"

    @staticmethod
    def _graph(instance: Instance):
        if instance.sp_tree is None:
            raise ValueError("series-parallel path instance has no decomposition tree")
        return _path_arcs(instance.sp_tree)

    @staticmethod
    def policy_rows(
        instance: Instance, size: int, offset: int
    ) -> list[tuple[dict[int, float], float, float]]:
        nodes, source, sink, arcs = SeriesParallelPathSpec._graph(instance)
        outgoing = [[] for _ in range(nodes)]
        incoming = [[] for _ in range(nodes)]
        for edge, u, v in arcs:
            outgoing[u].append(edge)
            incoming[v].append(edge)
        rows: list[tuple[dict[int, float], float, float]] = []
        for node in range(nodes):
            entries: dict[int, float] = {}
            for edge in outgoing[node]:
                entries[offset + edge] = entries.get(offset + edge, 0.0) + 1.0
            for edge in incoming[node]:
                entries[offset + edge] = entries.get(offset + edge, 0.0) - 1.0
            rhs = 1.0 if node == source else -1.0 if node == sink else 0.0
            rows.append((entries, rhs, rhs))
        return rows

    @staticmethod
    def enumerate_policies(instance: Instance):
        if instance.sp_tree is None:
            raise ValueError("series-parallel path instance has no decomposition tree")

        def paths(node: dict[str, Any]):
            if node["type"] == "edge":
                yield frozenset({int(node["edge"])})
                return
            if node["type"] == "parallel":
                for child in node["children"]:
                    yield from paths(child)
                return

            # Stream the Cartesian product of series components. Avoid materializing all paths before applying the cap.
            children = node["children"]

            def series_paths(index: int, prefix: frozenset[int]):
                if index == len(children):
                    yield prefix
                    return
                for child_path in paths(children[index]):
                    yield from series_paths(index + 1, prefix | child_path)

            yield from series_paths(0, frozenset())

        yield from paths(instance.sp_tree)

    @staticmethod
    def initial_solution(instance: Instance) -> PolicyPair:
        return nominal_pair(instance)


class MinKnapsackSpec:
    name = "min_knapsack"

    @staticmethod
    def policy_rows(
        instance: Instance, size: int, offset: int
    ) -> list[tuple[dict[int, float], float, float]]:
        if instance.weights is None:
            raise ValueError("min_knapsack instance has no weights")
        return [
            (
                {offset + i: float(instance.weights[i]) for i in range(instance.n)},
                float(instance.capacity),
                math.inf,
            )
        ]

    @staticmethod
    def enumerate_policies(instance: Instance):
        if instance.weights is None:
            raise ValueError("min_knapsack instance has no weights")
        n = instance.n
        w = instance.weights
        cap = instance.capacity
        suf_w = [0] * (n + 1)
        for i in range(n - 1, -1, -1):
            suf_w[i] = suf_w[i + 1] + w[i]
        if suf_w[0] < cap:
            return
        chosen: list[int] = []
        # Iterative DFS: [idx, cur_w, step, did_push]
        stack: list[list] = [[0, 0, 0, False]]
        while stack:
            frame = stack[-1]
            idx, cur_w, step, did_push = frame
            if idx == n:
                if cur_w >= cap:
                    yield frozenset(chosen)
                stack.pop()
                continue
            if step == 0:
                frame[2] = 1
                if cur_w + w[idx] + suf_w[idx + 1] >= cap:
                    chosen.append(idx)
                    frame[3] = True
                    stack.append([idx + 1, cur_w + w[idx], 0, False])
            elif step == 1:
                if did_push:
                    chosen.pop()
                    frame[3] = False
                frame[2] = 2
                if cur_w + suf_w[idx + 1] >= cap:
                    stack.append([idx + 1, cur_w, 0, False])
            else:
                stack.pop()

    @staticmethod
    def initial_solution(instance: Instance) -> PolicyPair:
        return nominal_pair(instance)


def _spec(instance: Instance):
    if instance.problem_type == "selection":
        return SelectionSpec
    if instance.problem_type == "unconstrained_binary":
        return UnconstrainedBinarySpec
    if instance.problem_type == "series_parallel_path":
        return SeriesParallelPathSpec
    if instance.problem_type == "min_knapsack":
        return MinKnapsackSpec
    raise NotImplementedError(f"no baseline ProblemSpec for {instance.problem_type!r}")


def _policy_rows(instance: Instance, size: int, offset: int):
    return _spec(instance).policy_rows(instance, size, offset)


def _enumerate_policies(instance: Instance):
    return _spec(instance).enumerate_policies(instance)


def _nominal_lower_bound(instance: Instance) -> float:
    """Use the nominal optimum of the feasible set as a lower bound on the robust optimum."""
    if instance.problem_type == "selection":
        return float(sum(sorted(instance.c)[: instance.p]))
    if instance.problem_type == "unconstrained_binary":
        return float(sum(value for value in instance.c if value < 0.0))
    if instance.problem_type == "series_parallel_path":
        path = _spec(instance).initial_solution(instance)[0]
        return float(sum(instance.c[i] for i in path))
    if instance.problem_type == "min_knapsack":
        from .costs import knapsack_lp_lower_bound

        assert instance.weights is not None
        return float(
            knapsack_lp_lower_bound(instance.c, instance.weights, instance.capacity)
        )
    raise NotImplementedError(instance.problem_type)


def solve_hkw_mip(
    instance: Instance, limit_seconds: float = 30.0, *, solver_threads: int = 1
) -> dict[str, Any]:
    """HKW15 complete McCormick formulation for the active ``ProblemSpec``."""
    if solver_threads < 1:
        raise ValueError("solver_threads must be positive")
    if limit_seconds < 0 or not math.isfinite(limit_seconds):
        raise ValueError("limit_seconds must be finite and nonnegative")
    _spec(instance)
    started = time.perf_counter()
    deadline = started + limit_seconds
    record = _base(instance, "hkw_mip", limit_seconds, solver_threads)
    record.update(
        implementation="hkw15_complete_mccormick_cplex_global_budget_v2",
        time_budget_scope="end_to_end_including_build_and_validation",
        optimizer_started=False,
    )
    if started >= deadline:
        return _finish(record, started, "TIME_LIMIT", None, None, None)
    n = instance.n
    # x,y, rho_x,rho_y,u,alpha,theta
    ix, iy = 0, n
    irx, iry, iu = 2 * n, 3 * n, 4 * n
    ialpha, itheta = 5 * n, 5 * n + 1
    size = 5 * n + 2
    objective = (
        [0.0] * (2 * n)
        + list(instance.c)
        + list(instance.c)
        + [1.0] * n
        + [0.0, instance.gamma]
    )
    integrality = [1] * (2 * n) + [0] * (3 * n + 2)
    lower = [0.0] * size
    upper = (
        [1.0] * (4 * n) + [float("inf")] * n + [1.0, float(max(instance.d, default=0))]
    )
    matrix: list[list[float]] = []
    row_lo: list[float] = []
    row_hi: list[float] = []

    def row(
        entries: dict[int, float], lo: float = -math.inf, hi: float = math.inf
    ) -> None:
        if time.perf_counter() >= deadline:
            raise SolverDeadlineExpired({"optimizer_started": False})
        values = [0.0] * size
        for index, coefficient in entries.items():
            values[index] = coefficient
        matrix.append(values)
        row_lo.append(lo)
        row_hi.append(hi)

    try:
        return _hkw_build_and_solve(
            instance,
            solver_threads,
            started,
            deadline,
            record,
            n,
            ix,
            iy,
            irx,
            iry,
            iu,
            ialpha,
            itheta,
            size,
            objective,
            integrality,
            lower,
            upper,
            matrix,
            row_lo,
            row_hi,
            row,
        )
    except SolverDeadlineExpired as exc:
        record.update(
            optimizer_started=False,
            solver_parameters=exc.settings,
            model_build_seconds=time.perf_counter() - started,
            stop_reason=str(exc),
        )
        return _finish(record, started, "TIME_LIMIT", None, None, None)


def _hkw_build_and_solve(
    instance,
    solver_threads,
    started,
    deadline,
    record,
    n,
    ix,
    iy,
    irx,
    iry,
    iu,
    ialpha,
    itheta,
    size,
    objective,
    integrality,
    lower,
    upper,
    matrix,
    row_lo,
    row_hi,
    row,
):
    for i in range(n):
        # rho_x = alpha*x and rho_y = (1-alpha)*y, complete McCormick envelopes.
        row({irx + i: 1, ix + i: -1}, hi=0)
        row({irx + i: 1, ialpha: -1}, hi=0)
        row({irx + i: -1, ix + i: 1, ialpha: 1}, hi=1)
        row({iry + i: 1, iy + i: -1}, hi=0)
        row({iry + i: 1, ialpha: 1}, hi=1)
        # rho_y >= y - alpha
        row({iry + i: -1, iy + i: 1, ialpha: -1}, hi=0)
        row(
            {irx + i: instance.d[i], iry + i: instance.d[i], itheta: -1, iu + i: -1},
            lo=-math.inf,
            hi=0,
        )
    # ``policy_rows`` is expressed in a block-local coordinate system.  Shift
    # it onto x and y separately.  Path rows therefore become ordinary flow
    # conservation rows, while free binary has no rows.
    local_rows = _policy_rows(instance, size, 0)
    for entries, lower_bound, upper_bound in local_rows:
        row(
            {index: coefficient for index, coefficient in entries.items()},
            lo=lower_bound,
            hi=upper_bound,
        )
    for entries, lower_bound, upper_bound in local_rows:
        row(
            {n + index: coefficient for index, coefficient in entries.items()},
            lo=lower_bound,
            hi=upper_bound,
        )
    row({ialpha: 1}, lo=0, hi=1)
    record["python_model_build_seconds"] = time.perf_counter() - started
    result = solve_milp(
        objective,
        integrality,
        lower,
        upper,
        np.asarray(matrix),
        row_lo,
        row_hi,
        threads=solver_threads,
        time_limit=max(0.0, deadline - time.perf_counter()),
        deadline=deadline,
        mip_rel_gap=MIP_REL_GAP,
        mip_abs_gap=MIP_ABS_GAP,
    )
    post_started = time.perf_counter()
    state = None
    upper_value = None
    if result.x is not None:
        state = _state(result.x[ix : ix + n], result.x[iy : iy + n])
        from .ea_support import PolicySpace, parameter_upper

        pair = _pair(state)
        space = PolicySpace(instance)
        if not all(space.feasible(policy) for policy in pair):
            state = None
            record["warnings"].append(
                "native rounded policy failed exact feasibility validation"
            )
        else:
            witness = parameter_upper(
                instance, pair, result.x[ialpha], result.x[itheta]
            )
            upper_value = float(witness)
            record["exact_incumbent_upper"] = str(witness)
    expired = time.perf_counter() >= deadline
    status = (
        "TIME_LIMIT"
        if expired or result.budget_limited
        else "OPTIMAL_TOL"
        if result.optimal and state is not None
        else "FAILED"
    )
    if status == "OPTIMAL_TOL" and (
        result.objective_bound is None
        or upper_value - result.objective_bound
        > max(MIP_ABS_GAP, MIP_REL_GAP * abs(upper_value)) + 1e-7
    ):
        status = "NUMERICAL_STALL"
    record.update(
        optimizer_started=True,
        model_build_seconds=record["python_model_build_seconds"]
        + result.settings.get("model_build_seconds", 0.0),
        native_optimizer_seconds=result.settings.get("optimizer_seconds"),
        postprocessing_seconds=time.perf_counter() - post_started,
        validation_after_deadline=expired,
        native_proof_after_deadline=bool(
            result.optimal
            and result.settings.get("solve_returned_at", post_started) > deadline
        ),
        incumbent_evaluation="linear_pass_feasible_alpha_theta_witness",
    )
    record["model_columns"] = size
    record["model_rows"] = len(matrix)
    return _finish(
        record, started, status, upper_value, result.objective_bound, state, result
    )


def _alpha_events(instance: Instance) -> list[float]:
    """Return CGKP19 branching events from nominal slopes and pairwise deviation breakpoints."""
    values: set[Fraction] = {Fraction(0), Fraction(1, 2)}
    unique_d = sorted(set(instance.d))
    quads = tuple(itertools.product((0, 1), repeat=4))
    for i, dh in enumerate(unique_d):
        for dl in unique_d[i + 1 :]:
            for xh1, xh2, xl1, xl2 in quads:
                den = dh * (xh1 - xh2) - dl * (xl1 - xl2)
                if den == 0:
                    continue
                num = dl * xl2 - dh * xh2
                if den < 0:
                    num, den = -num, -den
                if 0 < 2 * num < den:
                    values.add(Fraction(num, den))
    return [float(value) for value in sorted(values)]


# Faithful CGKP19 selection implementations

import bisect


class _BBBudget:
    def __init__(self, limit_seconds: float, threads: int, started: float) -> None:
        self.limit_seconds = float(limit_seconds)
        self.threads = int(threads)
        self.started = started
        self.deadline = started + float(limit_seconds)
        self.calls = 0
        self.seconds = 0.0
        self.nodes = 0
        self.last: CplexResult | None = None
        self.last_kind: str | None = None

    def remaining(self) -> float:
        left = self.deadline - time.perf_counter()
        if left <= 0.001:
            raise TimeoutError("CGKP19-BB budget exhausted")
        return left

    def milp(self, *args, **kwargs) -> CplexResult:
        self.calls += 1
        begin = time.perf_counter()
        result = solve_milp(
            *args,
            threads=self.threads,
            time_limit=self.remaining(),
            deadline=self.deadline,
            mip_rel_gap=MIP_REL_GAP,
            mip_abs_gap=MIP_ABS_GAP,
            **kwargs,
        )
        self.seconds += time.perf_counter() - begin
        self.nodes += int(result.node_count or 0)
        self.last = result
        self.last_kind = "milp"
        return result

    def lp(self, *args, **kwargs) -> CplexResult:
        self.calls += 1
        begin = time.perf_counter()
        result = solve_lp(
            *args,
            threads=self.threads,
            time_limit=self.remaining(),
            deadline=self.deadline,
            **kwargs,
        )
        self.seconds += time.perf_counter() - begin
        self.last = result
        self.last_kind = "lp"
        return result


def _bb_h_alpha(instance: Instance, budget: _BBBudget, alpha: float):
    n = instance.n
    local_rows = _policy_rows(instance, 3 * n + 1, 0)
    size = 3 * n + 1
    theta = 3 * n
    objective = np.r_[
        alpha * np.asarray(instance.c),
        (1 - alpha) * np.asarray(instance.c),
        np.ones(n),
        instance.gamma,
    ]
    matrix = np.zeros((n + 2 * len(local_rows), size))
    lo = np.full(matrix.shape[0], -np.inf)
    hi = np.zeros(matrix.shape[0])
    for i, d in enumerate(instance.d):
        matrix[i, i] = alpha * d
        matrix[i, n + i] = (1 - alpha) * d
        matrix[i, 2 * n + i] = -1.0
        matrix[i, theta] = -1.0
    row_number = n
    for entries, lower_bound, upper_bound in local_rows:
        for index, coefficient in entries.items():
            matrix[row_number, index] = coefficient
        lo[row_number] = lower_bound
        hi[row_number] = upper_bound
        row_number += 1
    for entries, lower_bound, upper_bound in local_rows:
        for index, coefficient in entries.items():
            matrix[row_number, n + index] = coefficient
        lo[row_number] = lower_bound
        hi[row_number] = upper_bound
        row_number += 1
    result = budget.milp(
        objective,
        [1] * (2 * n) + [0] * (n + 1),
        np.zeros(size),
        np.r_[np.ones(2 * n), np.full(n, np.inf), max(instance.d, default=0)],
        matrix,
        lo,
        hi,
    )
    x = y = None
    if result.x is not None:
        x = np.rint(result.x[:n]).astype(int)
        y = np.rint(result.x[n : 2 * n]).astype(int)
    return result, x, y


def _bb_auxiliary(
    instance: Instance,
    budget: _BBBudget,
    alpha: float,
    kind: str,
    left: float,
    right: float,
):
    n = instance.n
    local_rows = _policy_rows(instance, 4 * n + 1, 0)
    size = 4 * n + 1
    theta = 3 * n
    weight = right if kind == "left" else left
    extra = left - right
    objective = np.r_[
        weight * np.asarray(instance.c),
        (1 - weight) * np.asarray(instance.c),
        np.ones(n),
        instance.gamma,
        extra * np.asarray(instance.d),
    ]
    rows = 2 * n + 2 * len(local_rows) + 1
    matrix = np.zeros((rows, size))
    lo = np.full(rows, -np.inf)
    hi = np.zeros(rows)
    for i, d in enumerate(instance.d):
        matrix[i, i] = alpha * d
        matrix[i, n + i] = (1 - alpha) * d
        matrix[i, 2 * n + i] = -1.0
        matrix[i, theta] = -1.0
        matrix[n + i, 3 * n + 1 + i] = 1.0
        matrix[n + i, (n + i) if kind == "left" else i] = -1.0
    # Keep linking rows disjoint from both policy constraint blocks.
    row_number = 2 * n
    for entries, lower_bound, upper_bound in local_rows:
        for index, coefficient in entries.items():
            matrix[row_number, index] = coefficient
        lo[row_number] = lower_bound
        hi[row_number] = upper_bound
        row_number += 1
    for entries, lower_bound, upper_bound in local_rows:
        for index, coefficient in entries.items():
            matrix[row_number, n + index] = coefficient
        lo[row_number] = lower_bound
        hi[row_number] = upper_bound
        row_number += 1
    matrix[row_number, 3 * n + 1 :] = 1.0
    hi[row_number] = instance.gamma
    result = budget.milp(
        objective,
        [1] * (2 * n) + [0] * (2 * n + 1),
        np.zeros(size),
        np.r_[
            np.ones(2 * n),
            np.full(n, np.inf),
            max(instance.d, default=0),
            np.full(n, 1.0),
        ],
        matrix,
        lo,
        hi,
    )
    x = y = None
    if result.x is not None:
        x = np.rint(result.x[:n]).astype(int)
        y = np.rint(result.x[n : 2 * n]).astype(int)
    return result, x, y


def _bb_alpha_start(instance: Instance, budget: _BBBudget, update) -> float:
    alpha = 1.0 / 3.0
    previous = math.inf
    c = np.asarray(instance.c, dtype=float)
    d = np.asarray(instance.d, dtype=float)
    n = instance.n
    for _ in range(10000):
        result, x, y = _bb_h_alpha(instance, budget, alpha)
        if not result.optimal or x is None or y is None or result.objective is None:
            raise TimeoutError("CGKP19-BB BCD h(alpha) incomplete")
        update(result, x, y, alpha)
        if result.objective >= previous - 1e-8:
            return alpha
        previous = result.objective
        matrix = np.zeros((n, n + 2))
        matrix[:, 0] = d * (x - y)
        matrix[:, 1] = -1.0
        matrix[:, 2:] = -np.eye(n)
        lp = budget.lp(
            np.r_[c @ (x - y), instance.gamma, np.ones(n)],
            matrix,
            [-np.inf] * n,
            [-d[i] * y[i] for i in range(n)],
            [0.0, 0.0] + [0.0] * n,
            [1.0, np.inf] + [np.inf] * n,
        )
        if not lp.optimal or lp.x is None:
            raise TimeoutError("CGKP19-BB BCD alpha LP incomplete")
        alpha_lp = float(lp.x[0])
        update(lp, x, y, alpha_lp)
        alpha = 1 - alpha_lp if alpha_lp > 0.5 else alpha_lp
    raise ArithmeticError("CGKP19-BB BCD safeguard")


def _bb_dual_witness(
    c: np.ndarray,
    d: np.ndarray,
    gamma: float,
    x: np.ndarray,
    y: np.ndarray,
    alpha: float,
    theta: float,
) -> float:
    """O(n) dual-feasible upper bound on cost(x, y) for fixed (alpha, theta)."""
    a = min(1.0, max(0.0, float(alpha)))
    t = max(0.0, float(theta))
    w = a * x + (1.0 - a) * y
    return float(gamma * t + np.dot(c, w) + np.sum(np.maximum(0.0, d * w - t)))


class _SelectionBB:
    def __init__(
        self,
        instance: Instance,
        budget: _BBBudget,
        events: list[float],
        incumbent: float,
        pair: PolicyPair,
    ):
        self.instance = instance
        self.budget = budget
        self.events = events
        self.incumbent = incumbent
        self.pair = pair
        self.h_cache: dict[float, tuple[float, float, np.ndarray, np.ndarray]] = {}
        self.frontier: list[tuple[float, int, float, float, float]] = []
        self.serial = 0
        self.interval_lows: list[float] = []
        self.terminal_lows: list[float] = []
        self.intervals_pruned = 0
        self.intervals_closed = 0
        # Use the domain-specific nominal lower bound, including signed costs.
        self.active_lower = _nominal_lower_bound(instance)
        self.trace: list[dict[str, Any]] = []
        self.last_result: CplexResult | None = None
        self.c = np.asarray(instance.c, dtype=float)
        self.d = np.asarray(instance.d, dtype=float)

    def update(
        self, result: CplexResult, x: np.ndarray, y: np.ndarray, alpha: float
    ) -> None:
        """CGKP19 Algorithm 1 Line 16 / §2.2 BCD: update UB using O(n) feasible dual witness."""
        self.last_result = result
        pair = (
            frozenset(np.flatnonzero(x).tolist()),
            frozenset(np.flatnonzero(y).tolist()),
        )
        n = self.instance.n
        if result.x is not None and len(result.x) == 3 * n + 1:
            value = _bb_dual_witness(
                self.c, self.d, self.instance.gamma, x, y, alpha, float(result.x[3 * n])
            )
        elif result.x is not None and len(result.x) == n + 2:
            value = _bb_dual_witness(
                self.c, self.d, self.instance.gamma, x, y, alpha, float(result.x[1])
            )
        elif result.objective is not None:
            value = float(result.objective)
        else:
            return
        if value < self.incumbent:
            self.incumbent = value
            self.pair = pair
            self.trace.append(
                {
                    "step": alpha,
                    "seconds": time.perf_counter() - self.budget.started,
                    "upper_bound": value,
                }
            )

    def h(self, alpha: float) -> float:
        if alpha not in self.h_cache:
            result, x, y = _bb_h_alpha(self.instance, self.budget, alpha)
            if not result.optimal or x is None or y is None or result.objective is None:
                raise TimeoutError("CGKP19-BB h(alpha) not proven optimal")
            ub_h = float(result.objective)
            lb_h = (
                ub_h
                if result.objective_bound is None
                else min(ub_h, float(result.objective_bound))
            )
            self.h_cache[alpha] = (ub_h, lb_h, x, y)
            self.update(result, x, y, alpha)
        return self.h_cache[alpha][0]

    def push(self, left: float, right: float, parent: float) -> None:
        il = bisect.bisect_right(self.events, left + 1e-13)
        ir = bisect.bisect_left(self.events, right - 1e-13)
        if right - left < 1e-13 or il >= ir:
            closed_lb = parent
            if left in self.h_cache and right in self.h_cache:
                closed_lb = max(
                    parent, min(self.h_cache[left][1], self.h_cache[right][1])
                )
            self.interval_lows.append(closed_lb)
            self.terminal_lows.append(closed_lb)
            self.intervals_closed += 1
            return
        ls, xl, yl = _bb_auxiliary(
            self.instance, self.budget, left, "left", left, right
        )
        rs, xr, yr = _bb_auxiliary(
            self.instance, self.budget, right, "right", left, right
        )
        if not (
            ls.optimal
            and rs.optimal
            and xl is not None
            and yl is not None
            and xr is not None
            and yr is not None
        ):
            self.serial += 1
            heapq.heappush(
                self.frontier,
                (parent, self.serial, left, right, self.events[(il + ir) // 2]),
            )
            return
        sl = float(self.c @ (xl - yl)) - _top(self.d * yl, self.instance.gamma)
        sr = float(self.c @ (xr - yr)) + _top(self.d * xr, self.instance.gamma)
        gap_l = (
            0.0
            if ls.objective is None or ls.objective_bound is None
            else max(0.0, float(ls.objective) - float(ls.objective_bound))
        )
        gap_r = (
            0.0
            if rs.objective is None or rs.objective_bound is None
            else max(0.0, float(rs.objective) - float(rs.objective_bound))
        )
        ilc = self.h_cache[left][1] - left * sl - gap_l
        irc = self.h_cache[right][1] - right * sr - gap_r
        points = [left, right]
        if abs(sl - sr) > 1e-12:
            crossing = (irc - ilc) / (sl - sr)
            if left < crossing < right:
                points.append(crossing)
        split = min(points, key=lambda q: max(ilc + sl * q, irc + sr * q))
        lower = max(parent, max(ilc + sl * split, irc + sr * split))
        self.interval_lows.append(float(lower))
        if lower >= self.incumbent - BB_TOL * max(1.0, abs(self.incumbent)):
            self.terminal_lows.append(float(lower))
            self.intervals_pruned += 1
            return
        if not left < split < right:
            split = self.events[(il + ir) // 2]
        self.serial += 1
        heapq.heappush(self.frontier, (float(lower), self.serial, left, right, split))

    def run(self) -> bool:
        self.h(0.0)
        self.h(0.5)
        try:
            start = _bb_alpha_start(self.instance, self.budget, self.update)
            self.h(start)
            points = sorted({0.0, start, 0.5})
        except TimeoutError:
            points = [0.0, 0.5]
        for left, right in zip(points[:-1], points[1:]):
            self.push(left, right, self.active_lower)
        while self.frontier:
            lower, _, left, right, split = heapq.heappop(self.frontier)
            if lower >= self.incumbent - BB_TOL * max(1.0, abs(self.incumbent)):
                self.terminal_lows.append(float(lower))
                self.intervals_pruned += 1
                continue
            self.active_lower = lower
            self.h(split)
            self.push(left, split, lower)
            self.push(split, right, lower)
        return True

    def proven_lower(self) -> float:
        nom = _nominal_lower_bound(self.instance)
        return max(nom, min(self.terminal_lows)) if self.terminal_lows else nom

    def interrupted_lower(self) -> float:
        values = [
            self.active_lower,
            *self.terminal_lows,
            *(item[0] for item in self.frontier),
        ]
        return (
            max(_nominal_lower_bound(self.instance), min([self.incumbent, *values]))
            if values
            else _nominal_lower_bound(self.instance)
        )


def solve_cgkp19_bb(
    instance: Instance, limit_seconds: float = 30.0, *, solver_threads: int = 1
) -> dict[str, Any]:
    _spec(instance)
    if solver_threads < 1:
        raise ValueError("solver_threads must be positive")
    if limit_seconds <= 0:
        raise ValueError("limit_seconds must be positive")
    started = time.perf_counter()
    record = _base(instance, "cgkp19_bb", limit_seconds, solver_threads)
    events = _alpha_events(instance)
    pair = nominal_pair(instance)
    # Initial nominal pair (x0, x0) has identical policies; its exact robust
    # cost is the O(n log n) single-policy classical robust value.
    initial_ub = float(
        sum(instance.c[i] for i in pair[0])
        + _top((instance.d[i] for i in pair[0]), instance.gamma)
    )
    bb = _SelectionBB(
        instance,
        _BBBudget(limit_seconds, solver_threads, started),
        events,
        initial_ub,
        pair,
    )
    complete = False
    try:
        complete = bb.run()
    except TimeoutError:
        complete = False
    status = "OPTIMAL_TOL" if complete and not bb.frontier else "TIME_LIMIT"
    raw_lower = bb.proven_lower() if status == "OPTIMAL_TOL" else bb.interrupted_lower()
    lower = min(bb.incumbent, raw_lower)
    # The interval certificate is in robust-cost space.  CPLEX's last native
    # bound is retained separately below because its objective can be an
    # auxiliary MILP objective and therefore is not an algorithmic lower bound
    # for the original problem.
    record.update(
        {
            "implementation": "cgkp19_bb_paper_algorithm1_cplex",
            "algorithm_status": status,
            "alpha_events": len(events),
            "candidate_checked": len(bb.h_cache),
            "candidate_pruned": bb.intervals_pruned,
            "candidate_closed": bb.intervals_closed,
            "candidate_enqueued": bb.serial,
            "candidate_unfinished": len(bb.frontier),
            "oracle_calls": bb.budget.calls,
            "mip_node_count": bb.budget.nodes,
            "upper_bound": bb.incumbent,
            "lower_bound": lower,
            "state": pair_to_dict(bb.pair),
            "trace": bb.trace,
            "status": status,
            "wall_seconds": time.perf_counter() - started,
            "solver_parameters": {}
            if bb.budget.last is None
            else bb.budget.last.settings,
            "native_status": (
                None if bb.budget.last is None else bb.budget.last.status_string
            ),
            "native_status_code": (
                None if bb.budget.last is None else bb.budget.last.status_code
            ),
            "native_solver_call_kind": bb.budget.last_kind,
            "native_objective_sense": (
                "minimize_h_alpha_or_auxiliary_bound"
                if bb.budget.last is not None
                else None
            ),
        }
    )
    if bb.budget.last is not None:
        record.update(
            {
                "last_native_status": bb.budget.last.status_string,
                "last_native_status_code": bb.budget.last.status_code,
                "native_incumbent_objective": bb.budget.last.objective,
                "last_native_objective_bound": bb.budget.last.objective_bound,
                "last_native_mip_gap": bb.budget.last.mip_gap,
                "native_objective_bound": bb.budget.last.objective_bound,
                "native_mip_gap": bb.budget.last.mip_gap,
            }
        )
    else:
        record.update(
            {
                "native_incumbent_objective": None,
                "native_objective_bound": None,
                "native_mip_gap": None,
            }
        )
    return record


def _robust_single_policy(instance: Instance, selected: frozenset[int]) -> Fraction:
    """Exact classical robust cost used for the EA initial UB."""
    best: Fraction | None = None
    for theta in {Fraction(0), *(Fraction(d) for d in instance.d)}:
        values = [
            Fraction(str(instance.c[i]))
            + max(Fraction(0), Fraction(instance.d[i]) - theta)
            for i in selected
        ]
        value = sum(values) + Fraction(str(instance.gamma)) * theta
        if best is None or value < best:
            best = value
    assert best is not None
    return best


def _ea_lb_single(
    instance: Instance, selected: frozenset[int], gamma: Fraction
) -> Fraction:
    return sum(Fraction(str(instance.c[i])) for i in selected) + _fraction_top(
        [Fraction(instance.d[i]) for i in selected], gamma
    )


def _fraction_top(values: list[Fraction], gamma: Fraction) -> Fraction:
    remaining = max(Fraction(0), gamma)
    out = Fraction(0)
    for value in sorted(values, reverse=True):
        if remaining <= 0:
            break
        weight = min(Fraction(1), remaining)
        out += weight * value
        remaining -= weight
    return out


def _ea_lb2(
    instance: Instance, x: frozenset[int], y: frozenset[int], gamma: Fraction
) -> Fraction:
    cx = sum(Fraction(str(instance.c[i])) for i in x)
    cy = sum(Fraction(str(instance.c[i])) for i in y)
    used: dict[int, Fraction] = {}
    remaining = gamma
    while remaining > 0:
        candidates = []
        for policy, cost in ((x, cx), (y, cy)):
            available = [
                (
                    Fraction(instance.d[i]),
                    i,
                    min(Fraction(1) - used.get(i, Fraction(0)), remaining),
                )
                for i in policy
                if used.get(i, Fraction(0)) < 1
            ]
            if available:
                candidates.append((cost, policy, max(available)))
        if not candidates:
            break
        _, policy, (deviation, index, capacity) = min(
            candidates, key=lambda item: item[0]
        )
        amount = min(remaining, capacity)
        used[index] = used.get(index, Fraction(0)) + amount
        if index in x:
            cx += amount * deviation
        if index in y:
            cy += amount * deviation
        remaining -= amount
    return min(cx, cy)


def _ea_adversary_cplex(
    instance: Instance,
    x: frozenset[int],
    y: frozenset[int],
    solver_threads: int,
    remaining: float,
) -> tuple[float, CplexResult]:
    """CGKP19 cost(x) subproblem (7), solved as its CPLEX LP."""
    n = instance.n
    matrix = np.zeros((3, n + 1), dtype=float)
    c = np.asarray(instance.c, dtype=float)
    d = np.asarray(instance.d, dtype=float)
    xx = np.asarray([1.0 if i in x else 0.0 for i in range(n)])
    yy = np.asarray([1.0 if i in y else 0.0 for i in range(n)])
    matrix[0, :n] = -d * xx
    matrix[0, -1] = 1.0
    matrix[1, :n] = -d * yy
    matrix[1, -1] = 1.0
    matrix[2, :n] = 1.0
    result = solve_lp(
        [0.0] * n + [-1.0],
        matrix,
        [-math.inf, -math.inf, -math.inf],
        [float(c @ xx), float(c @ yy), float(instance.gamma)],
        [0.0] * n + [-math.inf],
        [1.0] * n + [math.inf],
        threads=solver_threads,
        time_limit=remaining,
    )
    if not result.optimal or result.objective is None:
        raise TimeoutError("CGKP19-EA adversary LP not solved")
    return -float(result.objective), result


def _ea_nominal_lower_bound(instance: Instance) -> float:
    """Feasible-set independent nominal bound for an interrupted EA run."""
    if instance.problem_type == "selection":
        return float(sum(sorted(instance.c)[: instance.p]))
    if instance.problem_type == "unconstrained_binary":
        return float(sum(value for value in instance.c if value < 0.0))
    if instance.problem_type == "series_parallel_path":
        path = SeriesParallelPathSpec.initial_solution(instance)[0]
        return float(sum(instance.c[i] for i in path))
    if instance.problem_type == "min_knapsack":
        from .costs import knapsack_lp_lower_bound

        assert instance.weights is not None
        return float(
            knapsack_lp_lower_bound(instance.c, instance.weights, instance.capacity)
        )
    raise NotImplementedError(instance.problem_type)


def _ea_gamma_q(instance: Instance, requested_q: int) -> tuple[Fraction, int]:
    """Determine the resistance grid for the CGKP19 enumeration algorithm."""
    if requested_q < 1:
        raise ValueError("resistance_q must be positive")
    gamma = Fraction(str(instance.gamma))
    denominator = gamma.denominator
    q = requested_q * denominator // gcd(requested_q, denominator)
    if (q * gamma).denominator != 1:  # defensive; the formula above guarantees this
        raise ValueError("resistance_q does not make q*Gamma integral")
    return gamma, q


def _ea_resistance(
    instance: Instance, selected: frozenset[int], ub: Fraction, gamma: Fraction, q: int
) -> int:
    max_omega = int(q * gamma)
    if max_omega == 0:
        # With zero uncertainty the resistance partition has a single empty
        # class.  The EA tuple loops are empty by definition, while the
        # classical robust optimum already certifies the answer.
        return 0
    for omega in range(1, max_omega + 1):
        if _ea_lb_single(instance, selected, Fraction(omega, q)) >= ub:
            return omega
    # The paper's partition uses X_omega for omega in 1,...,q*Gamma and
    # assigns solutions whose resistance exceeds q*Gamma to the terminal
    # resistance class q*Gamma.  Returning q*Gamma+1 would silently remove
    # exactly the low-cost solutions that remain below UB even at the full
    # budget.
    return max_omega


def solve_cgkp19_ea(
    instance: Instance,
    limit_seconds: float = 30.0,
    *,
    solver_threads: int = 1,
    resistance_q: int = 1,
) -> dict[str, Any]:
    """CGKP19 sections 2.2/3 EA; independent of JOINT candidates/Oracles."""
    from .ea_support import solve_ea

    return solve_ea(instance, limit_seconds, solver_threads, resistance_q)


def solve_baseline(
    instance: Instance,
    method: str,
    limit_seconds: float = 30.0,
    *,
    solver_threads: int = 1,
    sg22_mode: str = "auto",
    sg22_max_solutions: int = 10_000,
    sg22_pool_size: int = 128,
    sg22_max_scenarios: int = 256,
) -> dict[str, Any]:
    if method == "do23":
        from .double_oracle import solve_double_oracle

        return solve_double_oracle(
            instance, limit_seconds, solver_threads=solver_threads
        )
    if method == "sg22":
        from .sg22 import solve_sg22

        return solve_sg22(
            instance,
            limit_seconds,
            solver_threads=solver_threads,
            mode=sg22_mode,
            max_solutions=sg22_max_solutions,
            pool_size=sg22_pool_size,
            max_scenarios=sg22_max_scenarios,
        )
    if method not in {"hkw_mip", "cgkp19_bb", "cgkp19_ea", "sg22"}:
        raise ValueError(f"unknown baseline {method!r}")
    if method == "hkw_mip":
        return solve_hkw_mip(instance, limit_seconds, solver_threads=solver_threads)
    if method == "cgkp19_bb":
        return solve_cgkp19_bb(instance, limit_seconds, solver_threads=solver_threads)
    if method == "cgkp19_ea":
        return solve_cgkp19_ea(instance, limit_seconds, solver_threads=solver_threads)
