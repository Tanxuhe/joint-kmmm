from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Any, Sequence

import numpy as np


@dataclass
class CplexResult:
    status_code: int
    status_string: str
    x: np.ndarray | None = None
    objective: float | None = None
    objective_bound: float | None = None
    mip_gap: float | None = None
    node_count: int | None = None
    settings: dict[str, Any] = field(default_factory=dict)
    dual_values: np.ndarray | None = None

    @property
    def optimal(self) -> bool:
        return self.status_code in {1, 101, 102}

    @property
    def budget_limited(self) -> bool:
        return self.status_code in {105, 106, 107, 108}


class SolverDeadlineExpired(TimeoutError):
    """No optimizer call was made; do not manufacture a native status code."""

    def __init__(self, settings: dict[str, Any]):
        super().__init__("global deadline exhausted during model construction")
        self.settings = settings


def _cplex():
    try:
        import cplex
    except ImportError as exc:
        raise RuntimeError(
            "IBM ILOG CPLEX is required for this solve. Install cplex==22.2.0.1 "
            "in the current Python environment. For large models, configure a "
            "licensed CPLEX runtime (see README.md)."
        ) from exc
    return cplex


def _lower_bounds(values: Sequence[float]) -> list[float]:
    return [(-1e20 if not math.isfinite(float(v)) else float(v)) for v in values]


def _upper_bounds(values: Sequence[float]) -> list[float]:
    return [(1e20 if not math.isfinite(float(v)) else float(v)) for v in values]


def _configure(
    model,
    *,
    threads: int,
    time_limit: float | None,
    mip_rel_gap: float,
    mip_abs_gap: float,
) -> dict[str, Any]:
    for name in (
        "set_log_stream",
        "set_results_stream",
        "set_warning_stream",
        "set_error_stream",
    ):
        getattr(model, name)(None)
    model.parameters.threads.set(int(threads))
    model.parameters.mip.tolerances.mipgap.set(float(mip_rel_gap))
    model.parameters.mip.tolerances.absmipgap.set(float(mip_abs_gap))
    model.parameters.simplex.tolerances.feasibility.set(1e-8)
    model.parameters.simplex.tolerances.optimality.set(1e-8)
    model.parameters.mip.tolerances.integrality.set(1e-8)
    if time_limit is not None and math.isfinite(time_limit):
        model.parameters.timelimit.set(max(0.0, float(time_limit)))
    return {
        "solver": "CPLEX",
        "threads": int(model.parameters.threads.get()),
        "timelimit": None if time_limit is None else float(time_limit),
        "mip.tolerances.mipgap": float(model.parameters.mip.tolerances.mipgap.get()),
        "mip.tolerances.absmipgap": float(
            model.parameters.mip.tolerances.absmipgap.get()
        ),
        "simplex.tolerances.feasibility": float(
            model.parameters.simplex.tolerances.feasibility.get()
        ),
        "simplex.tolerances.optimality": float(
            model.parameters.simplex.tolerances.optimality.get()
        ),
        "mip.tolerances.integrality": float(
            model.parameters.mip.tolerances.integrality.get()
        ),
        "source": "live CPLEX settings read before solve",
    }


def _collect(model, size: int, settings: dict[str, Any]) -> CplexResult:
    status_code = int(model.solution.get_status())
    try:
        status_string = str(model.solution.get_status_string())
    except Exception:  # pragma: no cover
        status_string = f"CPLEX status {status_code}"
    result = CplexResult(status_code, status_string, settings=settings)
    # CPLEX exposes the dual/best bound and node count even when no incumbent
    # has been found (for example, a time-limited root relaxation).  Collect
    # those native diagnostics before checking primal feasibility so a baseline
    # record never loses ObjBound or MIP-gap information merely because its
    # incumbent is absent.
    try:
        result.objective_bound = float(model.solution.MIP.get_best_objective())
    except Exception:
        result.objective_bound = None
    try:
        result.mip_gap = float(model.solution.MIP.get_mip_relative_gap())
    except Exception:
        result.mip_gap = None
    try:
        result.node_count = int(model.solution.MIP.get_num_nodes())
    except Exception:
        result.node_count = None
    try:
        primal_feasible = bool(model.solution.is_primal_feasible())
    except Exception:
        primal_feasible = False
    if not primal_feasible:
        return result
    try:
        result.x = np.asarray(model.solution.get_values(), dtype=float)
    except Exception:
        result.x = None
    try:
        result.objective = float(model.solution.get_objective_value())
    except Exception:
        result.objective = None
    try:
        result.dual_values = np.asarray(model.solution.get_dual_values(), dtype=float)
        if result.optimal:
            result.objective_bound = result.objective
    except Exception:
        pass
    return result


def solve_milp(
    objective: Sequence[float],
    integrality: Sequence[int],
    lower: Sequence[float],
    upper: Sequence[float],
    matrix: np.ndarray,
    row_lower: Sequence[float],
    row_upper: Sequence[float],
    *,
    threads: int = 1,
    time_limit: float | None = None,
    mip_rel_gap: float = 1e-8,
    mip_abs_gap: float = 1e-8,
    deadline: float | None = None,
    mip_start: dict[int, float] | None = None,
) -> CplexResult:
    begin = time.perf_counter()
    cplex = _cplex()
    model = cplex.Cplex()
    try:
        return _solve_dense(
            model,
            objective,
            integrality,
            lower,
            upper,
            matrix,
            row_lower,
            row_upper,
            threads=threads,
            time_limit=time_limit,
            mip_rel_gap=mip_rel_gap,
            mip_abs_gap=mip_abs_gap,
            deadline=deadline,
            mip_start=mip_start,
            begin=begin,
        )
    finally:
        model.end()


def _solve_dense(
    model,
    objective,
    integrality,
    lower,
    upper,
    matrix,
    row_lower,
    row_upper,
    *,
    threads,
    time_limit,
    mip_rel_gap,
    mip_abs_gap,
    deadline,
    mip_start,
    begin,
):
    settings = _configure(
        model,
        threads=threads,
        time_limit=time_limit,
        mip_rel_gap=mip_rel_gap,
        mip_abs_gap=mip_abs_gap,
    )
    types = [
        model.variables.type.binary
        if int(v) == 1
        else model.variables.type.integer
        if int(v)
        else model.variables.type.continuous
        for v in integrality
    ]
    model.variables.add(
        obj=[float(v) for v in objective],
        lb=_lower_bounds(lower),
        ub=_upper_bounds(upper),
        types=types,
    )
    # Passing all-continuous types can leave CPLEX in MILP problem type. Force
    # an LP so its row multipliers are available as fixed-policy certificates.
    if not any(integrality):
        model.set_problem_type(model.problem_type.LP)
    dense = np.atleast_2d(np.asarray(matrix, dtype=float))
    rows, senses, rhs = [], [], []
    for i in range(dense.shape[0]):
        if deadline is not None and i % 64 == 0 and time.perf_counter() >= deadline:
            settings.update(
                optimizer_started=False, model_build_seconds=time.perf_counter() - begin
            )
            raise SolverDeadlineExpired(settings)
        coeff = dense[i]
        indices = [int(j) for j in np.flatnonzero(coeff)]
        values = [float(coeff[j]) for j in indices]
        lo, hi = float(row_lower[i]), float(row_upper[i])
        if lo == hi:
            rows.append([indices, values])
            senses.append("E")
            rhs.append(lo)
        else:
            if math.isfinite(hi):
                rows.append([indices, values])
                senses.append("L")
                rhs.append(hi)
            if math.isfinite(lo):
                rows.append([indices, values])
                senses.append("G")
                rhs.append(lo)
    if rows:
        model.linear_constraints.add(lin_expr=rows, senses=senses, rhs=rhs)
    if mip_start and any(integrality):
        model.MIP_starts.add(
            [list(mip_start), list(mip_start.values())],
            model.MIP_starts.effort_level.auto,
        )
    settings["mip_start_supplied"] = bool(mip_start)
    settings["model_build_seconds"] = time.perf_counter() - begin
    if deadline is not None:
        # Wall time, recomputed after native model construction and warm start.
        model.parameters.clocktype.set(2)
        left = deadline - time.perf_counter()
        settings.update(remaining_at_solve=left, clocktype=2, optimizer_started=False)
        if left <= 0:
            raise SolverDeadlineExpired(settings)
        actual = left if time_limit is None else min(left, time_limit)
        model.parameters.timelimit.set(actual)
        settings["timelimit"] = float(model.parameters.timelimit.get())
    settings["optimizer_started"] = True
    solve_begin = time.perf_counter()
    model.solve()
    solve_end = time.perf_counter()
    settings.update(
        optimizer_seconds=solve_end - solve_begin,
        solve_returned_at=solve_end,
        returned_after_deadline=deadline is not None and solve_end > deadline,
    )
    return _collect(model, len(objective), settings)


def solve_lp(
    objective: Sequence[float],
    matrix: np.ndarray,
    row_lower: Sequence[float],
    row_upper: Sequence[float],
    lower: Sequence[float],
    upper: Sequence[float],
    *,
    threads: int = 1,
    time_limit: float | None = None,
    deadline: float | None = None,
) -> CplexResult:
    zeros = [0] * len(objective)
    return solve_milp(
        objective,
        zeros,
        lower,
        upper,
        matrix,
        row_lower,
        row_upper,
        threads=threads,
        time_limit=time_limit,
        mip_rel_gap=0.0,
        mip_abs_gap=0.0,
        deadline=deadline,
    )


def solve_sparse_milp(
    objective: Sequence[float],
    integrality: Sequence[int],
    lower: Sequence[float],
    upper: Sequence[float],
    rows: Sequence[tuple[dict[int, float], float, float]],
    *,
    threads: int = 1,
    time_limit: float | None = None,
    mip_rel_gap: float = 1e-8,
    mip_abs_gap: float = 1e-8,
    deadline: float | None = None,
    mip_start: dict[int, float] | None = None,
) -> CplexResult:
    """Sparse equivalent of solve_milp with wall-clock deadline support."""
    begin = time.perf_counter()
    cplex = _cplex()
    model = cplex.Cplex()
    try:
        settings = _configure(
            model,
            threads=threads,
            time_limit=time_limit,
            mip_rel_gap=mip_rel_gap,
            mip_abs_gap=mip_abs_gap,
        )
        types = [
            model.variables.type.binary
            if int(value) == 1
            else model.variables.type.integer
            if int(value)
            else model.variables.type.continuous
            for value in integrality
        ]
        model.variables.add(
            obj=[float(value) for value in objective],
            lb=_lower_bounds(lower),
            ub=_upper_bounds(upper),
            types=types,
        )
        has_integer = any(integrality)
        if not has_integer:
            model.set_problem_type(model.problem_type.LP)
        expressions, senses, rhs = [], [], []
        for idx, (coefficients, lo, hi) in enumerate(rows):
            if (
                deadline is not None
                and (idx & 255) == 0
                and time.perf_counter() >= deadline
            ):
                settings.update(
                    optimizer_started=False,
                    model_build_seconds=time.perf_counter() - begin,
                )
                raise SolverDeadlineExpired(settings)
            expression = [
                list(coefficients),
                [float(value) for value in coefficients.values()],
            ]
            if lo == hi:
                expressions.append(expression)
                senses.append("E")
                rhs.append(float(lo))
            else:
                if math.isfinite(hi):
                    expressions.append(expression)
                    senses.append("L")
                    rhs.append(float(hi))
                if math.isfinite(lo):
                    expressions.append(expression)
                    senses.append("G")
                    rhs.append(float(lo))
        if expressions:
            model.linear_constraints.add(lin_expr=expressions, senses=senses, rhs=rhs)
        if mip_start and has_integer:
            model.MIP_starts.add(
                [list(mip_start), list(mip_start.values())],
                model.MIP_starts.effort_level.auto,
            )
        settings["mip_start_supplied"] = bool(mip_start)
        settings["model_build_seconds"] = time.perf_counter() - begin
        if deadline is not None:
            model.parameters.clocktype.set(2)
            left = deadline - time.perf_counter()
            settings.update(
                remaining_at_solve=left, clocktype=2, optimizer_started=False
            )
            if left <= 0:
                raise SolverDeadlineExpired(settings)
            actual = left if time_limit is None else min(left, time_limit)
            model.parameters.timelimit.set(actual)
            settings["timelimit"] = float(model.parameters.timelimit.get())
        settings["optimizer_started"] = True
        solve_begin = time.perf_counter()
        model.solve()
        solve_end = time.perf_counter()
        settings.update(
            optimizer_seconds=solve_end - solve_begin,
            solve_returned_at=solve_end,
            returned_after_deadline=deadline is not None and solve_end > deadline,
        )
        result = _collect(model, len(objective), settings)
        if not has_integer and result.optimal:
            result.objective_bound = result.objective
        return result
    finally:
        model.end()
