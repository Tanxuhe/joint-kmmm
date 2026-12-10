"""Robustness-budget envelopes for k=2, with exact or numerical pruning.

The input semantics are the canonical loaded instance (see exact_costs.py).
An active segment stores one optimal policy pair, not all tied optima.
CG21 uses its own parameter generator and never the JOINT interval filter.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from fractions import Fraction
from typing import Any

from .candidates import (
    Candidate,
    cg21_candidates,
    joint_candidates,
    order_joint_candidates,
)
from .exact_costs import rational
from .execution import run_candidates
from .fast_screening import (
    ActiveLowerEnvelope,
    ConcaveDominancePruner,
    build_v1_warm_start,
)
from .model import Instance, PolicyPair, pair_to_dict
from .pruning import BudgetDomain, DominancePruner, dominates, pruning_arithmetic
from .telemetry import PeakMemory, metrics_record, valid_resources


@dataclass(frozen=True)
class CurveLine:
    candidate: Candidate
    intercept: Fraction
    pair: PolicyPair

    @property
    def slope(self) -> Fraction:
        return self.candidate.theta

    def value(self, gamma: Fraction) -> Fraction:
        return self.intercept + self.slope * gamma


def lower_envelope(
    lines: list[CurveLine], gamma_min: Fraction, gamma_max: Fraction
) -> list[tuple[Fraction, Fraction, CurveLine]]:
    """O(N log N) arithmetic operations; all comparisons/intersections exact."""
    if gamma_min > gamma_max:
        raise ValueError("reversed Gamma interval")
    if not lines:
        return []
    if gamma_min == gamma_max:
        line = min(
            lines,
            key=lambda line: (line.value(gamma_min), line.slope, line.candidate.alpha),
        )
        return [(gamma_min, gamma_max, line)]
    by_slope: dict[Fraction, CurveLine] = {}
    for line in lines:
        old = by_slope.get(line.slope)
        if old is None or (line.intercept, line.candidate.alpha) < (
            old.intercept,
            old.candidate.alpha,
        ):
            by_slope[line.slope] = line
    hull: list[CurveLine] = []
    starts: list[Fraction | None] = []  # None means minus infinity.
    for line in sorted(by_slope.values(), key=lambda line: line.slope, reverse=True):
        crossing = None
        while hull:
            crossing = (line.intercept - hull[-1].intercept) / (
                hull[-1].slope - line.slope
            )
            if len(hull) == 1 or crossing > starts[-1]:
                break
            hull.pop()
            starts.pop()
        if not hull:
            crossing = None
        hull.append(line)
        starts.append(crossing)
    result = []
    for index, line in enumerate(hull):
        left = gamma_min if starts[index] is None else max(gamma_min, starts[index])
        right = (
            gamma_max if index + 1 == len(hull) else min(gamma_max, starts[index + 1])
        )
        if left < right:
            result.append((left, right, line))
    return result


def _dominates_known_envelope(
    lower: Fraction,
    slope: Fraction,
    envelope: list[tuple[Fraction, Fraction, CurveLine]],
) -> bool:
    return dominates(
        lower, slope, [(a, b, line.intercept, line.slope) for a, b, line in envelope]
    )


def _segments_json(envelope):
    return [
        {
            "gamma_start": str(left),
            "gamma_end": str(right),
            "intercept": str(line.intercept),
            "slope": str(line.slope),
            "alpha": str(line.candidate.alpha),
            "theta": str(line.slope),
            "state": pair_to_dict(line.pair),
        }
        for left, right, line in envelope
    ]


def _policy_intervals(envelope):
    groups, intervals = {}, []
    for left, right, line in envelope:
        key = tuple(sorted(tuple(sorted(policy)) for policy in line.pair))
        group = groups.setdefault(key, f"P{len(groups) + 1}")
        if (
            intervals
            and intervals[-1]["group_id"] == group
            and intervals[-1]["gamma_end"] == str(left)
        ):
            intervals[-1]["gamma_end"] = str(right)
        else:
            intervals.append(
                {
                    "gamma_start": str(left),
                    "gamma_end": str(right),
                    "group_id": group,
                    "state": {"x": list(key[0]), "y": list(key[1])},
                }
            )
    switches = [
        {
            "gamma": right["gamma_start"],
            "from_group": left["group_id"],
            "to_group": right["group_id"],
        }
        for left, right in zip(intervals, intervals[1:])
    ]
    return intervals, switches


def solve_curve(
    instance: Instance,
    algorithm: str = "joint_par",
    *,
    gamma_min=0,
    gamma_max=None,
    pruning: str | None = None,
    limit_seconds: float = 60.0,
    prune_batch_size: int = 32,
    schedule: str = "serial",
    workers: int = 1,
    batch_size: int = 32,
    async_window: int | None = None,
    memory_sample_interval: float = 0.02,
) -> dict[str, Any]:
    """Compute the full budget-response curve with Algorithm 2 or the sequential baseline."""
    if algorithm not in {"joint_par", "cg21", "cg21_screen"}:
        raise ValueError("curve algorithms are joint_par, cg21, and cg21_screen")
    default_pruning = "none" if algorithm == "cg21" else "float"
    pruning = default_pruning if pruning is None else pruning
    arithmetic = pruning_arithmetic(pruning)
    if pruning == "point" or (algorithm == "cg21" and arithmetic != "none"):
        raise ValueError(
            "curve pruning is none/float/exact (legacy interval means exact); CG21 uses none"
        )
    lo = rational(gamma_min)
    hi = rational(instance.r if gamma_max is None else gamma_max)
    domain = BudgetDomain(lo, hi)
    if async_window is None:
        if (
            algorithm in {"joint_par", "cg21_screen"}
            and arithmetic == "float"
            and instance.problem_type == "min_knapsack"
            and schedule == "async"
        ):
            window = workers
        else:
            window = max(2 * workers, 32)
    else:
        window = async_window
    valid_resources(schedule, workers, batch_size, window, limit_seconds)
    if prune_batch_size < 1:
        raise ValueError("prune_batch_size must be positive")
    started = time.perf_counter()
    deadline = started + limit_seconds
    memory = PeakMemory(memory_sample_interval).start()
    use_fast_concave = (
        algorithm in {"joint_par", "cg21_screen"} and arithmetic == "float"
    )
    v1_warmstart_calls = 0
    v1_warmstart_seconds = 0.0
    cutoff_pruned_calls = 0
    envelope_rebuilds = 0
    try:
        begin = time.perf_counter()
        if algorithm == "joint_par":
            candidates = order_joint_candidates(joint_candidates(instance))
            cand_source = "joint"
        elif algorithm == "cg21_screen":
            candidates = order_joint_candidates(cg21_candidates(instance))
            cand_source = "cg21"
        else:
            candidates = cg21_candidates(instance)
            cand_source = "cg21"
        generation_seconds = time.perf_counter() - begin
        active_env = ActiveLowerEnvelope(lo, hi)

        if use_fast_concave:
            (
                v1_lines,
                _exact_nom,
                nom_lb_exact,
                nom_lb_float,
                v1_warmstart_seconds,
                v1_timed_out,
            ) = build_v1_warm_start(instance, cand_source, deadline)
            v1_warmstart_calls = len(v1_lines)
            if v1_lines:
                active_env.initialize(v1_lines)
            v1_thetas = {line.candidate.theta for line in v1_lines}
            scan_candidates = [
                c for c in candidates if not (c.alpha == 0 and c.theta in v1_thetas)
            ]

            def get_env_state():
                segs = active_env.current_segments(prune_batch_size)
                return active_env.version, segs

            pruner = ConcaveDominancePruner(
                instance,
                domain,
                "float",
                get_env_state,
                nominal_lower_exact=nom_lb_exact,
                nominal_lower_float=nom_lb_float,
            )

            def accept(candidate, payload):
                nonlocal cutoff_pruned_calls
                if payload.get("cutoff_pruned"):
                    cutoff_pruned_calls += 1
                    return
                if payload["exact_value"] is None:
                    raise ArithmeticError("curve requires exact coordination values")
                pair = tuple(frozenset(payload["state"][key]) for key in ("x", "y"))
                active_env.add_line(
                    CurveLine(candidate, Fraction(payload["exact_value"]), pair)
                )

            cutoff_fn = (
                pruner.interval_cutoff
                if instance.problem_type == "min_knapsack"
                else None
            )

            if v1_timed_out:
                n_rem = len(candidates) - v1_warmstart_calls
                stats = {
                    "statuses": ["completed"] * v1_warmstart_calls
                    + ["not_submitted"] * n_rem,
                    "started": set(range(v1_warmstart_calls)),
                    "returned": v1_warmstart_calls,
                    "late_results": 0,
                    "oracle_seconds": v1_warmstart_seconds,
                    "wait_seconds": 0.0,
                    "startup_seconds": 0.0,
                    "shutdown_seconds": 0.0,
                    "worker_pids": [],
                    "terminated_worker_pids": [],
                    "warnings": [],
                    "worker_exit_codes": {},
                    "reason": "TIME_LIMIT",
                    "implementation": None,
                    "computation_seconds": time.perf_counter() - started,
                }
            else:
                tail = run_candidates(
                    instance,
                    scan_candidates,
                    schedule=schedule,
                    workers=workers if schedule != "serial" else 1,
                    batch_size=batch_size,
                    window=window,
                    started=started,
                    deadline=deadline,
                    prune=pruner,
                    accept=accept,
                    memory=memory,
                    cutoff_fn=cutoff_fn,
                )
                stats = {
                    "statuses": ["completed"] * v1_warmstart_calls + tail["statuses"],
                    "started": set(range(v1_warmstart_calls))
                    | {v1_warmstart_calls + j for j in tail["started"]},
                    "returned": v1_warmstart_calls + tail["returned"],
                    "late_results": tail["late_results"],
                    "oracle_seconds": v1_warmstart_seconds + tail["oracle_seconds"],
                    "wait_seconds": tail["wait_seconds"],
                    "startup_seconds": tail["startup_seconds"],
                    "shutdown_seconds": tail["shutdown_seconds"],
                    "worker_pids": tail["worker_pids"],
                    "terminated_worker_pids": tail["terminated_worker_pids"],
                    "warnings": tail["warnings"],
                    "worker_exit_codes": tail["worker_exit_codes"],
                    "reason": tail["reason"],
                    "implementation": tail["implementation"],
                    "computation_seconds": tail["computation_seconds"],
                }
            envelope = active_env.finalize()
            maintenance_seconds = active_env.maintenance_seconds
            envelope_rebuilds = active_env.rebuild_count
            certificates = []
            serialization_seconds = 0.0
        else:
            known_segments = []

            def upper_segments():
                nonlocal known_segments
                prev_v = active_env.version
                segs = active_env.current_segments(prune_batch_size)
                if active_env.version != prev_v or (segs and not known_segments):
                    known_segments = [
                        (a, b, line.intercept, line.slope) for a, b, line in segs
                    ]
                return known_segments

            pruner = DominancePruner(instance, domain, pruning, upper_segments)

            def accept(candidate, payload):
                if payload["exact_value"] is None:
                    raise ArithmeticError("curve requires exact coordination values")
                pair = tuple(frozenset(payload["state"][key]) for key in ("x", "y"))
                active_env.add_line(
                    CurveLine(candidate, Fraction(payload["exact_value"]), pair)
                )

            stats = run_candidates(
                instance,
                candidates,
                schedule=schedule,
                workers=workers if schedule != "serial" else 1,
                batch_size=batch_size,
                window=window,
                started=started,
                deadline=deadline,
                prune=pruner,
                accept=accept,
                memory=memory,
            )
            envelope = active_env.finalize()
            maintenance_seconds = active_env.maintenance_seconds
            envelope_rebuilds = active_env.rebuild_count
            begin = time.perf_counter()
            certificates = pruner.accepted_certificates(candidates, stats["statuses"])
            serialization_seconds = time.perf_counter() - begin

        complete = stats["reason"] == "complete"
        knots = sorted({point for a, b, _ in envelope for point in (a, b)})
        policy_intervals, policy_switches = _policy_intervals(envelope)
    finally:
        memory_record = memory.finish()
    wall = time.perf_counter() - started
    metrics = metrics_record(
        stats,
        len(candidates),
        generation_seconds,
        v1_warmstart_seconds,
        pruner.bound_seconds,
        pruner.check_seconds,
        maintenance_seconds,
        memory_record,
        wall,
    )
    oracle_exact = instance.problem_type != "min_knapsack"
    certified_exact = complete and arithmetic != "float" and oracle_exact
    result = {
        "schema_version": "curve-2.1",
        "method": algorithm,
        "task_kind": "curve",
        "instance_id": instance.id,
        "problem_type": instance.problem_type,
        "k": 2,
        "schedule": schedule,
        "workers": workers if schedule != "serial" else 1,
        "requested_workers": workers,
        "algorithm_workers": workers if schedule != "serial" else 1,
        "worker_native_threads": 1,
        "batch_size": batch_size,
        "async_window": window,
        "status": ("OPTIMAL_EXACT" if certified_exact else "OPTIMAL_TOL")
        if complete
        else stats["reason"],
        "exact_certificate": certified_exact,
        "curve_complete": complete,
        "generation_complete": True,
        "pruning_arithmetic": arithmetic,
        "pruning_domain": "singleton" if domain.is_point else "interval",
        "pruning_margin": 1e-12 if arithmetic == "float" else 0,
        "curve_accuracy": "exact_arithmetic"
        if certified_exact
        else "numerical_tolerance",
        "input_semantics": "Fraction(str(loaded nominal coefficient)); integer deviations",
        "gamma_min": str(lo),
        "gamma_max": str(hi),
        "pruning": pruning,
        "prune_batch_size": prune_batch_size,
        "limit_seconds": float(limit_seconds),
        "upper_initialization": (
            "exact V1(Gamma) boundary warm start"
            if use_fast_concave
            else "nonempty solved-candidate envelope required before pruning"
        ),
        "upper_update_policy": "incremental active-hull envelope rebuilt after prune_batch_size accepted values",
        "v1_warmstart_calls": v1_warmstart_calls,
        "v1_warmstart_seconds": v1_warmstart_seconds,
        "k2_oracle_calls": max(0, metrics["oracle_submitted"] - v1_warmstart_calls),
        "cutoff_pruned_calls": cutoff_pruned_calls,
        "envelope_rebuilds": envelope_rebuilds,
        "bound_calls": pruner.bound_calls,
        "pruning_certificates": certificates,
        "pruning_serialization_seconds": serialization_seconds,
        "segment_count": len(envelope),
        "breakpoints": [str(point) for point in knots],
        "internal_breakpoints": [str(point) for point in knots[1:-1]],
        "segments": _segments_json(envelope),
        "policy_intervals": policy_intervals,
        "policy_switches": policy_switches,
        "policy_switch_semantics": "chosen representatives modulo policy permutation; uniqueness is not claimed",
        "segment_semantics": (
            "numerically pruned or solver-tolerance envelope representatives; global exactness is not certified"
            if not certified_exact
            else "if complete, one optimal representative per segment; not all tied optima"
        ),
        "partial_curve_semantics": None
        if complete
        else "upper-bound curve: lower envelope of solved lines",
        "warnings": stats["warnings"],
        **metrics,
    }
    if algorithm in {"joint_par", "cg21_screen"}:
        result.update(pruner.screening_metrics())
    result["wall_seconds"] = result["total_seconds"] = time.perf_counter() - started
    return result


def evaluate_curve(
    record: dict[str, Any], gamma, *, allow_partial: bool = False
) -> Fraction:
    """Evaluate stored rational segments; floating pruning is not a global exact certificate."""
    if not record["curve_complete"] and not allow_partial:
        raise ValueError("an unfinished candidate scan is not a complete optimal curve")
    value = rational(gamma)
    if not rational(record["gamma_min"]) <= value <= rational(record["gamma_max"]):
        raise ValueError("Gamma outside stored interval")
    for segment in record["segments"]:
        if rational(segment["gamma_start"]) <= value <= rational(segment["gamma_end"]):
            return rational(segment["intercept"]) + value * rational(segment["slope"])
    raise ValueError("no evaluated segment at this Gamma")
