from __future__ import annotations

import time
from fractions import Fraction

from .candidates import cg21_candidates, joint_candidates
from .exact_costs import lower_float, rational, upper_float
from .execution import oracle_payload, run_candidates
from .fast_screening import (
    ConcaveDominancePruner,
    apply_theta_cap,
    order_candidates,
    solve_single_policy_nominal_bound,
)
from .model import Instance, pair_to_dict
from .pruning import BudgetDomain, DominancePruner, pruning_arithmetic
from .robust import nominal_pair, top_budget
from .telemetry import PeakMemory, metrics_record, valid_resources


def solve(
    instance: Instance,
    algorithm: str,
    schedule: str = "serial",
    limit_seconds: float = 30.0,
    workers: int = 1,
    batch_size: int = 32,
    async_window: int | None = None,
    *,
    pruning: str | None = None,
    memory_sample_interval: float = 0.02,
    candidate_order: str = "spine",
    order_seed: int = 0,
    theta_cap: bool = False,
) -> dict:
    """Solve a fixed budget with Algorithm 1 or the CG21 sequential decomposition."""
    if algorithm not in {"joint_par", "cg21", "cg21_screen"}:
        raise ValueError(f"unknown outer algorithm {algorithm!r}")
    default_mode = "none" if algorithm == "cg21" else "float"
    mode = default_mode if pruning is None else pruning
    if mode == "tier1":
        arithmetic = "float"
    else:
        arithmetic = pruning_arithmetic(mode)
    if algorithm == "cg21" and arithmetic != "none":
        raise ValueError("CG21 cannot use JOINT pruning")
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
    gamma = rational(instance.gamma)
    domain = BudgetDomain(gamma, gamma)
    started = time.perf_counter()
    memory = PeakMemory(memory_sample_interval).start()
    raw_candidate_count = 0
    try:
        begin = time.perf_counter()
        if algorithm == "joint_par":
            raw_cands = joint_candidates(instance)
            raw_candidate_count = len(raw_cands)
            if theta_cap:
                raw_cands = apply_theta_cap(instance, raw_cands, gamma)
            candidates = order_candidates(
                raw_cands, order=candidate_order, seed=order_seed
            )
        elif algorithm == "cg21_screen":
            raw_cands = cg21_candidates(instance)
            raw_candidate_count = len(raw_cands)
            if theta_cap:
                raw_cands = apply_theta_cap(instance, raw_cands, gamma)
            candidates = order_candidates(
                raw_cands, order=candidate_order, seed=order_seed
            )
        else:
            candidates = cg21_candidates(instance)
            raw_candidate_count = len(candidates)
        generation_seconds = time.perf_counter() - begin
        begin = time.perf_counter()
        pair = nominal_pair(instance)
        nominal = sum(rational(instance.c[i]) for i in pair[0])
        incumbent = nominal + top_budget(
            (Fraction(instance.d[i]) for i in pair[0]), gamma
        )
        nom_lb_exact: Fraction | None = nominal
        nom_lb_float: float = lower_float(nominal)
        if (
            algorithm in {"joint_par", "cg21_screen"}
            and arithmetic == "float"
            and instance.problem_type == "min_knapsack"
        ):
            _en, nom_lb_exact, nom_lb_float = solve_single_policy_nominal_bound(
                instance
            )
        initialization_seconds = time.perf_counter() - begin
        trace, accepted = [], 0
        all_exact = True

        upper_value, upper_cache, upper_ver = None, [], 0

        def upper_segments():
            nonlocal upper_value, upper_cache, upper_ver
            if upper_value != incumbent:
                upper_value = incumbent
                upper_ver += 1
                upper_cache = (
                    [(gamma, gamma, upper_float(incumbent), 0.0)]
                    if arithmetic == "float"
                    else [(gamma, gamma, incumbent, Fraction(0))]
                )
            return upper_cache

        def upper_state_exact():
            nonlocal upper_value, upper_cache, upper_ver
            if upper_value != incumbent:
                upper_value = incumbent
                upper_ver += 1
                upper_cache = [(gamma, gamma, incumbent, Fraction(0))]
            return upper_ver, upper_cache

        if algorithm in {"joint_par", "cg21_screen"} and arithmetic == "float":
            pruner = ConcaveDominancePruner(
                instance,
                domain,
                "tier1" if mode == "tier1" else "float",
                upper_state_exact,
                nominal_lower_exact=nom_lb_exact,
                nominal_lower_float=nom_lb_float,
            )
        else:
            pruner = DominancePruner(instance, domain, mode, upper_segments)

        def accept(candidate, payload):
            nonlocal incumbent, pair, accepted, all_exact
            if payload.get("cutoff_pruned"):
                accepted += 1
                return
            exact = payload["exact_value"]
            if exact is None:
                all_exact = False
                value = rational(payload["value"]) + gamma * candidate.theta
            else:
                value = Fraction(exact) + gamma * candidate.theta
            accepted += 1
            if value < incumbent:
                incumbent = value
                pair = tuple(frozenset(payload["state"][key]) for key in ("x", "y"))
                trace.append(
                    {
                        "completed": accepted,
                        "seconds": time.perf_counter() - started,
                        "upper_bound": upper_float(incumbent),
                    }
                )

        cutoff_fn = None
        if (
            algorithm in {"joint_par", "cg21_screen"}
            and arithmetic == "float"
            and instance.problem_type == "min_knapsack"
        ):

            def cutoff_fn(candidate):
                margin = max(1e-5, 1e-7 * abs(float(incumbent)))
                return upper_float(incumbent - gamma * candidate.theta) + margin

        deadline = started + limit_seconds
        if (
            algorithm in {"joint_par", "cg21_screen"}
            and schedule == "async"
            and cutoff_fn is not None
        ):
            warm_statuses: list[str] = []
            warm_started: set[int] = set()
            warm_returned = 0
            warm_late = 0
            warm_oracle_s = 0.0
            warm_warnings: list[str] = []
            warm_reason = "complete"
            warm_impl = None
            warmed = 0
            idx = 0
            while idx < len(candidates) and warmed < 32 and warm_reason == "complete":
                if time.perf_counter() >= deadline:
                    warm_reason = "TIME_LIMIT"
                    break
                cand = candidates[idx]
                pruned = pruner(cand)
                if time.perf_counter() >= deadline:
                    warm_reason = "TIME_LIMIT"
                    break
                if pruned:
                    warm_statuses.append("pruned")
                    idx += 1
                    continue
                if time.perf_counter() >= deadline:
                    warm_reason = "TIME_LIMIT"
                    break
                warm_started.add(idx)
                cutoff = cutoff_fn(cand)
                payload = oracle_payload(instance, cand.alpha, cand.theta, cutoff)
                warm_returned += 1
                warm_oracle_s += payload.get("oracle_seconds", 0.0)
                if time.perf_counter() >= deadline:
                    warm_late += 1
                    warm_statuses.append("submitted")
                    warm_reason = "TIME_LIMIT"
                    idx += 1
                    break
                if not payload["ok"]:
                    warm_statuses.append("failed")
                    warm_warnings.append(f"candidate {idx}: {payload['error']}")
                    warm_reason = "FAILED"
                    idx += 1
                    break
                try:
                    accept(cand, payload)
                except Exception as exc:
                    warm_statuses.append("failed")
                    warm_warnings.append(f"candidate {idx} result rejected: {exc!r}")
                    warm_reason = "FAILED"
                    idx += 1
                    break
                warm_statuses.append("completed")
                warm_impl = payload["implementation"]
                warmed += 1
                idx += 1

            if warm_reason == "complete" and idx < len(candidates):
                tail = run_candidates(
                    instance,
                    candidates[idx:],
                    schedule=schedule,
                    workers=workers,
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
                    "statuses": warm_statuses + tail["statuses"],
                    "started": warm_started | {idx + j for j in tail["started"]},
                    "returned": warm_returned + tail["returned"],
                    "late_results": warm_late + tail["late_results"],
                    "oracle_seconds": warm_oracle_s + tail["oracle_seconds"],
                    "wait_seconds": tail["wait_seconds"],
                    "startup_seconds": tail["startup_seconds"],
                    "shutdown_seconds": tail["shutdown_seconds"],
                    "worker_pids": tail["worker_pids"],
                    "terminated_worker_pids": tail["terminated_worker_pids"],
                    "warnings": warm_warnings + tail["warnings"],
                    "worker_exit_codes": tail["worker_exit_codes"],
                    "reason": tail["reason"],
                    "implementation": tail["implementation"] or warm_impl,
                    "computation_seconds": tail["computation_seconds"],
                }
            else:
                remaining = ["not_submitted"] * (len(candidates) - len(warm_statuses))
                stats = {
                    "statuses": warm_statuses + remaining,
                    "started": warm_started,
                    "returned": warm_returned,
                    "late_results": warm_late,
                    "oracle_seconds": warm_oracle_s,
                    "wait_seconds": 0.0,
                    "startup_seconds": 0.0,
                    "shutdown_seconds": 0.0,
                    "worker_pids": [],
                    "terminated_worker_pids": [],
                    "warnings": warm_warnings,
                    "worker_exit_codes": {},
                    "reason": warm_reason,
                    "implementation": warm_impl,
                    "computation_seconds": time.perf_counter() - started,
                }
        else:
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
                cutoff_fn=cutoff_fn,
            )
        complete = stats["reason"] == "complete"
        status = "OPTIMAL_TOL" if complete else stats["reason"]
        begin = time.perf_counter()
        certificates = pruner.accepted_certificates(candidates, stats["statuses"])
        serialization_seconds = time.perf_counter() - begin
    finally:
        memory_record = memory.finish()
    wall = time.perf_counter() - started
    metrics = metrics_record(
        stats,
        len(candidates),
        generation_seconds,
        initialization_seconds,
        pruner.bound_seconds,
        pruner.check_seconds,
        0.0,
        memory_record,
        wall,
    )
    oracle_exact = instance.problem_type != "min_knapsack"
    result = {
        "schema_version": "point-2.1",
        "method": algorithm,
        "task_kind": "point",
        "instance_id": instance.id,
        "problem_type": instance.problem_type,
        "n": instance.n,
        "p": instance.p,
        "gamma": instance.gamma,
        "schedule": schedule,
        "workers": workers if schedule != "serial" else 1,
        "requested_workers": workers,
        "worker_native_threads": 1,
        "upper_initialization": "robust value of repeated nominal policy at Gamma0",
        "upper_update_policy": "after every accepted improving result",
        "batch_size": batch_size,
        "async_window": window,
        "pruning": mode,
        "pruning_arithmetic": arithmetic,
        "pruning_domain": "singleton",
        "pruning_margin": 1e-12 if arithmetic == "float" else 0,
        "pruning_comparison": (
            "float > incumbent + 1e-12"
            if arithmetic == "float"
            else "exact >= on the singleton budget domain"
            if arithmetic == "exact"
            else "disabled"
        ),
        "limit_seconds": float(limit_seconds),
        "generation_complete": True,
        "status": status,
        "certificate": "complete_candidate_scan" if complete else None,
        "symbolic_certificate": complete
        and arithmetic != "float"
        and all_exact
        and oracle_exact,
        "upper_bound": upper_float(incumbent),
        "lower_bound": lower_float(incumbent) if complete else lower_float(nominal),
        "exact_incumbent_parameter_value": str(incumbent),
        "state": pair_to_dict(pair),
        "trace": trace,
        "warnings": stats["warnings"],
        "bound_calls": pruner.bound_calls,
        "pruning_certificates": certificates,
        "pruning_serialization_seconds": serialization_seconds,
        "oracle_implementation": stats["implementation"],
        **metrics,
    }
    if algorithm in {"joint_par", "cg21_screen"}:
        result.update(pruner.screening_metrics())
        result["raw_candidate_count"] = raw_candidate_count
        result["candidate_order"] = candidate_order
        result["theta_cap"] = bool(theta_cap)
    result["wall_seconds"] = result["total_seconds"] = time.perf_counter() - started
    return result
