import time
from fractions import Fraction as Q

import pytest
from test_exact_arithmetic import tiny_instance

from joint_kmmm.candidates import Candidate
from joint_kmmm.curve import evaluate_curve, solve_curve
from joint_kmmm.execution import run_candidates
from joint_kmmm.pruning import BudgetDomain, DominancePruner, dominates
from joint_kmmm.solve import solve
from joint_kmmm.telemetry import PeakMemory


def check_counts(record):
    assert record["candidate_count"] == (
        record["candidate_pruned"]
        + record["oracle_submitted"]
        + record["candidate_not_submitted"]
    )
    assert record["oracle_submitted"] == (
        record["oracle_completed"]
        + record["oracle_failed"]
        + record["oracle_unfinished"]
    )
    assert (
        record["candidate_unfinished"]
        == record["candidate_not_submitted"] + record["oracle_unfinished"]
    )
    assert record["oracle_calls"] == record["oracle_submitted"]
    assert record["peak_rss_bytes"] > 0
    for name in (
        "candidate_generation_seconds",
        "lower_bound_seconds",
        "oracle_seconds",
        "wall_seconds",
        "pool_shutdown_seconds",
        "oracle_wait_seconds",
    ):
        assert record[name] >= 0


@pytest.mark.parametrize("schedule", ["batch", "async"])
@pytest.mark.parametrize("algorithm", ["joint_par", "cg21"])
@pytest.mark.parametrize(
    "kind", ["selection", "unconstrained_binary", "series_parallel_path"]
)
def test_parallel_curves_exact_and_accounted(kind, algorithm, schedule):
    instance = tiny_instance(kind, 2)
    reference = solve_curve(instance, algorithm)
    parallel = solve_curve(
        instance,
        algorithm,
        pruning="interval" if algorithm == "joint_par" else "none",
        schedule=schedule,
        workers=2,
        batch_size=4,
        async_window=4,
        prune_batch_size=2,
    )
    assert parallel["status"] == "OPTIMAL_EXACT", parallel
    check_counts(parallel)
    points = {
        Q(value) for curve in (reference, parallel) for value in curve["breakpoints"]
    }
    points |= {(a + b) / 2 for a, b in zip(sorted(points), sorted(points)[1:])}
    for point in points:
        assert evaluate_curve(parallel, point) == evaluate_curve(reference, point)
    assert len(parallel["worker_pids"]) == 2
    assert set(parallel["worker_exit_codes"]) == set(parallel["worker_pids"])
    assert all(code is not None for code in parallel["worker_exit_codes"].values())


@pytest.mark.parametrize("schedule", ["serial", "batch", "async"])
def test_point_modes_and_singleton_curve(schedule):
    instance = tiny_instance("selection", 2)
    records = [
        solve(
            instance,
            "joint_par",
            schedule,
            workers=2 if schedule != "serial" else 1,
            batch_size=4,
            async_window=4,
            pruning=mode,
        )
        for mode in ("none", "point", "interval")
    ]
    for record in records:
        assert record["status"] == "OPTIMAL_TOL", record
        check_counts(record)
    assert records[0]["bound_calls"] == 0
    assert records[0]["candidate_pruned"] == 0
    assert records[1]["pruning_comparison"] == "float > incumbent + 1e-12"
    assert len({record["exact_incumbent_parameter_value"] for record in records}) == 1
    curve = solve_curve(
        instance,
        gamma_min=instance.gamma,
        gamma_max=instance.gamma,
        pruning="interval",
        schedule=schedule,
        workers=2 if schedule != "serial" else 1,
        batch_size=4,
        async_window=4,
    )
    assert evaluate_curve(curve, instance.gamma) == Q(
        records[0]["exact_incumbent_parameter_value"]
    )


def test_interval_must_check_internal_knots_and_legacy_margin():
    envelope = [(Q(0), Q(1), Q(0), Q(2)), (Q(1), Q(2), Q(2), Q(0))]
    # Endpoints dominate, but the lower line is below the envelope at Gamma=1.
    assert not dominates(Q(1, 2), Q(1), envelope)
    point = [(5.0, 5.0, 12.0, 0.0)]
    assert dominates(3.0, 2.0, point, strict=True, margin=1e-12)
    assert not dominates(2.0, 2.0, point, strict=True, margin=1e-12)
    assert dominates(2.0, 2.0, point)
    assert BudgetDomain(Q(5), Q(5)).is_point


def test_cg21_never_calls_joint_bound(monkeypatch):
    import joint_kmmm.oracles as module

    def forbidden(*args):
        raise AssertionError("JOINT bound called by CG21")

    monkeypatch.setattr(module, "coordination_lower_bound", forbidden)
    monkeypatch.setattr(module, "exact_coordination_lower_bound", forbidden)
    instance = tiny_instance("selection", 2)
    assert solve(instance, "cg21")["status"] == "OPTIMAL_TOL"
    assert solve_curve(instance, "cg21")["status"] == "OPTIMAL_EXACT"


@pytest.mark.parametrize("schedule", ["serial", "batch", "async"])
def test_deadline_does_not_claim_completion(schedule):
    record = solve_curve(
        tiny_instance("selection", 2),
        limit_seconds=0,
        schedule=schedule,
        workers=2,
        batch_size=4,
        pruning="interval",
    )
    assert record["status"] == "TIME_LIMIT"
    assert not record["curve_complete"]
    check_counts(record)


def test_worker_failures_and_late_returns_are_not_certified():
    instance = tiny_instance("selection", 2)
    for schedule in ("serial", "batch", "async"):
        memory = PeakMemory().start()
        begin = time.perf_counter()
        try:
            stats = run_candidates(
                instance,
                [Candidate(Q(2), Q(0), "invalid")],
                schedule=schedule,
                workers=2,
                batch_size=2,
                window=2,
                started=begin,
                deadline=begin + 10,
                prune=lambda candidate: False,
                accept=lambda candidate, payload: None,
                memory=memory,
            )
        finally:
            memory.finish()
        assert stats["reason"] == "FAILED"
        assert stats["statuses"] == ["failed"]
        assert all(code is not None for code in stats["worker_exit_codes"].values())


def sleeping_worker(instance_data, tasks, results):
    import os

    while True:
        task = tasks.get()
        if task is None:
            return
        results.put({"event": "started", "index": task[0], "pid": os.getpid()})
        time.sleep(5)


def test_parallel_timeout_cleans_only_owned_process_handles(monkeypatch):
    import joint_kmmm.execution as module

    monkeypatch.setattr(module, "_worker_loop", sleeping_worker)
    result = solve_curve(
        tiny_instance("selection", 2),
        schedule="async",
        workers=2,
        async_window=4,
        limit_seconds=5,
    )
    assert result["status"] == "TIME_LIMIT" and not result["curve_complete"]
    check_counts(result)
    assert result["oracle_submitted"] > 0 and result["oracle_unfinished"] > 0
    assert all(code is not None for code in result["worker_exit_codes"].values())
    assert set(result["terminated_owned_worker_pids"]) <= set(result["worker_pids"])


def test_serial_late_result_does_not_update_incumbent(monkeypatch):
    from types import SimpleNamespace

    import joint_kmmm.execution as module

    ticks = [100.0]
    monkeypatch.setattr(module, "time", SimpleNamespace(perf_counter=lambda: ticks[0]))

    def late(*args):
        ticks[0] = 102.0
        return {"ok": True, "oracle_seconds": 0.04}

    monkeypatch.setattr(module, "oracle_payload", late)
    memory = PeakMemory().start()
    begin = 100.0
    try:
        stats = run_candidates(
            tiny_instance("selection", 2),
            [Candidate(Q(0), Q(0), "test")],
            schedule="serial",
            workers=1,
            batch_size=1,
            window=1,
            started=begin,
            deadline=begin + 1,
            prune=lambda candidate: False,
            accept=lambda *args: pytest.fail("late result accepted"),
            memory=memory,
        )
    finally:
        memory.finish()
    assert stats["reason"] == "TIME_LIMIT" and stats["late_results"] == 1
    assert stats["statuses"] == ["submitted"]


def test_incomplete_upper_domain_cannot_prune():
    with pytest.raises(ValueError):
        DominancePruner(
            tiny_instance("selection", 2), BudgetDomain(Q(0), Q(2)), "point", lambda: []
        )
    pruner = DominancePruner(
        tiny_instance("selection", 2),
        BudgetDomain(Q(0), Q(2)),
        "interval",
        lambda: [(Q(0), Q(1), Q(3), Q(0))],
    )
    with pytest.raises(ArithmeticError):
        pruner(Candidate(Q(0), Q(0), "test"))


def test_late_dominance_certificate_is_not_counted_as_accepted_pruning():
    candidates = [Candidate(Q(0), Q(0), "test")]
    pruner = DominancePruner(
        tiny_instance("selection", 2), BudgetDomain(Q(0), Q(0)), "interval", lambda: []
    )
    pruner.certificates = [
        {"alpha": "0", "theta": "0", "lower_bound": "0", "minimum_margin": "0"}
    ]
    assert pruner.accepted_certificates(candidates, ["not_submitted"]) == []
    assert len(pruner.accepted_certificates(candidates, ["pruned"])) == 1
