import json
from pathlib import Path

import pytest
from test_exact_arithmetic import tiny_instance

from joint_kmmm.experiment import (
    _TaskLock,
    atomic_json,
    environment_fingerprint,
    execute_prepared,
    prepare_task,
    run_manifest,
    run_task,
)


def source(tmp_path):
    path = tmp_path / "instance.json"
    atomic_json(path, tiny_instance("selection", 2).to_dict())
    return path


def prepared(path, **changes):
    return prepare_task(
        {
            "instance": str(path),
            "algorithm": "joint_par",
            "limit_seconds": 10,
            **changes,
        },
        {},
    )


def test_task_keys_cover_code_model_domain_pruning_resources_and_gamma_dedup(tmp_path):
    path = source(tmp_path)
    original = prepared(path)
    for changes in (
        {"gamma": 1},
        {"pruning": "none"},
        {"schedule": "batch", "workers": 2},
        {"limit_seconds": 11},
        {"replicate": 1},
    ):
        assert prepared(path, **changes)["task_id"] != original["task_id"]
    code_variant = prepare_task(
        {"instance": str(path), "algorithm": "joint_par", "limit_seconds": 10},
        {},
        code="other",
    )
    assert code_variant["task_id"] != original["task_id"]
    curve = prepared(path, kind="curve", pruning="interval")
    data = json.loads(path.read_text())
    data["Gamma"] = 3
    data["id"] = "alias"
    atomic_json(path, data)
    assert (
        prepared(path, kind="curve", pruning="interval")["task_id"] == curve["task_id"]
    )
    assert prepared(path)["task_id"] != original["task_id"]
    data["c"][0] += 1
    atomic_json(path, data)
    assert (
        prepared(path, kind="curve", pruning="interval")["task_id"] != curve["task_id"]
    )


@pytest.mark.parametrize("limit", [0, 10])
def test_normal_timeout_and_optimum_are_reused_without_extra_budget(tmp_path, limit):
    task = prepared(source(tmp_path), limit_seconds=limit)
    first = run_task(task, tmp_path / "results")
    assert first["status"] == ("TIME_LIMIT" if limit == 0 else "OPTIMAL_TOL"), first
    second = run_task(
        task, tmp_path / "results", retry_failed=True, retry_interrupted=True
    )
    assert second["action"] == "REUSED"
    assert second["attempt"] == first["attempt"] == 1


def test_interrupted_attempt_requires_explicit_retry_and_preserves_history(tmp_path):
    task = prepared(source(tmp_path))
    directory = tmp_path / "results" / "tasks" / task["task_id"]
    meta = {
        "task_id": task["task_id"],
        "identity": task["identity"],
        "attempt": 1,
        "attempt_nonce": "old",
        "status": "RUNNING",
        "worker_pid": None,
        "worker_created": None,
        "result_file": "attempt_0001.result.json",
    }
    atomic_json(directory / "attempt_0001.meta.json", meta)
    assert run_task(task, tmp_path / "results")["action"] == "NEEDS_EXPLICIT_RETRY"
    result = run_task(task, tmp_path / "results", retry_interrupted=True)
    assert result["status"] == "OPTIMAL_TOL" and result["attempt"] == 2
    old = json.loads((directory / "attempt_0001.meta.json").read_text())
    assert old["status"] == "INTERRUPTED"
    assert old["history"][-1]["to"] == "INTERRUPTED"
    assert (
        json.loads(
            Path(result["result_file"]).with_name("attempt_0002.meta.json").read_text()
        )["retry_of"]
        == 1
    )


def test_tampered_result_is_not_reused_and_retry_keeps_old_attempt(tmp_path):
    task = prepared(source(tmp_path))
    first = run_task(task, tmp_path / "results")
    path = Path(first["result_file"])
    original = path.read_text()
    data = json.loads(original)
    data["result"]["upper_bound"] = -999
    atomic_json(path, data)
    assert run_task(task, tmp_path / "results")["action"] == "NEEDS_EXPLICIT_RETRY"
    second = run_task(task, tmp_path / "results", retry_failed=True)
    assert second["attempt"] == 2 and second["status"] == "OPTIMAL_TOL"
    assert path.read_text() != original  # corrupted evidence retained, not overwritten.


def test_manifest_supports_disabled_do_and_curve_dry_run(tmp_path):
    path = source(tmp_path)
    manifest = {
        "schema_version": "experiment-plan-2",
        "enabled_algorithms": ["joint_par", "cg21"],
        "tasks": [
            {
                "instance": str(path),
                "algorithm": "joint_par",
                "kind": "curve",
                "pruning": "interval",
            },
            {"instance": str(path), "algorithm": "cg21"},
            {"instance": str(path), "algorithm": "do23", "enabled": False},
        ],
    }
    plan = tmp_path / "plan.json"
    atomic_json(plan, manifest)
    rows = run_manifest(plan, tmp_path / "results", dry_run=True)
    assert len(rows) == 2 and all(row["action"] == "PLANNED" for row in rows)
    assert not (tmp_path / "results" / "tasks").exists()
    manifest["tasks"][-1]["enabled"] = True
    atomic_json(plan, manifest)
    with pytest.raises(ValueError):
        run_manifest(plan, tmp_path / "results2", dry_run=True)


def test_os_lock_prevents_duplicate_controller(tmp_path):
    first, second = _TaskLock(tmp_path / "lock"), _TaskLock(tmp_path / "lock")
    assert first.acquire()
    try:
        assert not second.acquire()
    finally:
        first.release()
    assert second.acquire()
    second.release()


def test_real_failed_attempt_requires_explicit_retry(tmp_path):
    path = source(tmp_path)
    task = prepare_task(
        {"instance": str(path), "algorithm": "joint_par"},
        {},
        code="deliberate_mismatch",
    )
    first = run_task(task, tmp_path / "results")
    assert first["status"] == "FAILED"
    assert run_task(task, tmp_path / "results")["action"] == "NEEDS_EXPLICIT_RETRY"
    second = run_task(task, tmp_path / "results", retry_failed=True)
    assert second["status"] == "FAILED" and second["attempt"] == 2


def test_snapshot_mismatch_and_resource_environment_change(tmp_path):
    path = source(tmp_path)
    task = prepared(path)
    task["instance"]["c"][0] += 1
    with pytest.raises(ValueError):
        execute_prepared(task)
    changed = environment_fingerprint()
    changed["priority"] += 1
    variant = prepare_task(
        {"instance": str(path), "algorithm": "joint_par", "limit_seconds": 10},
        {},
        environment=changed,
    )
    assert variant["task_id"] != prepared(path)["task_id"]


def test_whole_manifest_is_preflighted_before_execution(tmp_path):
    path = source(tmp_path)
    plan = tmp_path / "plan.json"
    atomic_json(
        plan,
        {
            "schema_version": "experiment-plan-2",
            "tasks": [
                {"instance": str(path), "algorithm": "joint_par"},
                {"instance": str(path), "algorithm": "do23"},
            ],
        },
    )
    with pytest.raises(ValueError):
        run_manifest(plan, tmp_path / "results")
    assert not (tmp_path / "results" / "tasks").exists()


def test_complete_small_manifest_parallel_execution_and_resume(tmp_path):
    path = source(tmp_path)
    tasks = [
        {
            "instance": str(path),
            "algorithm": algorithm,
            "kind": kind,
            "pruning": pruning,
            "schedule": schedule,
        }
        for algorithm, kind, pruning, schedule in [
            ("joint_par", "point", "point", "batch"),
            ("joint_par", "point", "none", "async"),
            ("joint_par", "point", "interval", "batch"),
            ("cg21", "point", "none", "batch"),
            ("joint_par", "curve", "interval", "batch"),
            ("joint_par", "curve", "interval", "async"),
            ("cg21", "curve", "none", "async"),
        ]
    ]
    tasks.append({"instance": str(path), "algorithm": "cg21", "limit_seconds": 0})
    tasks.append({"instance": str(path), "algorithm": "do23", "enabled": False})
    plan = tmp_path / "plan.json"
    atomic_json(
        plan,
        {
            "schema_version": "experiment-plan-2",
            "enabled_algorithms": ["joint_par", "cg21"],
            "defaults": {
                "schedule": "batch",
                "workers": 2,
                "batch_size": 4,
                "async_window": 4,
                "limit_seconds": 60,
            },
            "tasks": tasks,
        },
    )
    out = tmp_path / "results"
    first = run_manifest(plan, out)
    assert len(first) == 8 and all(row["action"] == "EXECUTED" for row in first)
    assert first[-1]["status"] == "TIME_LIMIT"
    assert all(row["status"] in {"OPTIMAL_TOL", "OPTIMAL_EXACT"} for row in first[:-1])
    from joint_kmmm.curve import evaluate_curve

    values = []
    for row in first[:-1]:
        record = json.loads(Path(row["result_file"]).read_text())["result"]
        assert record["peak_rss_bytes"] > 0
        assert (
            record["oracle_submitted"]
            == record["oracle_completed"]
            + record["oracle_failed"]
            + record["oracle_unfinished"]
        )
        values.append(
            float(evaluate_curve(record, 0.5))
            if record["task_kind"] == "curve"
            else record["upper_bound"]
        )
    assert max(values) - min(values) < 1e-10
    second = run_manifest(plan, out, retry_failed=True, retry_interrupted=True)
    assert all(row["action"] == "REUSED" and row["attempt"] == 1 for row in second)
    assert (out / "latest_summary.csv").exists()


def test_watchdog_timeout_is_terminal_and_not_silently_extended(tmp_path):
    task = prepared(source(tmp_path), limit_seconds=0, hard_timeout_grace_seconds=0.01)
    first = run_task(task, tmp_path / "results")
    assert first["status"] == "TIME_LIMIT"
    second = run_task(
        task, tmp_path / "results", retry_failed=True, retry_interrupted=True
    )
    assert second["action"] == "REUSED" and second["attempt"] == 1


def test_controller_interruption_stops_the_manifest(monkeypatch, tmp_path):
    import joint_kmmm.experiment as module

    path = source(tmp_path)
    plan = tmp_path / "plan.json"
    atomic_json(
        plan,
        {
            "schema_version": "experiment-plan-2",
            "tasks": [
                {"instance": str(path), "algorithm": "joint_par"},
                {"instance": str(path), "algorithm": "cg21"},
            ],
        },
    )
    calls = []

    def interrupted(task, *args, **kwargs):
        calls.append(task["task_id"])
        return {
            "task_id": task["task_id"],
            "action": "EXECUTED",
            "status": "INTERRUPTED",
        }

    monkeypatch.setattr(module, "run_task", interrupted)
    assert len(module.run_manifest(plan, tmp_path / "results")) == 1
    assert len(calls) == 1


@pytest.mark.parametrize(
    "changes",
    [
        {"workers": 1.5},
        {"batch_size": False},
        {"gamma_max": 4},
        {"kind": "curve", "gamma": 1},
    ],
)
def test_conflicting_or_nonintegral_task_parameters_are_rejected(tmp_path, changes):
    with pytest.raises(ValueError):
        prepared(source(tmp_path), **changes)


def test_sg22_mode_and_caps_affect_task_identity_and_validation(tmp_path):
    path = source(tmp_path)
    t_ex = prepare_task(
        {
            "instance": str(path),
            "algorithm": "sg22",
            "sg22_mode": "exact",
            "sg22_max_solutions": 50_000,
            "limit_seconds": 10,
        },
        {},
    )
    t_h = prepare_task(
        {
            "instance": str(path),
            "algorithm": "sg22",
            "sg22_mode": "heuristic",
            "sg22_pool_size": 200,
            "limit_seconds": 10,
        },
        {},
    )
    t_cap = prepare_task(
        {
            "instance": str(path),
            "algorithm": "sg22",
            "sg22_mode": "exact",
            "sg22_max_solutions": 20_000,
            "limit_seconds": 10,
        },
        {},
    )
    assert len({t_ex["task_id"], t_h["task_id"], t_cap["task_id"]}) == 3
    assert t_ex["identity"]["resources"]["sg22_mode"] == "exact"
    assert t_ex["identity"]["resources"]["sg22_max_solutions"] == 50_000
    assert t_h["identity"]["resources"]["sg22_mode"] == "heuristic"
    assert t_h["identity"]["resources"]["sg22_pool_size"] == 200

    # Invalid sg22 parameters or per-task sg22_* on a non-sg22 task are rejected.
    with pytest.raises(ValueError):
        prepare_task(
            {"instance": str(path), "algorithm": "sg22", "sg22_mode": "invalid"}, {}
        )
    with pytest.raises(ValueError):
        prepare_task(
            {"instance": str(path), "algorithm": "sg22", "sg22_pool_size": 1}, {}
        )
    with pytest.raises(ValueError):
        prepare_task(
            {"instance": str(path), "algorithm": "joint_par", "sg22_mode": "exact"}, {}
        )

    # Shared defaults with sg22_* do not leak into or break non-sg22 task identities.
    j_plain = prepare_task({"instance": str(path), "algorithm": "joint_par"}, {})
    j_with_defaults = prepare_task(
        {"instance": str(path), "algorithm": "joint_par"},
        {"sg22_mode": "exact", "sg22_max_solutions": 50_000},
    )
    assert j_plain["task_id"] == j_with_defaults["task_id"]
    assert "sg22_mode" not in j_with_defaults["identity"]["resources"]


def test_all_seven_algorithms_and_curve_manifest_schema_on_min_knapsack(tmp_path):
    pytest.importorskip("cplex")
    from joint_kmmm.curve import evaluate_curve
    from joint_kmmm.generators import generate_instance

    inst_path = tmp_path / "kp_small.json"
    atomic_json(
        inst_path, generate_instance("min_knapsack", "iid", 10, 1, gamma_value=3.0)
    )
    plan = tmp_path / "plan_all7.json"
    manifest = {
        "schema_version": "experiment-plan-2",
        "enabled_algorithms": [
            "joint_par",
            "cg21",
            "hkw_mip",
            "cgkp19_bb",
            "cgkp19_ea",
            "sg22",
            "do23",
        ],
        "defaults": {"limit_seconds": 30, "sg22_max_solutions": 50_000},
        "tasks": [
            {
                "label": "joint",
                "instance": str(inst_path),
                "algorithm": "joint_par",
                "pruning": "float",
            },
            {
                "label": "joint_curve",
                "instance": str(inst_path),
                "algorithm": "joint_par",
                "kind": "curve",
                "pruning": "float",
            },
            {"label": "cg21", "instance": str(inst_path), "algorithm": "cg21"},
            {
                "label": "hkw15",
                "instance": str(inst_path),
                "algorithm": "hkw_mip",
                "solver_threads": 1,
            },
            {
                "label": "bb",
                "instance": str(inst_path),
                "algorithm": "cgkp19_bb",
                "solver_threads": 1,
            },
            {
                "label": "ea",
                "instance": str(inst_path),
                "algorithm": "cgkp19_ea",
                "solver_threads": 1,
            },
            {
                "label": "aps22_ex",
                "instance": str(inst_path),
                "algorithm": "sg22",
                "sg22_mode": "exact",
                "solver_threads": 1,
            },
            {
                "label": "aps22_h",
                "instance": str(inst_path),
                "algorithm": "sg22",
                "sg22_mode": "heuristic",
                "sg22_pool_size": 64,
                "solver_threads": 1,
            },
            {
                "label": "gsgd23",
                "instance": str(inst_path),
                "algorithm": "do23",
                "solver_threads": 1,
            },
        ],
    }
    atomic_json(plan, manifest)
    out = tmp_path / "out_all7"
    rows = run_manifest(plan, out)
    by_label = {row["label"]: row for row in rows}
    assert len(rows) == 9
    assert by_label["aps22_ex"]["requested_mode"] == "exact"
    assert by_label["aps22_ex"]["execution_mode"] == "exact"
    assert by_label["aps22_h"]["requested_mode"] == "heuristic"
    assert by_label["aps22_h"]["execution_mode"] == "heuristic"
    assert by_label["aps22_h"]["status"] == "HEURISTIC"

    exact_labels = ("joint", "cg21", "hkw15", "bb", "ea", "aps22_ex", "gsgd23")
    opt_vals = []
    for lbl in exact_labels:
        row = by_label[lbl]
        assert row["status"] in {"OPTIMAL_TOL", "OPTIMAL_EXACT"}, (lbl, row["status"])
        assert row["instance_id"] == "knapsack_iid_n10_seed1"
        assert row["problem_type"] == "min_knapsack"
        assert row["wall_seconds"] >= 0 and row["runner_peak_rss_bytes"] > 0
        opt_vals.append(row["upper_bound"])
    curve_rec = json.loads(Path(by_label["joint_curve"]["result_file"]).read_text())[
        "result"
    ]
    assert by_label["joint_curve"]["curve_complete"] is True
    assert by_label["joint_curve"]["segment_count"] >= 1
    assert by_label["joint_curve"]["policy_switches"] is not None
    opt_vals.append(float(evaluate_curve(curve_rec, 3)))
    assert max(opt_vals) - min(opt_vals) < 1e-6
    assert by_label["aps22_h"]["upper_bound"] >= min(opt_vals) - 1e-6
    # Verify regression invariants:
    # (1) BB lower_bound never exceeds exact optimum of its returned policy.
    from joint_kmmm.model import Instance
    from joint_kmmm.robust import robust_value

    kp_inst = Instance.load(inst_path)
    bb_rec = json.loads(Path(by_label["bb"]["result_file"]).read_text())["result"]
    bb_pair = (frozenset(bb_rec["state"]["x"]), frozenset(bb_rec["state"]["y"]))
    bb_exact = float(robust_value(kp_inst, bb_pair))
    assert bb_rec["lower_bound"] <= bb_exact + 1e-12
    assert bb_rec["upper_bound"] >= bb_exact - 1e-12
    assert bb_rec["upper_bound"] - bb_exact <= 1e-5 * max(1.0, abs(bb_exact))
    # (2) Min-Knapsack CPLEX-backed oracles do not over-claim exact symbolic certificates.
    cg21_rec = json.loads(Path(by_label["cg21"]["result_file"]).read_text())["result"]
    assert cg21_rec["symbolic_certificate"] is False
    assert curve_rec["exact_certificate"] is False
    # (3) Summary rows include cryptographic instance fingerprint for collision-free grouping.
    assert by_label["joint"]["input_file_sha256"] == by_label["bb"]["input_file_sha256"]


def test_min_knapsack_cg21_curve_reports_tolerance_status_and_bb_lb_valid(tmp_path):
    pytest.importorskip("cplex")
    from joint_kmmm.baselines import solve_cgkp19_bb
    from joint_kmmm.curve import solve_curve
    from joint_kmmm.generators import generate_instance
    from joint_kmmm.model import Instance
    from joint_kmmm.robust import robust_value

    rec = generate_instance("min_knapsack", "iid", 12, 1, gamma_value=3.0)
    inst = Instance.from_dict(rec)
    bb = solve_cgkp19_bb(inst, limit_seconds=15.0)
    assert bb["status"] == "OPTIMAL_TOL"
    pair = (frozenset(bb["state"]["x"]), frozenset(bb["state"]["y"]))
    exact = float(robust_value(inst, pair))
    assert bb["lower_bound"] <= exact + 1e-12
    assert bb["upper_bound"] >= exact - 1e-12
    assert bb["upper_bound"] - exact <= 1e-5 * max(1.0, abs(exact))

    c_res = solve_curve(inst, "cg21", pruning="none", limit_seconds=15.0)
    assert c_res["status"] == "OPTIMAL_TOL"
    assert c_res["exact_certificate"] is False
    assert c_res["curve_accuracy"] == "numerical_tolerance"


def test_generator_ids_distinguish_controlled_q_and_dmax():
    from joint_kmmm.generators import generate_instance

    a = generate_instance("selection", "iid", 40, 1, d_max=100)
    b = generate_instance("selection", "iid", 40, 1, d_max=1000, controlled_q=10)
    c = generate_instance("selection", "iid", 40, 1, d_max=1000, controlled_q=20)
    assert a["id"] == "selection_iid_n40_seed1"
    assert b["id"] == "selection_iid_n40_dmax1000_q10_seed1"
    assert c["id"] == "selection_iid_n40_dmax1000_q20_seed1"
    assert len({a["id"], b["id"], c["id"]}) == 3


def test_watchdog_timeout_preserves_static_metadata_in_summary_row(tmp_path):
    path = source(tmp_path)
    task = prepare_task(
        {
            "instance": str(path),
            "algorithm": "sg22",
            "sg22_mode": "exact",
            "solver_threads": 2,
            "limit_seconds": 0.001,
            "hard_timeout_grace_seconds": 0.01,
        },
        {},
    )
    row = run_task(task, tmp_path / "wd_out")
    assert row["status"] == "TIME_LIMIT"
    assert row["method"] == "sg22"
    assert row["task_kind"] == "point"
    assert row["instance_id"] is not None
    assert row["problem_type"] == "selection"
    assert row["solver_threads"] == 2
    assert row["requested_mode"] == "exact"
    assert row["gamma"] is not None
    assert row["upper_bound"] is None
    assert row["lower_bound"] is None
    assert row["input_file_sha256"] == task["input_file_sha256"]
