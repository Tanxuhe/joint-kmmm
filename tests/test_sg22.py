from __future__ import annotations

from itertools import product
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]

from joint_kmmm.baselines import _enumerate_policies
from joint_kmmm.model import Instance
from joint_kmmm.robust import robust_value
from joint_kmmm.sg22 import solve_sg22


def _truth(instance: Instance) -> float:
    policies = list(_enumerate_policies(instance))
    return float(
        min(robust_value(instance, (x, y)) for x, y in product(policies, repeat=2))
    )


@pytest.mark.parametrize(
    "path",
    [
        "smoke_selection.json",
        "smoke_free.json",
        "smoke_series_parallel.json",
    ],
)
def test_sg22_exact_matches_policy_pair_truth(path):
    pytest.importorskip("cplex")
    instance = Instance.load(ROOT / "data" / path)
    result = solve_sg22(instance, 30, solver_threads=1, mode="exact")
    assert result["status"] == "OPTIMAL_TOL"
    assert result["execution_mode"] == "exact"
    assert result["exact_certificate"] is True
    assert result["upper_bound"] == pytest.approx(_truth(instance), abs=1e-6)
    assert result["lower_bound"] == pytest.approx(result["upper_bound"], abs=1e-6)


def test_sg22_auto_falls_back_without_claiming_exactness():
    pytest.importorskip("cplex")
    instance = Instance.load(ROOT / "data" / "smoke_selection.json")
    result = solve_sg22(
        instance,
        30,
        solver_threads=1,
        mode="auto",
        max_solutions=1,
        pool_size=8,
    )
    assert result["execution_mode"] == "heuristic"
    assert result["exact_certificate"] is False
    assert result["fallback_reason"] == "exact_policy_cap_exceeded"
    assert result["upper_bound"] >= _truth(instance) - 1e-6


def test_sg22_explicit_exact_reports_resource_limit():
    pytest.importorskip("cplex")
    instance = Instance.load(ROOT / "data" / "smoke_selection.json")
    result = solve_sg22(instance, 30, solver_threads=1, mode="exact", max_solutions=1)
    assert result["status"] == "RESOURCE_LIMIT"
    assert result["exact_certificate"] is False
    assert result["execution_mode"] == "exact"
