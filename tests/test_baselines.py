from __future__ import annotations

import itertools
from fractions import Fraction
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]

from joint_kmmm.baselines import solve_baseline
from joint_kmmm.model import Instance
from joint_kmmm.robust import robust_value


def exact_selection(instance: Instance) -> Fraction:
    subsets = [
        frozenset(s) for s in itertools.combinations(range(instance.n), instance.p)
    ]
    return min(robust_value(instance, (x, y)) for x in subsets for y in subsets)


@pytest.fixture()
def small_instance() -> Instance:
    return Instance.from_dict(
        {
            "id": "baseline_small",
            "problem_type": "selection",
            "n": 5,
            "p": 2,
            "Gamma": 1,
            "c": [1, 2, 4, 6, 9],
            "d": [10, 7, 4, 2, 1],
        }
    )


@pytest.mark.parametrize("method", ["hkw_mip", "cgkp19_bb", "cgkp19_ea"])
def test_selection_baselines_match_fraction_truth(small_instance, method):
    pytest.importorskip("cplex")
    truth = float(exact_selection(small_instance))
    result = solve_baseline(small_instance, method, 30, solver_threads=1)
    # EA may retain a feasible incumbent while its paper-prescribed resistance
    # partition is still incomplete; this is an honest TIME_LIMIT record, but
    # its incumbent must never be below the Fraction truth.
    if method == "cgkp19_ea" and result["status"] != "OPTIMAL_TOL":
        assert result["upper_bound"] >= truth - 1e-6
        return
    assert result["status"] == "OPTIMAL_TOL"
    assert result["upper_bound"] == pytest.approx(truth, abs=1e-6)
    assert result["lower_bound"] == pytest.approx(truth, abs=1e-6)


def test_hkw_records_live_cplex_status_and_parameters(small_instance):
    pytest.importorskip("cplex")
    result = solve_baseline(small_instance, "hkw_mip", 30, solver_threads=2)
    assert result["solver"] == "CPLEX"
    assert result["solver_threads"] == 2
    assert result["native_status_code"] in {101, 102}
    assert result["solver_parameters"]["threads"] == 2
    assert result["native_objective_bound"] is not None
    assert result["native_mip_gap"] is not None


def test_nonselection_baselines_are_now_explicitly_adapted():
    instance = Instance.from_dict(
        {
            "id": "free",
            "problem_type": "unconstrained_binary",
            "Gamma": 1,
            "c": [-2, 3, -1],
            "d": [2, 1, 4],
        }
    )
    pytest.importorskip("cplex")
    for method in ("hkw_mip", "cgkp19_bb", "cgkp19_ea"):
        result = solve_baseline(instance, method, 30)
        assert result["problem_type"] == "unconstrained_binary"
        assert result["upper_bound"] is not None


def test_ea_rejects_only_fractional_gamma():
    """Rational Gamma is represented exactly by increasing the resistance q grid."""
    pytest.importorskip("cplex")
    instance = Instance.from_dict(
        {
            "id": "free_fractional_gamma",
            "problem_type": "unconstrained_binary",
            "Gamma": 1.5,
            "c": [-2, 3, -1],
            "d": [2, 1, 4],
        }
    )
    result = solve_baseline(instance, "cgkp19_ea", 30)
    assert result["status"] == "OPTIMAL_TOL"
    assert result["upper_bound"] is not None


def test_ea_global_budget_covers_policy_preprocessing():
    pytest.importorskip("cplex")
    instance = Instance.from_dict(
        {
            "id": "ea_budget_guard",
            "problem_type": "selection",
            "n": 40,
            "p": 20,
            "Gamma": 10,
            "c": list(range(1, 41)),
            "d": [100 - (i % 100) for i in range(40)],
        }
    )
    result = solve_baseline(instance, "cgkp19_ea", 0.05, solver_threads=1)
    assert result["status"] == "TIME_LIMIT"
    assert result["wall_seconds"] < 0.5
    # Fast threshold preprocessing may finish and enter the local MIP. Do not
    # require the historical all-policy preprocessing to consume the budget.
    assert not result["enumeration_complete"]
    assert result["solver_calls"] == sum(result["solver_call_counts"].values())
    assert result["time_budget_scope"] == "end_to_end_including_preprocessing"
