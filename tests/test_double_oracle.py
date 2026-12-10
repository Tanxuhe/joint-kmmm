import time
from dataclasses import replace
from itertools import product

import pytest
from test_exact_arithmetic import policies, tiny_instance

from joint_kmmm.baselines import solve_baseline
from joint_kmmm.cplex_adapter import CplexResult
from joint_kmmm.double_oracle import (
    _Budget,
    _pool_master,
    _separation,
    _solution_generation,
)
from joint_kmmm.model import Instance
from joint_kmmm.robust import robust_value

pytest.importorskip("cplex")


@pytest.mark.parametrize(
    "kind", ["selection", "unconstrained_binary", "series_parallel_path"]
)
@pytest.mark.parametrize("seed", [0, 1, 2, 3])
def test_do23_matches_exact_pair_truth(kind, seed):
    instance = tiny_instance(kind, seed)
    feasible = policies(instance)
    truth = min(robust_value(instance, pair) for pair in product(feasible, repeat=2))
    result = solve_baseline(instance, "do23", 30, solver_threads=1)
    assert result["status"] == "OPTIMAL_TOL", result
    assert result["upper_bound"] == pytest.approx(float(truth), abs=2e-6)
    assert result["lower_bound"] == pytest.approx(float(truth), abs=2e-6)
    pair = tuple(frozenset(result["state"][key]) for key in ("x", "y"))
    assert pair[0] in feasible and pair[1] in feasible
    assert float(robust_value(instance, pair)) == pytest.approx(
        result["upper_bound"], abs=2e-6
    )
    assert result["source_doi"] == "10.1016/j.cor.2023.106243"
    assert result["solver_parameters"]["threads"] == 1


def test_continuous_separation_not_discrete_budget():
    instance = Instance.from_dict({"c": [0, 0], "d": [1, 1], "p": 1, "Gamma": 1})
    pair = frozenset({0}), frozenset({1})
    result, scenario = _separation(instance, pair, _Budget(10, 1, time.perf_counter()))
    assert result.optimal
    assert result.x[-1] == pytest.approx(0.5)
    assert scenario == pytest.approx([0.5, 0.5])


@pytest.mark.parametrize(
    "kind", ["selection", "unconstrained_binary", "series_parallel_path"]
)
def test_paper_pool_and_solution_models_match_finite_scenarios(kind):
    instance = tiny_instance(kind, 2)
    feasible = policies(instance)
    scenarios = [(0, 0, 0, 0), (0.25, 0.25, 0, 0)]

    def objective(pair):
        return max(
            min(
                sum(instance.c[i] + instance.d[i] * scenario[i] for i in policy)
                for policy in pair
            )
            for scenario in scenarios
        )

    truth = min(objective(pair) for pair in product(feasible, repeat=2))
    budget = _Budget(20, 1, time.perf_counter())
    for model in (
        lambda: _pool_master(instance, feasible, scenarios, budget),
        lambda: _solution_generation(instance, scenarios, budget),
    ):
        result, pair = model()
        assert result.optimal
        assert result.objective == pytest.approx(truth, abs=1e-6)
        assert objective(pair) == pytest.approx(truth, abs=1e-6)


def test_zero_budget_time_returns_feasible_incumbent_without_certificate():
    instance = tiny_instance("selection", 2)
    result = solve_baseline(instance, "do23", 0, solver_threads=1)
    assert result["status"] == "TIME_LIMIT"
    assert not result["exact_certificate"]
    assert result["solver_calls"] == 0
    pair = tuple(frozenset(result["state"][key]) for key in ("x", "y"))
    assert float(robust_value(instance, pair)) <= result["upper_bound"] + 1e-10


@pytest.mark.parametrize(
    "kind", ["selection", "unconstrained_binary", "series_parallel_path"]
)
@pytest.mark.parametrize("gamma", [0, 1, 2.5, 6])
def test_do23_gamma_endpoints_and_saturation(kind, gamma):
    instance = replace(tiny_instance(kind, 2), gamma=gamma)
    feasible = policies(instance)
    truth = min(robust_value(instance, pair) for pair in product(feasible, repeat=2))
    record = solve_baseline(instance, "do23", 20, solver_threads=1)
    assert record["status"] == "OPTIMAL_TOL", record
    assert record["upper_bound"] == pytest.approx(float(truth), abs=1e-6)


def test_time_limited_generation_uses_best_bound_not_incumbent_or_pool_value(
    monkeypatch,
):
    import joint_kmmm.double_oracle as module

    instance = Instance.from_dict({"c": [0, 0], "d": [20, 20], "p": 1, "Gamma": 1})
    pair = frozenset({0}), frozenset({0})
    monkeypatch.setattr(
        module,
        "_pool_master",
        lambda *args: (CplexResult(101, "optimal", objective=20), pair),
    )
    import numpy as np

    monkeypatch.setattr(
        module,
        "_separation",
        lambda *args: (CplexResult(1, "optimal LP", x=np.array([1, 0, 20.0])), [1, 0]),
    )
    monkeypatch.setattr(
        module,
        "_solution_generation",
        lambda *args: (
            CplexResult(107, "time limit", objective=12, objective_bound=10),
            None,
        ),
    )
    record = module.solve_double_oracle(instance, 20)
    assert record["status"] == "TIME_LIMIT"
    assert record["lower_bound"] == 10
    assert record["upper_bound"] == 20
    assert not record["exact_certificate"]
