"""Fixed-seed policy-enumeration regressions for all ProblemSpec adapters.

These are deliberately independent of the baseline implementations: the truth
is computed by enumerating feasible policy pairs and evaluating each pair with
the exact Fraction robust evaluator.
"""

from __future__ import annotations

import random
from itertools import product
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]

from joint_kmmm.baselines import _enumerate_policies, solve_baseline
from joint_kmmm.model import Instance
from joint_kmmm.robust import robust_value
from joint_kmmm.sg22 import solve_sg22


def _instance(kind: str, seed: int) -> Instance:
    rng = random.Random(9000 + seed)
    n = 5
    c = [rng.randint(-4, 8) for _ in range(n)]
    d = [rng.randint(0, 7) for _ in range(n)]
    gamma = (0.5, 1.0, 1.5)[seed % 3]
    if kind == "unconstrained_binary":
        return Instance.from_dict(
            {
                "id": f"random_free_{seed}",
                "problem_type": kind,
                "Gamma": gamma,
                "c": c,
                "d": d,
            }
        )
    if kind == "selection":
        return Instance.from_dict(
            {
                "id": f"random_selection_{seed}",
                "problem_type": kind,
                "n": n,
                "p": 2,
                "Gamma": gamma,
                "c": c,
                "d": d,
            }
        )
    tree = {
        "type": "parallel",
        "children": [
            {"type": "edge", "edge": 0},
            {
                "type": "series",
                "children": [
                    {"type": "edge", "edge": 1},
                    {"type": "edge", "edge": 2},
                ],
            },
            {
                "type": "series",
                "children": [
                    {"type": "edge", "edge": 3},
                    {"type": "edge", "edge": 4},
                ],
            },
        ],
    }
    return Instance.from_dict(
        {
            "id": f"random_path_{seed}",
            "problem_type": "series_parallel_path",
            "Gamma": gamma,
            "c": c,
            "d": d,
            "sp_tree": tree,
        }
    )


@pytest.mark.parametrize(
    "kind",
    [
        "selection",
        "unconstrained_binary",
        "series_parallel_path",
    ],
)
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_all_baselines_match_random_fraction_truth(kind: str, seed: int):
    pytest.importorskip("cplex")
    instance = _instance(kind, seed)
    policies = list(_enumerate_policies(instance))
    truth = min(robust_value(instance, (x, y)) for x, y in product(policies, repeat=2))
    for method in ("hkw_mip", "cgkp19_bb", "cgkp19_ea"):
        result = solve_baseline(instance, method, 30, solver_threads=1)
        assert result["status"] == "OPTIMAL_TOL", (kind, seed, method, result)
        assert result["upper_bound"] == pytest.approx(float(truth), abs=1e-6)
        assert result["lower_bound"] == pytest.approx(float(truth), abs=1e-6)
    result = solve_sg22(instance, 30, solver_threads=1, mode="exact")
    assert result["status"] == "OPTIMAL_TOL", (kind, seed, "sg22", result)
    assert result["exact_certificate"] is True
    assert result["upper_bound"] == pytest.approx(float(truth), abs=1e-6)
    assert result["lower_bound"] == pytest.approx(float(truth), abs=1e-6)
