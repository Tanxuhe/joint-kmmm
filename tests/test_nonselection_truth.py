from __future__ import annotations

from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]

from joint_kmmm.baselines import solve_baseline
from joint_kmmm.model import Instance
from joint_kmmm.robust import robust_value


def _paths(node):
    if node["type"] == "edge":
        return [frozenset({int(node["edge"])})]
    children = [_paths(child) for child in node["children"]]
    if node["type"] == "parallel":
        return [path for child in children for path in child]
    out = [frozenset()]
    for child in children:
        out = [left | right for left in out for right in child]
    return out


@pytest.mark.parametrize("method", ["hkw_mip", "cgkp19_bb", "cgkp19_ea"])
def test_unconstrained_binary_baselines_match_enumeration(method):
    pytest.importorskip("cplex")
    instance = Instance.from_dict(
        {
            "id": "free_truth",
            "problem_type": "unconstrained_binary",
            "Gamma": 1,
            "c": [-4, 3, -2, 7, -1, 5],
            "d": [6, 2, 5, 1, 3, 4],
        }
    )
    policies = [
        frozenset(i for i in range(instance.n) if mask & (1 << i))
        for mask in range(1 << instance.n)
    ]
    truth = min(robust_value(instance, (x, y)) for x in policies for y in policies)
    result = solve_baseline(instance, method, 30)
    assert result["status"] == "OPTIMAL_TOL"
    assert result["upper_bound"] == pytest.approx(float(truth), abs=1e-7)


@pytest.mark.parametrize("method", ["hkw_mip", "cgkp19_bb", "cgkp19_ea"])
def test_series_parallel_baselines_match_path_pair_enumeration(method):
    pytest.importorskip("cplex")
    instance = Instance.load(ROOT / "data" / "smoke_series_parallel.json")
    policies = _paths(instance.sp_tree)
    truth = min(robust_value(instance, (x, y)) for x in policies for y in policies)
    result = solve_baseline(instance, method, 30)
    assert result["status"] == "OPTIMAL_TOL"
    assert result["upper_bound"] == pytest.approx(float(truth), abs=1e-7)
