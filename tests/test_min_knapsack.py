"""Comprehensive unit & cross-algorithm tests for Domain 4: min_knapsack."""

from __future__ import annotations

import itertools
import random
from fractions import Fraction as Q
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]

from joint_kmmm.baselines import _enumerate_policies, solve_baseline
from joint_kmmm.curve import evaluate_curve, solve_curve
from joint_kmmm.double_oracle import _extreme_policy_cost
from joint_kmmm.ea_support import PolicySpace, classical_robust, single_cost
from joint_kmmm.experiment import atomic_json, prepare_task, semantic_model
from joint_kmmm.generators import generate_instance
from joint_kmmm.model import Instance
from joint_kmmm.oracles import (
    coordination_lower_bound,
    exact_coordination_lower_bound,
    min_knapsack_oracle,
)
from joint_kmmm.robust import robust_value
from joint_kmmm.screening import FloatScreen
from joint_kmmm.sg22 import solve_sg22
from joint_kmmm.solve import solve

pytest.importorskip("cplex")


def _tiny_kp(seed: int = 0, gamma: float = 1.5, *, signed: bool = False) -> Instance:
    rng = random.Random(5100 + seed)
    n = 5
    c = [rng.randint(-30, 40) / 10 if signed else rng.randint(1, 30) for _ in range(n)]
    d = [rng.randint(0, 9) for _ in range(n)]
    w = [rng.randint(1, 10) for _ in range(n)]
    cap = max(1, int(0.45 * sum(w)))
    return Instance.from_dict(
        {
            "id": f"tiny_kp_{seed}_{signed}",
            "problem_type": "min_knapsack",
            "Gamma": gamma,
            "c": c,
            "d": d,
            "weights": w,
            "capacity": cap,
        }
    )


def _feasible_kp(inst: Instance) -> list[frozenset[int]]:
    assert inst.weights is not None
    out = []
    for mask in range(1 << inst.n):
        subset = frozenset(i for i in range(inst.n) if (mask >> i) & 1)
        if sum(inst.weights[i] for i in subset) >= inst.capacity:
            out.append(subset)
    return out


def _direct_coord(inst: Instance, pair, alpha: Q, theta: Q) -> Q:
    x, y = pair
    return sum(
        Q(str(ci)) * (alpha * (i in x) + (1 - alpha) * (i in y))
        + max(Q(0), di * (alpha * (i in x) + (1 - alpha) * (i in y)) - theta)
        for i, (ci, di) in enumerate(zip(inst.c, inst.d))
    )


def test_min_knapsack_validation_roundtrip_and_semantic_model(tmp_path):
    inst = _tiny_kp(0)
    d = inst.to_dict()
    assert d["problem_type"] == "min_knapsack"
    assert d["weights"] == list(inst.weights)
    assert d["capacity"] == inst.capacity
    reloaded = Instance.from_dict(d)
    assert reloaded == inst

    # Infeasible capacity > sum(weights) rejected
    bad = dict(d, capacity=sum(inst.weights) + 1)
    with pytest.raises(ValueError):
        Instance.from_dict(bad)
    # Missing weights / capacity / negative / non-integer rejected
    with pytest.raises(ValueError):
        Instance.from_dict({k: v for k, v in d.items() if k != "weights"})
    with pytest.raises(ValueError):
        Instance.from_dict({k: v for k, v in d.items() if k != "capacity"})
    with pytest.raises(ValueError):
        Instance.from_dict(dict(d, weights=[1.5] + list(inst.weights[1:])))
    with pytest.raises(ValueError):
        Instance.from_dict(dict(d, capacity=-1))

    # Semantic model & task fingerprint distinguish weights and capacity
    p1 = tmp_path / "kp1.json"
    p2 = tmp_path / "kp2.json"
    atomic_json(p1, d)
    atomic_json(p2, dict(d, capacity=max(0, inst.capacity - 1)))
    assert semantic_model(inst) != semantic_model(
        Instance.from_dict(dict(d, capacity=max(0, inst.capacity - 1)))
    )
    t1 = prepare_task({"instance": str(p1), "algorithm": "joint_par"}, {})
    t2 = prepare_task({"instance": str(p2), "algorithm": "joint_par"}, {})
    assert t1["task_id"] != t2["task_id"]


@pytest.mark.parametrize("signed", [False, True])
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_min_knapsack_oracle_and_lp_bounds_match_bruteforce(signed, seed):
    inst = _tiny_kp(seed, signed=signed)
    feasible = _feasible_kp(inst)
    assert set(_enumerate_policies(inst)) == set(feasible)
    screen = FloatScreen(inst)
    for alpha, theta in ((Q(0), Q(0)), (Q(1, 2), Q(1, 3)), (Q(2, 7), Q(5, 3))):
        res = min_knapsack_oracle(inst, alpha, theta)
        truth = min(
            _direct_coord(inst, pair, alpha, theta)
            for pair in itertools.product(feasible, repeat=2)
        )
        assert res.exact_value == truth
        assert res.pair[0] in feasible and res.pair[1] in feasible
        assert _direct_coord(inst, res.pair, alpha, theta) == truth
        lb_exact = exact_coordination_lower_bound(inst, alpha, theta)
        lb_float = coordination_lower_bound(inst, alpha, theta)
        lb_screen = screen.structural_lower(alpha, theta)
        assert lb_exact <= truth
        assert lb_float == pytest.approx(float(lb_exact), abs=1e-9)
        assert lb_screen == lb_float


def test_min_knapsack_policy_space_optimize_below_and_classical_robust():
    for signed in (False, True):
        inst = _tiny_kp(3, gamma=1.5, signed=signed)
        space = PolicySpace(inst)
        feasible = _feasible_kp(inst)

        # Verify optimize + exact uniqueness on all 3^5 fixings
        for fixed in itertools.product((-1, 0, 1), repeat=inst.n):
            ones = frozenset(i for i, v in enumerate(fixed) if v == 1)
            zeros = frozenset(i for i, v in enumerate(fixed) if v == 0)
            eligible = [p for p in feasible if ones <= p and not (p & zeros)]
            res = space.optimize(ones=ones, zeros=zeros)
            if not eligible:
                assert res is None
            else:
                expected = min(sum((space.c[i] for i in p), Q(0)) for p in eligible)
                assert res[0] == expected
                assert res[1] in eligible
                assert res[2] == (len(eligible) == 1)

        # Verify exact DFS below(ub) across thresholds
        nom_vals = sorted({sum((space.c[i] for i in p), Q(0)) for p in feasible})
        for thresh in (
            nom_vals[0] - Q(1),
            nom_vals[len(nom_vals) // 2],
            nom_vals[-1] + Q(1),
        ):
            expected = {
                p for p in feasible if sum((space.c[i] for i in p), Q(0)) < thresh
            }
            got = list(space.below(thresh))
            assert len(got) == len(set(got))
            assert set(got) == expected

        # Verify classical robust threshold decomposition
        rob_truth = min(single_cost(inst, p) for p in feasible)
        rob_val, rob_pol = classical_robust(space)
        assert rob_val == rob_truth == single_cost(inst, rob_pol)


def test_min_knapsack_complete_curves_serial_and_parallel_match_truth():
    inst = _tiny_kp(1, gamma=1.5, signed=False)
    feasible = _feasible_kp(inst)
    c_none = solve_curve(inst, "joint_par", pruning="none")
    c_exact = solve_curve(inst, "joint_par", pruning="exact", prune_batch_size=1)
    c_float = solve_curve(
        inst, "joint_par", pruning="float", schedule="async", workers=2, batch_size=4
    )
    c_cg21 = solve_curve(inst, "cg21", pruning="none")
    for curve in (c_none, c_exact, c_float, c_cg21):
        assert curve["curve_complete"]
        assert curve["gamma_max"] == str(inst.r)
    knots = {
        Q(p) for cv in (c_none, c_exact, c_float, c_cg21) for p in cv["breakpoints"]
    }
    knots |= {(a + b) / 2 for a, b in zip(sorted(knots), sorted(knots)[1:])}
    for g in knots:
        at_g = Instance.from_dict({**inst.to_dict(), "Gamma": float(g)})
        can_g = Q(str(at_g.gamma))
        truth = min(
            robust_value(at_g, pair) for pair in itertools.product(feasible, repeat=2)
        )
        for cv in (c_none, c_exact, c_float, c_cg21):
            assert evaluate_curve(cv, can_g) == truth


@pytest.mark.parametrize("family", ["iid", "correlated", "anticorrelated"])
def test_all_seven_algorithms_agree_on_min_knapsack(family):
    raw = generate_instance(
        "min_knapsack", family, 8, 6000, gamma_value=2.0, controlled_q=4
    )
    assert raw["q"] == 4
    inst = Instance.from_dict(raw)
    feasible = _feasible_kp(inst)
    truth = float(
        min(robust_value(inst, pair) for pair in itertools.product(feasible, repeat=2))
    )

    # DO23 extreme cost bracket check
    lo_b = _extreme_policy_cost(inst, list(inst.c), maximize=False)
    hi_b = _extreme_policy_cost(
        inst, [ci + di for ci, di in zip(inst.c, inst.d)], maximize=True
    )
    assert lo_b <= min(sum(inst.c[i] for i in p) for p in feasible) + 1e-9
    assert hi_b >= max(sum(inst.c[i] + inst.d[i] for i in p) for p in feasible) - 1e-9

    j_ser = solve(inst, "joint_par", "serial", 20.0)
    j_par = solve(inst, "joint_par", "async", 20.0, workers=2)
    cg = solve(inst, "cg21", "serial", 20.0)
    assert j_ser["status"] == j_par["status"] == cg["status"] == "OPTIMAL_TOL"
    assert j_ser["upper_bound"] == pytest.approx(truth, abs=1e-5)
    assert j_par["upper_bound"] == pytest.approx(truth, abs=1e-5)
    assert cg["upper_bound"] == pytest.approx(truth, abs=1e-5)

    for method in ("hkw_mip", "cgkp19_bb", "cgkp19_ea", "do23"):
        res = solve_baseline(inst, method, 20.0, solver_threads=1)
        assert res["status"] == "OPTIMAL_TOL", (family, method, res)
        assert res["upper_bound"] == pytest.approx(truth, abs=1e-5)

    sg_e = solve_sg22(inst, 20.0, solver_threads=1, mode="exact")
    assert sg_e["status"] == "OPTIMAL_TOL" and sg_e["exact_certificate"] is True
    assert sg_e["upper_bound"] == pytest.approx(truth, abs=1e-5)

    sg_h = solve_sg22(inst, 20.0, solver_threads=1, mode="heuristic", pool_size=16)
    assert sg_h["execution_mode"] == "heuristic"
    assert sg_h["upper_bound"] >= truth - 1e-5
