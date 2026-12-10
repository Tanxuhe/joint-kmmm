"""Regression tests for interval screening, envelope maintenance, and candidate ordering."""

from __future__ import annotations

from fractions import Fraction as Q

import pytest
from test_exact_arithmetic import tiny_instance

from joint_kmmm.curve import evaluate_curve, solve_curve
from joint_kmmm.model import Instance
from joint_kmmm.solve import solve


def _mk_knapsack(seed: int, n: int = 18, gamma: float = 3.0) -> Instance:
    import random

    rng = random.Random(seed)
    c = [float(rng.randint(5, 80)) for _ in range(n)]
    w = [rng.randint(5, 50) for _ in range(n)]
    d = [rng.randint(1, int(ci)) for ci in c]
    cap = int(0.35 * sum(w))
    return Instance.from_dict(
        {
            "id": f"kp_test_{seed}",
            "problem_type": "min_knapsack",
            "Gamma": gamma,
            "c": c,
            "d": d,
            "weights": w,
            "capacity": cap,
        }
    )


@pytest.mark.parametrize(
    "kind", ["selection", "unconstrained_binary", "series_parallel_path"]
)
@pytest.mark.parametrize("seed", [1, 3, 7])
def test_fast_curve_matches_exact_segments_and_sequential_screening(kind, seed):
    inst = tiny_instance(kind, seed)
    ref = solve_curve(inst, "joint_par", pruning="exact", prune_batch_size=1)
    fast = solve_curve(inst, "joint_par", pruning="float", prune_batch_size=2)
    cg_scr = solve_curve(inst, "cg21_screen", pruning="float", prune_batch_size=2)
    assert ref["curve_complete"] and fast["curve_complete"] and cg_scr["curve_complete"]
    assert fast["v1_warmstart_calls"] > 0
    assert cg_scr["v1_warmstart_calls"] > 0

    knots = sorted({Q(p) for cv in (ref, fast, cg_scr) for p in cv["breakpoints"]})
    mids = [(a + b) / 2 for a, b in zip(knots, knots[1:])]
    for g in knots + mids:
        v_ref = evaluate_curve(ref, g)
        assert evaluate_curve(fast, g) == v_ref
        assert evaluate_curve(cg_scr, g) == v_ref

    # Exact breakpoints match
    assert fast["breakpoints"] == ref["breakpoints"]
    assert cg_scr["breakpoints"] == ref["breakpoints"]


@pytest.mark.parametrize("seed", [1, 2, 5])
def test_min_knapsack_fast_curve_and_interval_cutoff(seed):
    pytest.importorskip("cplex")
    inst = _mk_knapsack(seed, n=16, gamma=3.0)
    ref = solve_curve(inst, "joint_par", pruning="none")
    fast = solve_curve(inst, "joint_par", pruning="float", prune_batch_size=4)
    fast_par = solve_curve(
        inst,
        "joint_par",
        pruning="float",
        schedule="async",
        workers=2,
        prune_batch_size=4,
    )
    cg_scr = solve_curve(inst, "cg21_screen", pruning="float", prune_batch_size=4)
    for cv in (ref, fast, fast_par, cg_scr):
        assert cv["curve_complete"], cv
    knots = sorted(
        {Q(p) for cv in (ref, fast, fast_par, cg_scr) for p in cv["breakpoints"]}
    )
    mids = [(a + b) / 2 for a, b in zip(knots, knots[1:])]
    for g in knots + mids:
        v_ref = float(evaluate_curve(ref, g))
        for cv in (fast, fast_par, cg_scr):
            assert abs(float(evaluate_curve(cv, g)) - v_ref) <= 1e-8 * max(
                1.0, abs(v_ref)
            )


def test_nominal_warm_start_preserves_first_stage_pruning():
    """A static robust warm start provides the correct zero-budget bound."""
    inst = Instance.from_dict(
        {
            "id": "nominal_warm_start",
            "problem_type": "selection",
            "p": 8,
            "Gamma": 4.0,
            "c": [float((i * 17 + 3) % 50 + 1) for i in range(16)],
            "d": [(i * 13 + 7) % 40 + 1 for i in range(16)],
        }
    )
    fast = solve_curve(inst, "joint_par", pruning="float", prune_batch_size=8)
    ref = solve_curve(inst, "joint_par", pruning="exact")
    assert fast["curve_complete"]
    assert fast["screening_cheap_pruned_attempts"] > 0, (
        "Tier-1 failed to prune on [0, r]!"
    )
    knots = sorted({Q(p) for cv in (ref, fast) for p in cv["breakpoints"]})
    for g in knots:
        assert evaluate_curve(fast, g) == evaluate_curve(ref, g)


@pytest.mark.parametrize("kind", ["selection", "series_parallel_path", "min_knapsack"])
def test_sequential_screening_order_and_theta_cap_preserve_objectives(kind):
    if kind == "min_knapsack":
        pytest.importorskip("cplex")
    inst = (
        _mk_knapsack(4, n=14, gamma=3.5)
        if kind == "min_knapsack"
        else tiny_instance(kind, 3)
    )
    ref = solve(inst, "joint_par", pruning="none")
    jt = solve(inst, "joint_par", pruning="float")
    cg_s = solve(inst, "cg21_screen", pruning="float")
    jt_lex = solve(inst, "joint_par", pruning="float", candidate_order="lex")
    jt_rnd = solve(
        inst, "joint_par", pruning="float", candidate_order="random", order_seed=42
    )
    jt_t1 = solve(inst, "joint_par", pruning="tier1")
    jt_cap = solve(inst, "joint_par", pruning="float", theta_cap=True)
    v_ref = ref["upper_bound"]
    for res in (jt, cg_s, jt_lex, jt_rnd, jt_t1, jt_cap):
        assert res["status"] == "OPTIMAL_TOL", res
        assert abs(res["upper_bound"] - v_ref) <= 1e-8 * max(1.0, abs(v_ref))
    assert jt_t1["screening_structural_calls"] == 0
    assert jt_cap["candidate_count"] <= jt["candidate_count"]


def test_relative_margin_is_safe_at_large_magnitudes():
    """Verify relative tolerance prevents false pruning at large objective scale ~1e6."""
    inst = Instance.from_dict(
        {
            "id": "large_scale_sel",
            "problem_type": "selection",
            "p": 4,
            "Gamma": 2.0,
            "c": [1e6 + 10.0 * i for i in range(8)],
            "d": [100 * (i + 1) for i in range(8)],
        }
    )
    ref = solve_curve(inst, "joint_par", pruning="exact")
    fast = solve_curve(inst, "joint_par", pruning="float", prune_batch_size=2)
    assert fast["curve_complete"]
    for g in [Q(p) for p in ref["breakpoints"]]:
        assert evaluate_curve(fast, g) == evaluate_curve(ref, g)
