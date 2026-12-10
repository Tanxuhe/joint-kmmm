"""Verification suite for baseline fidelity restorations, core interface alignments,
and upgraded non-degenerate instance generators.
"""

from __future__ import annotations

import random
import time
from fractions import Fraction as Q
from itertools import product
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]

import joint_kmmm.baselines as baselines_mod
from joint_kmmm.baselines import _alpha_events, _enumerate_policies, solve_baseline
from joint_kmmm.cplex_adapter import SolverDeadlineExpired, solve_sparse_milp
from joint_kmmm.curve import evaluate_curve, solve_curve
from joint_kmmm.double_oracle import _extreme_policy_cost
from joint_kmmm.ea_support import PolicySpace
from joint_kmmm.experiment import atomic_json, prepare_task
from joint_kmmm.generators import generate_instance
from joint_kmmm.model import Instance
from joint_kmmm.sg22 import _Budget as SGBudget
from joint_kmmm.sg22 import _master_radius, solve_sg22
from joint_kmmm.solve import solve


# ---------------------------------------------------------------------------
# 1. Core interface alignments (model.py, curve.py, experiment.py, cplex_adapter.py)
# ---------------------------------------------------------------------------
def test_instance_rejects_nonintegral_or_bool_deviations_and_computes_r():
    inst = Instance.from_dict({"c": [1, 2, 3], "d": [0, 4.0, 7], "p": 1, "Gamma": 1})
    assert inst.d == (0, 4, 7)
    assert inst.r == 2

    for bad_d in ([1.5, 2], [True, 2], [-1, 2], [float("nan"), 1], [float("inf"), 1]):
        with pytest.raises(ValueError):
            Instance.from_dict({"c": [1, 2], "d": bad_d, "p": 1, "Gamma": 1})


def test_curve_default_gamma_max_uses_r_matching_proposition_5_1(tmp_path):
    inst = Instance.from_dict(
        {
            "id": "with_zero_d",
            "problem_type": "selection",
            "c": [1, 2, 3, 4],
            "d": [0, 5, 0, 8],
            "p": 2,
            "Gamma": 1,
        }
    )
    assert inst.r == 2
    curve = solve_curve(inst, "joint_par", pruning="exact")
    assert curve["gamma_min"] == "0"
    assert curve["gamma_max"] == "2"
    assert evaluate_curve(curve, 2) == evaluate_curve(
        solve_curve(inst, "joint_par", gamma_max=4, pruning="exact"), 4
    )

    # All-zero deviations edge case: r == 0 -> singleton domain [0, 0]
    zero_inst = Instance.from_dict(
        {
            "id": "all_zero_d",
            "problem_type": "selection",
            "c": [1, 2, 3],
            "d": [0, 0, 0],
            "p": 2,
            "Gamma": 0,
        }
    )
    assert zero_inst.r == 0
    zero_curve = solve_curve(zero_inst, "joint_par", pruning="exact")
    assert zero_curve["gamma_min"] == "0"
    assert zero_curve["gamma_max"] == "0"
    assert evaluate_curve(zero_curve, 0) == Q(3)

    # Manifest prepare_task uses instance.r as well
    path = tmp_path / "inst.json"
    atomic_json(path, inst.to_dict())
    task = prepare_task(
        {"instance": str(path), "algorithm": "joint_par", "kind": "curve"}, {}
    )
    assert task["identity"]["domain"] == {"gamma_min": "0", "gamma_max": "2"}


def test_sparse_milp_deadline_and_lp_duals():
    pytest.importorskip("cplex")
    with pytest.raises(SolverDeadlineExpired) as exc:
        solve_sparse_milp(
            [1.0],
            [0],
            [0.0],
            [1.0],
            [({0: 1.0}, 0.5, 1.0)],
            deadline=time.perf_counter() - 1.0,
        )
    assert exc.value.settings["optimizer_started"] is False

    res = solve_sparse_milp(
        [2.0],
        [0],
        [0.0],
        [10.0],
        [({0: 1.0}, 3.0, 10.0)],
        deadline=time.perf_counter() + 10.0,
    )
    assert res.optimal
    assert res.objective == pytest.approx(6.0)
    assert res.settings["clocktype"] == 2
    assert res.dual_values is not None


# ---------------------------------------------------------------------------
# 2. Baseline fidelity checks (CGKP19-BB, CGKP19-EA, SG22, DO23)
# ---------------------------------------------------------------------------
def test_bb_alpha_events_dedup_matches_naive_with_duplicates_and_zeros():
    deviations = [0, 0, 2, 2, 5, 5, 7, 13]
    inst = Instance.from_dict(
        {
            "id": "dup_d",
            "problem_type": "selection",
            "p": 3,
            "Gamma": 1,
            "c": [1] * len(deviations),
            "d": deviations,
        }
    )
    expected: set[Q] = {Q(0), Q(1, 2)}
    for h in range(len(deviations)):
        for l in range(h + 1, len(deviations)):
            dh, dl = Q(deviations[h]), Q(deviations[l])
            for xh1, xh2, xl1, xl2 in product((0, 1), repeat=4):
                den = dh * (xh1 - xh2) - dl * (xl1 - xl2)
                if den:
                    a = (dl * xl2 - dh * xh2) / den
                    if Q(0) <= a <= Q(1, 2):
                        expected.add(a)
    assert _alpha_events(inst) == [float(v) for v in sorted(expected)]


def test_cgkp19_bb_never_calls_slow_robust_value(monkeypatch):
    pytest.importorskip("cplex")
    monkeypatch.setattr(
        baselines_mod,
        "robust_value",
        lambda *a, **kw: (_ for _ in ()).throw(
            AssertionError("BB called Fraction robust_value")
        ),
        raising=False,
    )
    inst = Instance.from_dict(
        generate_instance("selection", "anticorrelated", 8, 42, gamma_ratio=0.5)
    )
    res = solve_baseline(inst, "cgkp19_bb", 15.0, solver_threads=1)
    truth = solve(inst, "joint_par", "serial", 15.0)
    assert res["status"] == "OPTIMAL_TOL"
    assert res["upper_bound"] == pytest.approx(truth["upper_bound"], abs=1e-5)


def test_ea_below_exact_on_random_sp_and_signed_binary():
    for seed in range(4):
        sp_inst = Instance.from_dict(
            generate_instance(
                "series_parallel_path",
                "proportional",
                14,
                100 + seed,
                gamma_ratio=0.5,
                graph_profile="random_sp",
            )
        )
        all_paths = list(_enumerate_policies(sp_inst))
        nom_costs = sorted(sum(sp_inst.c[i] for i in p) for p in all_paths)
        thresh = Q(
            str(nom_costs[min(len(nom_costs) - 1, max(1, len(nom_costs) // 2))])
        ) + Q(1, 2)
        expected = {
            p for p in all_paths if sum(Q(str(sp_inst.c[i])) for i in p) < thresh
        }
        got = list(PolicySpace(sp_inst).below(thresh))
        assert len(got) == len(set(got))
        assert set(got) == expected

    bin_inst = Instance.from_dict(
        generate_instance(
            "unconstrained_binary", "contested_iid", 9, 200, gamma_ratio=0.25
        )
    )
    all_bin = list(_enumerate_policies(bin_inst))
    thresh = Q(str(min(sum(bin_inst.c[i] for i in p) for p in all_bin))) + Q(60)
    expected = {p for p in all_bin if sum(Q(str(bin_inst.c[i])) for i in p) < thresh}
    got = list(PolicySpace(bin_inst).below(thresh))
    assert len(got) == len(set(got))
    assert set(got) == expected


def test_sg22_dominance_reduction_matches_bruteforce_covering():
    pytest.importorskip("cplex")
    rng = np.random.default_rng(77)
    cost_mat = rng.uniform(0.0, 100.0, size=(30, 12))
    budget = SGBudget(15.0, 1)
    for radius in (35.0, 50.0, 65.0, 80.0):
        cov = cost_mat <= radius + 1e-7
        bf_ok = any(
            bool(np.all(cov[i] | cov[j]))
            for i in range(cost_mat.shape[0])
            for j in range(i, cost_mat.shape[0])
        )
        ok, sel, _ = _master_radius(cost_mat, radius, budget, k=2, tolerance=1e-7)
        assert ok == bf_ok
        if ok:
            assert 1 <= len(sel) <= 2
            s0 = sel[0]
            s1 = sel[1] if len(sel) > 1 else s0
            assert bool(np.all(cov[s0] | cov[s1]))


def test_do23_extreme_policy_cost_exact_across_domains():
    rng = random.Random(314)
    for kind, fam, prof in (
        ("selection", "anticorrelated", "wide"),
        ("unconstrained_binary", "contested_iid", "wide"),
        ("series_parallel_path", "proportional", "random_sp"),
    ):
        inst = Instance.from_dict(
            generate_instance(kind, fam, 8, 55, gamma_ratio=0.5, graph_profile=prof)
        )
        weights = [rng.uniform(-25.0, 45.0) for _ in range(inst.n)]
        policies = list(_enumerate_policies(inst))
        vals = [sum(weights[i] for i in p) for p in policies]
        assert _extreme_policy_cost(inst, weights, maximize=False) == pytest.approx(
            min(vals), abs=1e-9
        )
        assert _extreme_policy_cost(inst, weights, maximize=True) == pytest.approx(
            max(vals), abs=1e-9
        )


# ---------------------------------------------------------------------------
# 3. Non-degenerate instance generators & 7-algorithm cross-validation
# ---------------------------------------------------------------------------
def test_upgraded_instance_generators_nondegenerate_and_controlled_q():
    # Selection MM-B-2 bug fix: d_i spans [100 - c_i - 1, 100], not width 1!
    sel = generate_instance("selection", "anticorrelated", 80, 11, gamma_ratio=0.5)
    assert sel["p"] == 40 and sel["Gamma"] == 20.0
    assert all(1 <= ci <= 10 for ci in sel["c"])
    assert all(100 - ci - 1 <= di <= 100 for ci, di in zip(sel["c"], sel["d"]))
    # With n=80 and c_i in 1..10, at least several d_i must exceed 100 - c_i
    assert sum(di > 100 - ci for ci, di in zip(sel["c"], sel["d"])) > 20

    # Contested binary: 100% of items strictly satisfy -d_i < c_i < 0
    for fam in ("contested_iid", "contested_anticorrelated"):
        rec = generate_instance("unconstrained_binary", fam, 60, 22, gamma_ratio=0.25)
        assert rec["active_count"] == 60
        assert rec["active_fraction"] == 1.0
        assert all(-di < ci < 0 for ci, di in zip(rec["c"], rec["d"]))
        assert rec["Gamma"] == 15.0

    # Random SP: zero 1-edge shortcuts, unequal path lengths, non-saturated Gamma
    for seed in range(5):
        sp = generate_instance(
            "series_parallel_path",
            "proportional",
            40,
            300 + seed,
            gamma_ratio=0.5,
            graph_profile="random_sp",
        )
        inst = Instance.from_dict(sp)
        assert inst.n == 40
        assert sp["min_path_len"] >= 4
        assert sp["max_path_len"] > sp["min_path_len"]
        assert sp["Gamma"] == pytest.approx(0.5 * sp["nominal_path_len"])
        assert sp["Gamma"] < sp["max_path_len"]

    # Controlled q exactness across all 3 domains
    for kind, fam, prof in (
        ("selection", "iid", "wide"),
        ("unconstrained_binary", "contested_iid", "wide"),
        ("series_parallel_path", "iid", "random_sp"),
    ):
        rec = generate_instance(
            kind,
            fam,
            50,
            77,
            gamma_ratio=0.5,
            graph_profile=prof,
            d_max=100,
            controlled_q=10,
        )
        assert rec["q"] == 10
        assert len({v for v in rec["d"] if v > 0}) == 10


@pytest.mark.parametrize(
    "kind,family,profile,n",
    [
        ("selection", "anticorrelated", "wide", 6),
        ("unconstrained_binary", "contested_iid", "wide", 7),
        ("unconstrained_binary", "contested_anticorrelated", "wide", 7),
        ("series_parallel_path", "proportional", "random_sp", 16),
    ],
)
def test_all_seven_algorithms_agree_on_new_standard_instances(kind, family, profile, n):
    cplex = pytest.importorskip("cplex")
    inst = Instance.from_dict(
        generate_instance(kind, family, n, 2026, gamma_ratio=0.5, graph_profile=profile)
    )
    ref = solve(inst, "joint_par", "serial", 20.0)
    assert ref["status"] == "OPTIMAL_TOL"
    truth = ref["upper_bound"]

    cg = solve(inst, "cg21", "serial", 20.0)
    assert cg["status"] == "OPTIMAL_TOL"
    assert cg["upper_bound"] == pytest.approx(truth, abs=1e-5)

    for method in ("hkw_mip", "cgkp19_bb", "cgkp19_ea", "do23"):
        try:
            res = solve_baseline(inst, method, 20.0, solver_threads=1)
        except cplex.exceptions.CplexSolverError as exc:
            if (
                kind == "unconstrained_binary"
                and method == "do23"
                and exc.args[-1] == 1016
            ):
                pytest.skip(
                    "The extended double-oracle instance exceeds Community Edition limits."
                )
            raise
        assert res["status"] == "OPTIMAL_TOL", (kind, family, method, res)
        assert res["upper_bound"] == pytest.approx(truth, abs=1e-5)

    sg = solve_sg22(inst, 20.0, solver_threads=1, mode="exact")
    assert sg["status"] == "OPTIMAL_TOL", (kind, family, "sg22", sg)
    assert sg["exact_certificate"] is True
    assert sg["upper_bound"] == pytest.approx(truth, abs=1e-5)


def test_integer_joint_candidates_and_spine_ordering_exact_equivalence():
    from joint_kmmm.candidates import joint_candidates, order_joint_candidates

    deviations = [0, 0, 1, 2, 3, 3, 7, 12, 25]
    inst = Instance.from_dict(
        {
            "id": "cand_eq",
            "problem_type": "selection",
            "p": 3,
            "Gamma": 1,
            "c": [1] * len(deviations),
            "d": deviations,
        }
    )
    # Independent naive Fraction reference from Theorem 3.1
    vals = sorted({Q(0), *(Q(v) for v in deviations)})
    dmax = max(vals)
    half = Q(1, 2)
    ref: set[tuple[Q, Q]] = set()
    for s in vals:
        for a, t in ((Q(0), s), (half, s), (half, s / 2)):
            if Q(0) <= a <= half and Q(0) <= t <= dmax:
                ref.add((a, t))
    for s in vals:
        for t in vals:
            if t:
                for a in (s / t, 1 - s / t):
                    if Q(0) <= a <= half and Q(0) <= s <= dmax:
                        ref.add((a, s))
            if s + t:
                a, th = t / (s + t), s * t / (s + t)
                if Q(0) <= a <= half and Q(0) <= th <= dmax:
                    ref.add((a, th))
    got = joint_candidates(inst)
    assert [(c.alpha, c.theta) for c in got] == sorted(ref)
    ordered = order_joint_candidates(got)
    assert len(ordered) == len(got) and set(ordered) == set(got)
    assert ordered[0].alpha == half


def test_knapsack_persistent_mip_and_cutoff_exactness():
    pytest.importorskip("cplex")
    from joint_kmmm.oracles import min_knapsack_oracle

    inst = Instance.from_dict(
        generate_instance(
            "min_knapsack", "iid", 12, 9101, gamma_value=3.0, controlled_q=5
        )
    )
    res_full = min_knapsack_oracle(inst, Q(1, 2), Q(5))
    assert not res_full.diagnostics["cutoff_pruned"]
    # Cutoff strictly below optimum triggers cutoff_pruned
    res_cut = min_knapsack_oracle(
        inst, Q(1, 2), Q(5), upper_cutoff=res_full.value - 1.0
    )
    assert res_cut.diagnostics["cutoff_pruned"] is True
    # Cutoff above optimum returns exact same optimal value
    res_keep = min_knapsack_oracle(
        inst, Q(1, 2), Q(5), upper_cutoff=res_full.value + 1.0
    )
    assert not res_keep.diagnostics["cutoff_pruned"]
    assert res_keep.exact_value == res_full.exact_value
    # Point solve with float pruning (using uppercutoff) matches exact pruning
    s_float = solve(inst, "joint_par", "serial", 15.0, pruning="float")
    s_exact = solve(inst, "joint_par", "serial", 15.0, pruning="exact")
    assert s_float["upper_bound"] == pytest.approx(s_exact["upper_bound"], abs=1e-7)
