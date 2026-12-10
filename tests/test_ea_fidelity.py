"""Independent paper-step checks, not just end-to-end objective agreement."""

import itertools
import json
import random
import time
from fractions import Fraction as Q
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
from joint_kmmm.baselines import (
    _bb_alpha_start,
    _ea_lb2,
    _ea_lb_single,
    _ea_resistance,
    _enumerate_policies,
    solve_baseline,
)
from joint_kmmm.ea_support import (
    EABudget,
    PolicyInfo,
    PolicySpace,
    adversary,
    alpha_step,
    cached_lb2,
    classical_robust,
    parameter_upper,
    single_cost,
)
from joint_kmmm.model import Instance
from joint_kmmm.robust import robust_value


def instance(kind, seed=0, gamma=1.5):
    rng = random.Random(seed)
    data = dict(
        id=f"fidelity_{kind}_{seed}",
        problem_type=kind,
        Gamma=gamma,
        c=[rng.randint(-30, 40) / 10 for _ in range(5)],
        d=[rng.randint(0, 9) for _ in range(5)],
        p=2,
    )
    if kind == "series_parallel_path":
        data["sp_tree"] = {
            "type": "parallel",
            "children": [
                {"type": "edge", "edge": 0},
                {
                    "type": "series",
                    "children": [
                        {"type": "edge", "edge": 1},
                        {
                            "type": "parallel",
                            "children": [
                                {"type": "edge", "edge": 2},
                                {"type": "edge", "edge": 3},
                                {"type": "edge", "edge": 4},
                            ],
                        },
                    ],
                },
            ],
        }
    return Instance.from_dict(data)


KINDS = ["selection", "unconstrained_binary", "series_parallel_path"]


@pytest.mark.parametrize("kind", KINDS)
def test_constrained_node_lp_and_completion_count(kind):
    model = instance(kind)
    space = PolicySpace(model)
    policies = list(_enumerate_policies(model))
    for fixed in itertools.product((-1, 0, 1), repeat=model.n):
        ones = frozenset(i for i, v in enumerate(fixed) if v == 1)
        zeros = frozenset(i for i, v in enumerate(fixed) if v == 0)
        eligible = [p for p in policies if ones <= p and not p & zeros]
        result = space.optimize(ones=ones, zeros=zeros)
        if not eligible:
            assert result is None
        else:
            expected = min(sum((space.c[i] for i in p), Q(0)) for p in eligible)
            assert result[0] == expected
            assert result[1] in eligible
            assert result[2] == (len(eligible) == 1)


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("threshold", [Q(-2), Q(0), Q(11, 10), Q(10)])
def test_threshold_enumeration_complete_strict_and_signed(kind, threshold):
    model = instance(kind, 3)
    space = PolicySpace(model)
    expected = {
        p
        for p in _enumerate_policies(model)
        if sum((space.c[i] for i in p), Q(0)) < threshold
    }
    stats = {}
    actual = list(space.below(threshold, stats=stats))
    assert len(actual) == len(set(actual))
    assert set(actual) == expected
    assert stats["emitted"] == len(expected)


def test_signed_prefix_does_not_prune_feasible_negative_completion():
    model = Instance.from_dict(
        dict(problem_type="selection", p=2, c=[10, -20, 0], d=[1, 1, 1], Gamma=1)
    )
    assert frozenset((0, 1)) in set(PolicySpace(model).below(Q(-5)))


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("gamma", [0, 0.25, 1.5, 10])
def test_classical_threshold_decomposition_matches_full_policy_truth(
    kind, gamma, monkeypatch
):
    model = instance(kind, 2, gamma)
    expected = min(single_cost(model, p) for p in _enumerate_policies(model))
    # The preprocessor must not fall back to full feasible-policy enumeration.
    import joint_kmmm.baselines as module

    monkeypatch.setattr(
        module,
        "_enumerate_policies",
        lambda *a: (_ for _ in ()).throw(AssertionError("full enumeration")),
    )
    stats = {}
    value, policy = classical_robust(PolicySpace(model), stats=stats)
    assert value == expected == single_cost(model, policy)
    assert stats["deterministic_calls"] == len({0, *model.d})


@pytest.mark.parametrize("kind", KINDS)
def test_cached_bounds_and_resistance_match_reference_formulas(kind):
    model = instance(kind, 7, 1.5)
    policies = list(_enumerate_policies(model))
    gamma, q = Q(3, 2), 2
    ub = min(single_cost(model, p) for p in policies)
    infos = [PolicyInfo.prepare(model, p, gamma) for p in policies]
    for info in infos:
        assert info.lb1 == _ea_lb_single(model, info.policy, gamma / 2)
        if info.nominal < ub:
            for bound in [ub, (ub + info.nominal) / 2]:
                assert info.resistance(bound, gamma, q) == _ea_resistance(
                    model, info.policy, bound, gamma, q
                )
    for x, y in itertools.product(infos, repeat=2):
        assert cached_lb2(model, x, y, gamma) == _ea_lb2(
            model, x.policy, y.policy, gamma
        )


def test_alpha_step_direction_counterexample_and_bb_related_formula(monkeypatch):
    pytest.importorskip("cplex")
    model = Instance.from_dict(
        dict(problem_type="selection", p=1, c=[0, 0], d=[1, 1], Gamma=1)
    )
    pair = frozenset([0]), frozenset([1])
    budget = EABudget(time.perf_counter() + 20, 1)
    result = alpha_step(model, budget, pair)
    assert result.optimal
    assert result.x[0] == pytest.approx(0.5)
    assert result.x[1] == pytest.approx(0.5)
    assert result.objective == pytest.approx(0.5)
    assert parameter_upper(model, pair, result.x[0], result.x[1]) == Q(1, 2)
    # Force a fixed pair through BB's initializer, then inspect its actual LP.
    import joint_kmmm.baselines as module

    native = module.CplexResult(101, "test", objective=0.5)
    monkeypatch.setattr(
        module,
        "_bb_h_alpha",
        lambda *args: (native, np.array([1, 0]), np.array([0, 1])),
    )

    class CaptureBudget:
        def lp(self, *args):
            assert args[2] == [-np.inf, -np.inf]
            assert args[3] == [0, -1]
            return result

    assert _bb_alpha_start(model, CaptureBudget(), lambda *args: None) == pytest.approx(
        0.5
    )


@pytest.mark.parametrize("kind", KINDS)
def test_adversary_primal_dual_bracket_fraction_truth(kind):
    pytest.importorskip("cplex")
    model = instance(kind, 5)
    policies = list(_enumerate_policies(model))
    budget = EABudget(time.perf_counter() + 30, 1)
    for pair in itertools.combinations_with_replacement(policies, 2):
        low, up, native = adversary(model, budget, pair)
        truth = robust_value(model, pair)
        assert low <= truth <= up
        assert float(up - low) <= 1e-7
        assert native.dual_values is not None


def test_continuous_budget_adversary_is_not_restricted_to_vertices():
    pytest.importorskip("cplex")
    model = Instance.from_dict(
        dict(problem_type="selection", p=1, c=[0, 0], d=[1, 1], Gamma=1)
    )
    lo, up, native = adversary(
        model, EABudget(time.perf_counter() + 10, 1), (frozenset([0]), frozenset([1]))
    )
    assert lo == up == Q(1, 2)
    assert native.x[:2] == pytest.approx([0.5, 0.5])


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("seed", range(4))
def test_full_ea_step_counters_and_exact_bounds(kind, seed):
    pytest.importorskip("cplex")
    model = instance(kind, seed, [0, 0.25, 1.5, 10][seed])
    policies = list(_enumerate_policies(model))
    truth = min(
        robust_value(model, pair)
        for pair in itertools.combinations_with_replacement(policies, 2)
    )
    result = solve_baseline(model, "cgkp19_ea", 30)
    json.dumps(result, allow_nan=False)
    assert result["status"] == "OPTIMAL_TOL", result
    assert (
        Q(result["exact_global_lower"]) <= truth <= Q(result["exact_incumbent_upper"])
    )
    assert result["upper_bound"] == pytest.approx(float(truth), abs=1e-7)
    assert result["local_search"]["initial_weights"] == pytest.approx([1 / 3, 2 / 3])
    assert result["solver_calls"] == sum(result["solver_call_counts"].values())
    assert result["lb1_precomputations"] == result["initial_candidate_count"]
    assert result["threshold_enumeration_complete"]
    assert result["classical_robust_statistics"]["deterministic_calls"] <= model.n + 1
    assert any(
        call["settings"]["mip_start_supplied"]
        for call in result["solver_call_history"]
        if call["kind"] == "local_x_mip"
    )


def test_ea_expired_budget_has_no_native_call():
    result = solve_baseline(instance("selection"), "cgkp19_ea", 0)
    assert result["status"] == "TIME_LIMIT"
    assert result["solver_calls"] == 0
    assert result["native_status_code"] is None


def test_enumerator_checks_deadline_inside_tree():
    model = instance("series_parallel_path")

    def expired():
        raise TimeoutError("test deadline")

    with pytest.raises(TimeoutError):
        list(PolicySpace(model).below(Q(100), expired))


def test_paper_symmetry_deletion_and_restart_preserve_coverage(monkeypatch):
    import joint_kmmm.ea_support as module

    model = Instance.from_dict(
        dict(problem_type="selection", p=1, c=[0, 0, 0, 0], d=[1, 2, 3, 4], Gamma=1)
    )
    # Isolate the enumeration from the heuristic. Exact fixed-pair costs
    # substitute for the paper LP, and all bounds are disabled in this test.
    monkeypatch.setattr(
        module,
        "local_search",
        lambda model, space, budget, update, stats: stats.update(complete=True),
    )
    original_prepare = module.PolicyInfo.prepare

    def prepare(*args):
        info = original_prepare(*args)
        info.lb1 = Q(-100)
        return info

    monkeypatch.setattr(module.PolicyInfo, "prepare", prepare)
    monkeypatch.setattr(module, "cached_lb2", lambda *args: Q(-100))
    seen, current_ub = set(), [Q(1)]

    def exact_adversary(model, budget, pair):
        key = frozenset(pair)
        # Restarts may revisit the current, not-yet-completed policy, but
        # within a fixed UB pass a reversed tuple must never be repeated.
        tagged = current_ub[0], key
        assert tagged not in seen
        seen.add(tagged)
        value = robust_value(model, pair)
        if value < current_ub[0]:
            current_ub[0] = value
        from joint_kmmm.cplex_adapter import CplexResult

        return value, value, CplexResult(1, "exact test substitute")

    monkeypatch.setattr(module, "adversary", exact_adversary)
    result = module.solve_ea(model, 20, 1, 2)
    policies = list(_enumerate_policies(model))
    truth = min(
        robust_value(model, pair)
        for pair in itertools.combinations_with_replacement(policies, 2)
    )
    assert result["status"] == "OPTIMAL_TOL"
    assert Q(result["exact_incumbent_upper"]) == truth
    assert result["restarts"] > 0
    assert result["fully_processed_policies_removed"] > 0


def test_primal_repair_and_dual_normalization_remain_valid(monkeypatch):
    from joint_kmmm.cplex_adapter import CplexResult

    model = Instance.from_dict(
        dict(problem_type="selection", p=1, c=[0, 0], d=[1, 1], Gamma=1)
    )
    # A deliberately infeasible rounded scenario and non-normalized dual
    # multipliers must still produce feasible, correctly directed witnesses.
    native = CplexResult(
        1,
        "mock",
        x=np.array([0.50000001, 0.50000001, 0.5]),
        dual_values=np.array([-0.50000001, -0.50000001, -0.50000001]),
    )

    class Budget:
        def call(self, *a, **kw):
            return native

    lo, up, _ = adversary(model, Budget(), (frozenset([0]), frozenset([1])))
    assert lo <= Q(1, 2) <= up
    assert lo == up == Q(1, 2)
