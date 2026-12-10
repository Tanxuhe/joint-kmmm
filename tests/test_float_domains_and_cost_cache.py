import pickle
import random
from dataclasses import replace
from fractions import Fraction as Q

import pytest
from test_exact_arithmetic import tiny_instance

from joint_kmmm.candidates import Candidate, joint_candidates
from joint_kmmm.curve import evaluate_curve, solve_curve
from joint_kmmm.exact_costs import rational, scaled_coordination_costs
from joint_kmmm.experiment import atomic_json, prepare_task
from joint_kmmm.model import Instance
from joint_kmmm.oracles import (
    _integer_order_statistic,
    _slice_value,
    unconstrained_binary_oracle,
)
from joint_kmmm.pruning import BudgetDomain, DominancePruner
from joint_kmmm.solve import solve


@pytest.mark.parametrize(
    "costs",
    [
        [1.1, -2.3, 5.7],
        [1e30, -1.000000000000001e30, 1e-13],
        [10**12, 10**12 + 0.25, -(10**12) + 0.5],
    ],
)
def test_cached_scale_matches_original_hinges(costs):
    instance = Instance.from_dict({"c": costs, "d": [0, 4, 9], "p": 1})
    for alpha, theta in (
        (Q(0), Q(0)),
        (Q(2, 7), Q(9, 5)),
        (Q(1, 2), Q(1, 3)),
        (Q(1), Q(100)),
    ):
        a, b, pi, scale = scaled_coordination_costs(instance, alpha, theta)
        for i, (ci, di) in enumerate(zip(instance.c, instance.d)):
            aa = alpha * rational(ci) + max(Q(0), alpha * di - theta)
            bb = (1 - alpha) * rational(ci) + max(Q(0), (1 - alpha) * di - theta)
            pp = (
                max(Q(0), di - theta)
                - max(Q(0), alpha * di - theta)
                - max(Q(0), (1 - alpha) * di - theta)
            )
            assert (Q(a[i], scale), Q(b[i], scale), Q(pi[i], scale)) == (aa, bb, pp)


def test_nominal_cache_lifetime_replace_and_pickle():
    instance = Instance.from_dict({"c": [1.1, -2.3], "d": [1, 4], "p": 1})
    cached = instance._exact_nominal_scaling
    assert instance._exact_nominal_scaling is cached
    modified = replace(instance, c=(3.7, -2.3))
    assert modified._exact_nominal_scaling != cached
    restored = pickle.loads(pickle.dumps(instance))
    assert restored.to_dict() == instance.to_dict()
    assert restored._exact_nominal_scaling == cached
    assert "_exact_nominal_scaling" not in instance.to_dict()


@pytest.mark.parametrize("bits", [10, 100])
def test_fused_slice_and_integer_overflow_fallback(bits):
    rng = random.Random(821 + bits)
    a = [rng.randrange(-(1 << bits), 1 << bits) for _ in range(31)]
    b = [rng.randrange(-(1 << bits), 1 << bits) for _ in range(31)]
    pi = [rng.randrange(0, 1 << bits) for _ in range(31)]
    for t in (a[0], -13, 0, 1 << bits):
        m = [min(0, ai - t) for ai in a]
        r = [min(bi, ai + bi + pp - t) - mi for ai, bi, pp, mi in zip(a, b, pi, m)]
        for p in (1, 15, 30):
            v = sorted(r)[p - 1]
            expected = p * t + sum(m) + p * v + sum(min(0, ri - v) for ri in r)
            assert _slice_value(a, b, pi, p, t) == (expected, v)
    for data in ([0, 2**63, -(2**63) - 1], [-(1 << 120), 1 << 120, 0]):
        for index in range(len(data)):
            assert _integer_order_statistic(data, index) == sorted(data)[index]


def test_fused_binary_exact_values_and_tie_order():
    instance = Instance.from_dict(
        {
            "problem_type": "unconstrained_binary",
            "c": [0, -2.3, 1e30, -1e-13],
            "d": [0, 4, 9, 2],
        }
    )
    for candidate in joint_candidates(instance):
        a, b, pi, scale = scaled_coordination_costs(
            instance, candidate.alpha, candidate.theta
        )
        states = [
            min(range(4), key=lambda s: ([0, ai, bi, ai + bi + pp][s], s))
            for ai, bi, pp in zip(a, b, pi)
        ]
        pair = tuple(
            frozenset(i for i, s in enumerate(states) if s & bit) for bit in (1, 2)
        )
        expected = Q(
            sum(
                [0, ai, bi, ai + bi + pp][s] for ai, bi, pp, s in zip(a, b, pi, states)
            ),
            scale,
        )
        result = unconstrained_binary_oracle(instance, candidate.alpha, candidate.theta)
        assert result.pair == pair and result.exact_value == expected


@pytest.mark.parametrize(
    "kind", ["selection", "unconstrained_binary", "series_parallel_path"]
)
def test_float_singleton_exact_legacy_predicate(kind):
    from joint_kmmm.exact_costs import upper_float
    from joint_kmmm.oracles import coordination_lower_bound

    instance = tiny_instance(kind, 2)
    gamma = rational(instance.gamma)
    upper = [Q(7, 3)]
    segments = [(gamma, gamma, upper_float(upper[0]), 0.0)]
    pruner = DominancePruner(
        instance, BudgetDomain(gamma, gamma), "float", lambda: segments
    )
    for candidate in joint_candidates(instance):
        expected = (
            coordination_lower_bound(instance, candidate.alpha, candidate.theta)
            + float(gamma) * float(candidate.theta)
            > upper_float(upper[0]) + 1e-12
        )
        assert pruner(candidate) == expected
        # In-place witness changes must invalidate cached conversions.
        upper[0] -= Q(1, 17)
        segments[0] = (gamma, gamma, upper_float(upper[0]), 0.0)


def test_float_interval_checks_internal_knots(monkeypatch):
    from joint_kmmm.screening import FloatScreen

    monkeypatch.setattr(FloatScreen, "cheap_dominates", lambda *args: False)
    monkeypatch.setattr(FloatScreen, "structural_lower", lambda *args: 0.5)
    envelope = [(Q(0), Q(1), Q(0), Q(2)), (Q(1), Q(2), Q(2), Q(0))]
    pruner = DominancePruner(
        tiny_instance("selection", 2),
        BudgetDomain(Q(0), Q(2)),
        "float",
        lambda: envelope,
    )
    assert not pruner(Candidate(Q(0), Q(1), "test"))
    assert pruner.certificates == []


@pytest.mark.parametrize("schedule", ["serial", "batch", "async"])
@pytest.mark.parametrize(
    "kind", ["selection", "unconstrained_binary", "series_parallel_path"]
)
def test_float_curve_numeric_status_and_exact_reference(kind, schedule):
    instance = tiny_instance(kind, 2)
    reference = solve_curve(instance, pruning="exact")
    numeric = solve_curve(
        instance,
        pruning="float",
        schedule=schedule,
        workers=1 if schedule == "serial" else 2,
        batch_size=4,
        async_window=4,
        prune_batch_size=2,
    )
    assert numeric["status"] == "OPTIMAL_TOL" and numeric["curve_complete"]
    assert (
        not numeric["exact_certificate"]
        and numeric["curve_accuracy"] == "numerical_tolerance"
    )
    points = {Q(p) for curve in (reference, numeric) for p in curve["breakpoints"]}
    points |= {(a + b) / 2 for a, b in zip(sorted(points), sorted(points)[1:])}
    assert all(
        evaluate_curve(numeric, p) == evaluate_curve(reference, p) for p in points
    )
    assert (
        numeric["candidate_count"]
        == numeric["candidate_pruned"]
        + numeric["oracle_submitted"]
        + numeric["candidate_not_submitted"]
    )


def test_mode_aliases_point_upper_policy_and_manifest_identity(tmp_path):
    instance = tiny_instance("selection", 2)
    legacy = solve(instance, "joint_par", pruning="point")
    numeric = solve(instance, "joint_par", pruning="float")
    for key in (
        "exact_incumbent_parameter_value",
        "state",
        "candidate_pruned",
        "oracle_submitted",
        "upper_initialization",
        "upper_update_policy",
        "pruning_comparison",
    ):
        assert legacy[key] == numeric[key]
    assert (
        numeric["pruning_arithmetic"] == "float"
        and numeric["pruning_domain"] == "singleton"
    )
    assert not numeric["symbolic_certificate"]
    path = tmp_path / "instance.json"
    atomic_json(path, instance.to_dict())
    numeric_task = prepare_task(
        {
            "instance": str(path),
            "algorithm": "joint_par",
            "kind": "curve",
            "pruning": "float",
        },
        {},
    )
    exact_task = prepare_task(
        {
            "instance": str(path),
            "algorithm": "joint_par",
            "kind": "curve",
            "pruning": "exact",
        },
        {},
    )
    assert numeric_task["task_id"] != exact_task["task_id"]
    assert numeric_task["identity"]["pruning_arithmetic"] == "float"
    with pytest.raises(ValueError):
        solve(instance, "cg21", pruning="float")
    with pytest.raises(ValueError):
        solve_curve(instance, "cg21", pruning="float")


@pytest.mark.parametrize("kind", ["point", "curve"])
def test_certificate_serialization_is_in_total_wall_time(monkeypatch, kind):
    import time

    original = DominancePruner.accepted_certificates

    def delayed(self, *args):
        time.sleep(0.03)
        return original(self, *args)

    monkeypatch.setattr(DominancePruner, "accepted_certificates", delayed)
    instance = tiny_instance("selection", 2)
    record = (
        solve(instance, "joint_par", pruning="exact")
        if kind == "point"
        else solve_curve(instance, pruning="exact")
    )
    assert record["pruning_serialization_seconds"] >= 0.03
    assert record["wall_seconds"] >= record["pruning_serialization_seconds"]
