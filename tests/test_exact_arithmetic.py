import random
from fractions import Fraction as Q
from itertools import combinations, product

import pytest

from joint_kmmm.candidates import Candidate
from joint_kmmm.curve import CurveLine, evaluate_curve, lower_envelope, solve_curve
from joint_kmmm.model import Instance
from joint_kmmm.oracles import (
    _integer_order_statistic,
    selection_paper_oracle,
    series_parallel_path_oracle,
    unconstrained_binary_oracle,
)
from joint_kmmm.robust import robust_value


def policies(instance):
    if instance.problem_type == "selection":
        return [frozenset(c) for c in combinations(range(instance.n), instance.p)]
    if instance.problem_type == "unconstrained_binary":
        return [
            frozenset(i for i in range(instance.n) if mask >> i & 1)
            for mask in range(1 << instance.n)
        ]

    def paths(node):
        if node["type"] == "edge":
            return [frozenset({node["edge"]})]
        children = [paths(child) for child in node["children"]]
        if node["type"] == "parallel":
            return [path for child in children for path in child]
        return [frozenset().union(*choice) for choice in product(*children)]

    return paths(instance.sp_tree)


def direct_coord(instance, pair, alpha, theta):
    # Independent original hinge formula, not coordination_costs/exact_costs.
    x, y = pair
    return sum(
        Q(str(ci)) * (alpha * (i in x) + (1 - alpha) * (i in y))
        + max(Q(0), di * (alpha * (i in x) + (1 - alpha) * (i in y)) - theta)
        for i, (ci, di) in enumerate(zip(instance.c, instance.d))
    )


def tiny_instance(kind, seed):
    rng = random.Random(701 + seed)
    data = {
        "id": f"{kind}_{seed}",
        "problem_type": kind,
        "Gamma": 0.5,
        "c": [rng.randint(-4, 9) for _ in range(4)],
        "d": [rng.randint(0, 8) for _ in range(4)],
        "p": seed % 5,
    }
    if kind == "series_parallel_path":
        data["sp_tree"] = {
            "type": "series",
            "children": [
                {
                    "type": "parallel",
                    "children": [{"type": "edge", "edge": i} for i in (0, 1)],
                },
                {
                    "type": "parallel",
                    "children": [{"type": "edge", "edge": i} for i in (2, 3)],
                },
            ],
        }
    return Instance.from_dict(data)


@pytest.mark.parametrize(
    "kind,oracle",
    [
        ("selection", selection_paper_oracle),
        ("unconstrained_binary", unconstrained_binary_oracle),
        ("series_parallel_path", series_parallel_path_oracle),
    ],
)
@pytest.mark.parametrize("seed", range(5))
def test_exact_oracles_against_original_hinge(kind, oracle, seed):
    instance = tiny_instance(kind, seed)
    feasible = policies(instance)
    for alpha, theta in ((Q(0), Q(0)), (Q(1, 2), Q(1, 3)), (Q(2, 7), Q(9, 5))):
        result = oracle(instance, alpha, theta)
        truth = min(
            direct_coord(instance, pair, alpha, theta)
            for pair in product(feasible, repeat=2)
        )
        assert result.exact_value == truth
        assert direct_coord(instance, result.pair, alpha, theta) == truth
        assert (
            Q.from_float(result.lower_bound)
            <= truth
            <= Q.from_float(result.upper_bound)
        )
        if kind == "selection":
            v1, v2 = Q(result.diagnostics["v1"]), Q(result.diagnostics["v2"])
            dual = instance.p * (v1 + v2)
            for i, (ci, di) in enumerate(zip(instance.c, instance.d)):
                ai = alpha * Q(str(ci)) + max(Q(0), alpha * di - theta)
                bi = (1 - alpha) * Q(str(ci)) + max(Q(0), (1 - alpha) * di - theta)
                pi = (
                    max(Q(0), di - theta)
                    - max(Q(0), alpha * di - theta)
                    - max(Q(0), (1 - alpha) * di - theta)
                )
                dual += min(Q(0), ai - v1, bi - v2, ai + bi + pi - v1 - v2)
            assert dual == truth


@pytest.mark.parametrize(
    "costs",
    [[10**12, 10**12 + 0.25, 10**12 + 0.5], [0, 1e-13, 2e-13], [1.1, -2.3, 5.7]],
)
def test_selection_old_near_breakpoint_counterexample(costs):
    instance = Instance.from_dict({"c": costs, "d": [0] * 3, "p": 2, "Gamma": 0})
    result = selection_paper_oracle(instance, Q(1, 2), Q(0))
    assert result.exact_value == sum(sorted(Q(str(ci)) for ci in costs)[:2])
    assert direct_coord(instance, result.pair, Q(1, 2), Q(0)) == result.exact_value


def test_big_integer_linear_selection():
    data = [(1 << 120) + ((i * 31) % 107) for i in range(107)]
    for index in (0, 1, 53, 106):
        assert _integer_order_statistic(data, index) == sorted(data)[index]


def test_sp_deep_tree_and_linear_trace_work():
    tree = {"type": "edge", "edge": 0}
    m = 1200
    for i in range(1, m):
        tree = {"type": "series", "children": [tree, {"type": "edge", "edge": i}]}
    instance = Instance.from_dict(
        {
            "problem_type": "series_parallel_path",
            "sp_tree": tree,
            "c": [1] * m,
            "d": [0] * m,
            "Gamma": 0,
        }
    )
    result = series_parallel_path_oracle(instance, Q(1, 2), Q(0))
    assert result.exact_value == m
    assert result.pair == (frozenset(range(m)),) * 2
    assert result.diagnostics["dp_nodes"] == 2 * m - 1
    assert result.diagnostics["trace_nodes"] <= 4 * m


@pytest.mark.parametrize("leaves", [[0, 0], [0, 1]])
def test_sp_rejects_duplicate_or_missing_edges(leaves):
    with pytest.raises(ValueError):
        Instance.from_dict(
            {
                "problem_type": "series_parallel_path",
                "c": [1] * 3,
                "d": [0] * 3,
                "sp_tree": {
                    "type": "series",
                    "children": [{"type": "edge", "edge": edge} for edge in leaves],
                },
            }
        )


@pytest.mark.parametrize(
    "kind", ["selection", "unconstrained_binary", "series_parallel_path"]
)
def test_complete_curves_vs_policy_truth_and_cg21(kind):
    instance = tiny_instance(kind, 2)
    raw = solve_curve(instance, gamma_max=5, pruning="none")
    pruned = solve_curve(instance, gamma_max=5, pruning="interval", prune_batch_size=1)
    cg = solve_curve(instance, "cg21", gamma_max=5)
    feasible = policies(instance)
    knots = {Q(point) for curve in (raw, pruned, cg) for point in curve["breakpoints"]}
    knots |= {Q(1, 3), Q(1, 2), Q(4, 3), Q(3), Q(5)}
    knots |= {
        (left + right) / 2 for left, right in zip(sorted(knots), sorted(knots)[1:])
    }
    for gamma in knots:
        data = instance.to_dict()
        data["Gamma"] = float(gamma)
        at_gamma = Instance.from_dict(data)
        # robust_value uses canonical loaded decimal Gamma; exact fractions
        # used by curve must match that convention for this independent truth.
        canonical = Q(str(at_gamma.gamma))
        truth = min(
            robust_value(at_gamma, pair) for pair in product(feasible, repeat=2)
        )
        for curve in (raw, pruned, cg):
            assert curve["curve_complete"]
            assert evaluate_curve(curve, canonical) == truth
        for segment in raw["segments"]:
            if Q(segment["gamma_start"]) <= canonical <= Q(segment["gamma_end"]):
                pair = tuple(frozenset(segment["state"][key]) for key in ("x", "y"))
                assert robust_value(at_gamma, pair) == truth
    assert pruned["oracle_calls"] <= raw["oracle_calls"]


def test_hull_exact_crossings_and_zero_width_interval():
    pair = frozenset(), frozenset()
    lines = [
        CurveLine(Candidate(Q(0), Q(slope), "test"), Q(intercept), pair)
        for intercept, slope in ((0, 3), (1, 1), (3, 0), (5, 1))
    ]
    hull = lower_envelope(lines, Q(0), Q(5))
    assert [(left, right) for left, right, _ in hull] == [
        (Q(0), Q(1, 2)),
        (Q(1, 2), Q(2)),
        (Q(2), Q(5)),
    ]
    assert len(lower_envelope(lines, Q(1), Q(1))) == 1


def test_incomplete_curve_never_certifies():
    curve = solve_curve(tiny_instance("selection", 1), limit_seconds=0)
    assert curve["status"] == "TIME_LIMIT"
    assert not curve["exact_certificate"]
    with pytest.raises(ValueError):
        evaluate_curve(curve, 0)
    with pytest.raises(ValueError):
        solve_curve(tiny_instance("selection", 1), "cg21", pruning="interval")


def test_curve_breakpoints_do_not_imply_policy_changes():
    instance = Instance.from_dict({"c": [0, 0], "d": [2, 1], "p": 2, "Gamma": 0})
    curve = solve_curve(instance, gamma_max=3)
    assert curve["segment_count"] == 3
    assert curve["internal_breakpoints"] == ["1", "2"]
    assert len(curve["policy_intervals"]) == 1
    assert curve["policy_switches"] == []
