import math
import random
from fractions import Fraction as Q

import pytest
from test_exact_arithmetic import tiny_instance

from joint_kmmm.candidates import joint_candidates
from joint_kmmm.curve import solve_curve
from joint_kmmm.model import Instance
from joint_kmmm.oracles import coordination_lower_bound
from joint_kmmm.screening import FloatScreen
from joint_kmmm.solve import solve


@pytest.mark.parametrize(
    "kind", ["selection", "unconstrained_binary", "series_parallel_path"]
)
@pytest.mark.parametrize("seed", [2, 7, 13])
def test_vectorized_bound_retains_reference_value(kind, seed):
    instance = tiny_instance(kind, seed)
    screen = FloatScreen(instance)
    for candidate in joint_candidates(instance):
        assert screen.structural_lower(
            candidate.alpha, candidate.theta
        ) == coordination_lower_bound(instance, candidate.alpha, candidate.theta)


@pytest.mark.parametrize("kind", ["selection", "unconstrained_binary"])
def test_random_large_decimal_and_near_breakpoint_bounds(kind):
    rng = random.Random(1326)
    for n in (1, 7, 40, 160):
        c = [
            rng.choice([1e30, -1e30, 1e-25, -1e-25, rng.uniform(-100, 100)])
            for _ in range(n)
        ]
        d = [rng.randrange(100) for _ in range(n)]
        for p in {0, n // 2, n} if kind == "selection" else {0}:
            instance = Instance.from_dict(
                {"problem_type": kind, "c": c, "d": d, "p": p}
            )
            screen = FloatScreen(instance)
            for alpha in (Q(0), Q(1, 3), Q(1, 2), Q(1)):
                for theta in (
                    Q(0),
                    alpha * d[-1],
                    alpha * d[-1] + Q(1, 10**18),
                    Q(100),
                ):
                    assert screen.structural_lower(
                        alpha, theta
                    ) == coordination_lower_bound(instance, alpha, theta)


def test_deep_and_multiway_sp_screen_is_iterative_and_ordered():
    tree = {"type": "edge", "edge": 0}
    for edge in range(1, 1300):
        tree = {
            "type": "series" if edge % 2 else "parallel",
            "children": [tree, {"type": "edge", "edge": edge}],
        }
    instance = Instance.from_dict(
        {
            "problem_type": "series_parallel_path",
            "c": [1.0] * 1300,
            "d": [2] * 1300,
            "sp_tree": tree,
        }
    )
    screen = FloatScreen(instance)
    assert math.isfinite(screen.structural_lower(Q(1, 3), Q(1, 2)))
    multi = Instance.from_dict(
        {
            "problem_type": "series_parallel_path",
            "c": [1e20, -1e20, 2.0, 3.0],
            "d": [1, 2, 3, 4],
            "sp_tree": {
                "type": "series",
                "children": [{"type": "edge", "edge": i} for i in range(4)],
            },
        }
    )
    screen = FloatScreen(multi)
    for candidate in joint_candidates(multi):
        assert screen.structural_lower(
            candidate.alpha, candidate.theta
        ) == coordination_lower_bound(multi, candidate.alpha, candidate.theta)


def test_cheap_interval_proof_checks_internal_knots_and_inplace_changes():
    instance = Instance.from_dict(
        {"problem_type": "selection", "p": 1, "c": [0.0], "d": [3]}
    )
    screen = FloatScreen(instance)
    segments = [(Q(0), Q(1), Q(-1), Q(3)), (Q(1), Q(2), Q(3), Q(-1))]
    screen.set_witness(segments)
    # At outer endpoints 0+Gamma dominates; the internal point Gamma=1 fails.
    assert not screen.cheap_dominates(Q(1, 2), Q(1))
    segments[0] = (Q(0), Q(1), Q(-2), Q(0))
    segments[1] = (Q(1), Q(2), Q(-2), Q(0))
    screen.set_witness(segments)
    assert screen.cheap_dominates(Q(1, 2), Q(1))


@pytest.mark.parametrize(
    "kind", ["selection", "unconstrained_binary", "series_parallel_path"]
)
def test_cheap_acceptance_implies_exact_nominal_endpoint_inequality(kind):
    instance = tiny_instance(kind, 7)
    screen = FloatScreen(instance)
    # Exact nominal cost prepared independently from the scalar coefficients.
    from joint_kmmm.robust import nominal_pair

    pair = nominal_pair(instance)
    nominal = sum(Q(str(instance.c[i])) for i in pair[0])
    segments = [
        (Q(0), Q(1, 3), nominal - 1, Q(0)),
        (Q(1, 3), Q(3, 2), nominal - 1, Q(0)),
    ]
    screen.set_witness(segments)
    for candidate in joint_candidates(instance):
        if screen.cheap_dominates(candidate.alpha, candidate.theta):
            assert all(
                nominal + gamma * candidate.theta > intercept + gamma * slope
                for left, right, intercept, slope in segments
                for gamma in (left, right)
            )


def test_pruning_disabled_and_cg21_never_prepare_screen(monkeypatch):
    import joint_kmmm.screening as module

    def forbidden(*args):
        raise AssertionError("floating screen prepared by disabled pruning")

    monkeypatch.setattr(module, "FloatScreen", forbidden)
    instance = tiny_instance("selection", 2)
    for algorithm in ("joint_par", "cg21"):
        assert solve(instance, algorithm, pruning="none")["status"] == "OPTIMAL_TOL"
        assert (
            solve_curve(instance, algorithm, pruning="none")["status"]
            == "OPTIMAL_EXACT"
        )


def test_numeric_overflow_keeps_candidate_instead_of_pruning():
    instance = Instance.from_dict(
        {"problem_type": "unconstrained_binary", "c": [-1e308, -1e308], "d": [0, 0]}
    )
    screen = FloatScreen(instance)
    assert screen.nominal_lower is None
    assert screen.structural_lower(Q(1, 2), Q(0)) is None
    assert not screen.cheap_dominates(Q(1, 2), Q(0))


def test_staged_screening_counts_and_old_float_alias():
    instance = tiny_instance("selection", 2)
    first = solve(instance, "joint_par", pruning="float")
    alias = solve(instance, "joint_par", pruning="point")
    assert (
        first["exact_incumbent_parameter_value"]
        == alias["exact_incumbent_parameter_value"]
    )
    assert first["screening_strategy"] == "staged_float_v1"
    assert first["screening_cheap_calls"] == first["candidate_count"]
    assert (
        first["screening_cheap_calls"]
        == first["screening_cheap_pruned_attempts"]
        + first["screening_structural_calls"]
    )
    assert (
        first["candidate_pruned"]
        == first["screening_cheap_pruned_attempts"]
        + first["screening_structural_pruned_attempts"]
    )
    assert first["bound_calls"] == first["screening_structural_calls"]
    assert first["lower_bound_seconds"] == pytest.approx(
        first["screening_setup_seconds"]
        + first["screening_cheap_seconds"]
        + first["screening_structural_seconds"]
    )
