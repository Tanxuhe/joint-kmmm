from __future__ import annotations

import random
from fractions import Fraction
from itertools import product
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]

from joint_kmmm.costs import coordination_costs
from joint_kmmm.model import Instance
from joint_kmmm.oracles import (
    selection_paper_oracle,
    selection_reference_oracle,
    series_parallel_path_oracle,
    unconstrained_binary_oracle,
)


def brute_selection(instance, alpha, theta):
    a, b, pi = coordination_costs(instance, alpha, theta)
    n, p = instance.n, instance.p
    subsets = [
        frozenset(i for i in range(n) if mask >> i & 1)
        for mask in range(1 << n)
        if mask.bit_count() == p
    ]
    best = None
    for x in subsets:
        for y in subsets:
            value = sum(
                (a[i] if i in x else 0.0)
                + (b[i] if i in y else 0.0)
                + (pi[i] if i in x and i in y else 0.0)
                for i in range(n)
            )
            if best is None or value < best[0]:
                best = (value, x, y)
    assert best is not None
    return best


@pytest.mark.parametrize("n,p", [(1, 0), (1, 1), (4, 1), (5, 2), (6, 3)])
def test_selection_oracle_matches_bruteforce(n, p):
    rng = random.Random(1000 + n * 10 + p)
    instance = Instance.from_dict(
        {
            "id": f"selection_{n}_{p}",
            "problem_type": "selection",
            "n": n,
            "p": p,
            "Gamma": 1.5,
            "c": [rng.randint(1, 20) for _ in range(n)],
            "d": [rng.randint(0, 30) for _ in range(n)],
        }
    )
    for alpha, theta in (
        (Fraction(0), Fraction(0)),
        (Fraction(1, 2), Fraction(3)),
        (Fraction(1, 3), Fraction(7)),
    ):
        expected, x, y = brute_selection(instance, alpha, theta)
        result = selection_paper_oracle(instance, alpha, theta)
        reference = selection_reference_oracle(instance, alpha, theta)
        assert result.value == pytest.approx(expected, abs=1e-8)
        assert reference.value == pytest.approx(expected, abs=1e-8)
        assert result.pair[0] == reference.pair[0] or result.value == pytest.approx(
            reference.value, abs=1e-8
        )
        assert len(result.pair[0]) == p
        assert len(result.pair[1]) == p


def test_unconstrained_oracle_is_elementwise():
    instance = Instance.from_dict(
        {
            "id": "free",
            "problem_type": "unconstrained_binary",
            "Gamma": 1,
            "c": [-2, 3, -1, 5],
            "d": [4, 2, 0, 3],
        }
    )
    alpha, theta = Fraction(1, 3), Fraction(1)
    a, b, pi = coordination_costs(instance, alpha, theta)
    expected = sum(min(0.0, ai, bi, ai + bi + pp) for ai, bi, pp in zip(a, b, pi))
    result = unconstrained_binary_oracle(instance, alpha, theta)
    assert result.value == pytest.approx(expected, abs=1e-10)


def _paths(node):
    if node["type"] == "edge":
        return [frozenset({int(node["edge"])})]
    children = [_paths(child) for child in node["children"]]
    if node["type"] == "series":
        result = [frozenset()]
        for child_paths in children:
            result = [left | right for left in result for right in child_paths]
        return result
    return [path for child_paths in children for path in child_paths]


def test_series_parallel_oracle_matches_path_pair_enumeration():
    tree = {
        "type": "parallel",
        "children": [
            {
                "type": "series",
                "children": [{"type": "edge", "edge": 0}, {"type": "edge", "edge": 1}],
            },
            {
                "type": "series",
                "children": [{"type": "edge", "edge": 2}, {"type": "edge", "edge": 3}],
            },
            {"type": "edge", "edge": 4},
        ],
    }
    instance = Instance.from_dict(
        {
            "id": "sp",
            "problem_type": "series_parallel_path",
            "Gamma": 1,
            "c": [2, 5, 3, 4, 8],
            "d": [3, 1, 6, 2, 4],
            "sp_tree": tree,
        }
    )
    alpha, theta = Fraction(1, 3), Fraction(2)
    a, b, pi = coordination_costs(instance, alpha, theta)
    paths = _paths(tree)
    best = None
    for x, y in product(paths, repeat=2):
        value = sum(
            (a[i] if i in x else 0.0)
            + (b[i] if i in y else 0.0)
            + (pi[i] if i in x and i in y else 0.0)
            for i in range(instance.n)
        )
        if best is None or value < best:
            best = value
    result = series_parallel_path_oracle(instance, alpha, theta)
    assert result.value == pytest.approx(best, abs=1e-10)
    assert result.pair[0] in paths
    assert result.pair[1] in paths
