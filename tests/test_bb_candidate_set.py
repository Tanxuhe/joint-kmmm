from __future__ import annotations

from fractions import Fraction
from itertools import product
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

from joint_kmmm.baselines import _alpha_events
from joint_kmmm.model import Instance


def _dam_formula(deviations: list[int]) -> set[Fraction]:
    values = {Fraction(0), Fraction(1, 2)}
    for h in range(len(deviations)):
        for l in range(h + 1, len(deviations)):
            dh, dl = Fraction(deviations[h]), Fraction(deviations[l])
            for xh1, xh2, xl1, xl2 in product((0, 1), repeat=4):
                denominator = dh * (xh1 - xh2) - dl * (xl1 - xl2)
                if denominator:
                    alpha = (dl * xl2 - dh * xh2) / denominator
                    if Fraction(0) <= alpha <= Fraction(1, 2):
                        values.add(alpha)
    return values


def test_bb_alpha_events_are_dam21_dividing_constraints():
    deviations = [1, 2, 3, 7]
    instance = Instance.from_dict(
        {
            "id": "dam_candidate_set",
            "problem_type": "selection",
            "n": 4,
            "p": 2,
            "Gamma": 1,
            "c": [1, 2, 3, 4],
            "d": deviations,
        }
    )
    expected = _dam_formula(deviations)
    assert [float(value) for value in sorted(expected)] == _alpha_events(instance)
