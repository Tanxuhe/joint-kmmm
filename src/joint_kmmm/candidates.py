from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from math import gcd

from .model import Instance


@dataclass(frozen=True, order=True)
class Candidate:
    alpha: Fraction
    theta: Fraction
    source: str

    def as_dict(self) -> dict[str, object]:
        return {
            "alpha": str(self.alpha),
            "theta": str(self.theta),
            "source": self.source,
        }


def _deviations(instance: Instance) -> list[Fraction]:
    return sorted({Fraction(0), *(Fraction(v) for v in instance.d)})


def joint_candidates(instance: Instance) -> list[Candidate]:
    """Enumerate the joint candidate vertices in Proposition 3.3."""
    values = sorted({0, *instance.d})
    if not values:
        return []
    # Store reduced integer 4-tuples (a_num, a_den, t_num, t_den).
    raw: set[tuple[int, int, int, int]] = set()
    for s in values:
        raw.add((0, 1, s, 1))
        raw.add((1, 2, s, 1))
        if s & 1:
            raw.add((1, 2, s, 2))
        else:
            raw.add((1, 2, s >> 1, 1))
    for s in values:
        two_s = s << 1
        for t in values:
            if t:
                if two_s <= t:
                    g = gcd(s, t)
                    raw.add((s // g, t // g, s, 1))
                elif s <= t:
                    # 1 - s/t = (t - s)/t in [0, 1/2] <=> t <= 2s <= 2t
                    num = t - s
                    g = gcd(num, t)
                    raw.add((num // g, t // g, s, 1))
            if t <= s:
                den = s + t
                if den:
                    ga = gcd(t, den)
                    st = s * t
                    gt = gcd(st, den)
                    raw.add((t // ga, den // ga, st // gt, den // gt))
    points = sorted((Fraction(an, ad), Fraction(tn, td)) for an, ad, tn, td in raw)
    return [Candidate(a, t, "joint") for a, t in points]


def order_joint_candidates(candidates: list[Candidate]) -> list[Candidate]:
    """Spine-first ordering of W_2 for tighter early incumbent and upper envelope.

    Evaluates the symmetric alpha=1/2 spine first, then the classical-robust
    alpha=0 spine, and finally interior candidates ordered from alpha=1/2
    downward toward 0. Preserves the exact candidate set without omitting points.
    """
    half = Fraction(1, 2)
    zero = Fraction(0)
    spine_half: list[Candidate] = []
    spine_zero: list[Candidate] = []
    interior: list[Candidate] = []
    for cand in candidates:
        if cand.alpha == half:
            spine_half.append(cand)
        elif cand.alpha == zero:
            spine_zero.append(cand)
        else:
            interior.append(cand)
    spine_half.sort(key=lambda c: c.theta)
    spine_zero.sort(key=lambda c: c.theta)
    interior.sort(key=lambda c: (-c.alpha, c.theta))
    return spine_half + spine_zero + interior


def cg21_alphas(instance: Instance) -> list[Fraction]:
    """Independent CG21 alpha candidate generation."""
    values = _deviations(instance)
    half = Fraction(1, 2)
    alphas: set[Fraction] = {Fraction(0), half}
    for s in values:
        for t in values:
            if t:
                alphas.add(s / t)
                alphas.add(1 - s / t)
            if s + t:
                alphas.add(t / (s + t))
    return sorted(a for a in alphas if Fraction(0) <= a <= half)


def cg21_candidates(instance: Instance) -> list[Candidate]:
    values = _deviations(instance)
    dmax = max(values, default=Fraction(0))
    out: list[Candidate] = []
    for alpha in cg21_alphas(instance):
        theta_values: set[Fraction] = {Fraction(0)}
        for d in values:
            theta_values.update((d, alpha * d, (1 - alpha) * d))
        out.extend(
            Candidate(alpha, theta, "cg21")
            for theta in sorted(theta_values)
            if theta <= dmax
        )
    return out
