"""Exact coordination arithmetic for the canonical, already-loaded instance.

Nominal coefficients mean Fraction(str(instance.c[i])), matching robust.py.
This does not claim to recover decimal digits lost by the JSON float loader.
Operation counts are arithmetic counts; integer bit costs are additional.
"""

from __future__ import annotations

from fractions import Fraction
from math import inf, lcm, nextafter

from .model import Instance, PolicyPair


def rational(value) -> Fraction:
    return value if isinstance(value, Fraction) else Fraction(str(value))


def upper_float(value: Fraction) -> float:
    """An outward conversion for a known rational upper bound."""
    result = float(value)
    if Fraction.from_float(result) < value:
        result = nextafter(result, inf)
    return result


def lower_float(value: Fraction) -> float:
    result = float(value)
    if Fraction.from_float(result) > value:
        result = nextafter(result, -inf)
    return result


def prepare_nominal_scaling(costs: tuple[float, ...]) -> tuple[tuple[int, ...], int]:
    """Canonical c_i = C_i / D, prepared once for an immutable Instance.c."""
    nominal = [rational(value) for value in costs]
    denominator = lcm(*(value.denominator for value in nominal))
    return tuple(
        value.numerator * (denominator // value.denominator) for value in nominal
    ), denominator


def coordination_scaling(instance: Instance, alpha: Fraction, theta: Fraction):
    """Shared exact scale and integer multipliers, with no per-item parsing.

    If c_i=C_i/Dc and P=lcm(den(alpha),den(theta)), the common scale is
    P*Dc. Nominal multipliers are alpha*P and (1-alpha)*P; deviation
    multipliers include Dc.
    """
    alpha, theta = rational(alpha), rational(theta)
    if not 0 <= alpha <= 1 or theta < 0:
        raise ValueError("coordination requires 0 <= alpha <= 1 and theta >= 0")
    nominal, nominal_denominator = instance._exact_nominal_scaling
    parameter_scale = lcm(alpha.denominator, theta.denominator)
    alpha_nominal = alpha.numerator * (parameter_scale // alpha.denominator)
    beta_nominal = parameter_scale - alpha_nominal
    scale = parameter_scale * nominal_denominator
    threshold = theta.numerator * (scale // theta.denominator)
    return (
        nominal,
        scale,
        alpha_nominal,
        beta_nominal,
        alpha_nominal * nominal_denominator,
        beta_nominal * nominal_denominator,
        threshold,
    )


def scaled_coordination_costs(
    instance: Instance, alpha: Fraction, theta: Fraction
) -> tuple[list[int], list[int], list[int], int]:
    nominal, scale, an, bn, ad, bd, threshold = coordination_scaling(
        instance, alpha, theta
    )
    a, b, penalty = [], [], []
    for ci, di in zip(nominal, instance.d):
        da, db, total = ad * di - threshold, bd * di - threshold, scale * di - threshold
        ha = da if da > 0 else 0
        hb = db if db > 0 else 0
        interaction = (total if total > 0 else 0) - ha - hb
        if interaction < 0:
            raise ArithmeticError("negative exact coordination interaction")
        a.append(an * ci + ha)
        b.append(bn * ci + hb)
        penalty.append(interaction)
    return a, b, penalty, scale


def scaled_pair_value(
    a: list[int], b: list[int], penalty: list[int], pair: PolicyPair
) -> int:
    x, y = pair
    return sum(a[i] for i in x) + sum(b[i] for i in y) + sum(penalty[i] for i in x & y)


def exact_pair_value(
    instance: Instance, alpha: Fraction, theta: Fraction, pair: PolicyPair
) -> Fraction:
    a, b, penalty, scale = scaled_coordination_costs(instance, alpha, theta)
    return Fraction(scaled_pair_value(a, b, penalty, pair), scale)
