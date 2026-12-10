"""One dominance framework with scalar and piecewise-linear upper witnesses."""

from __future__ import annotations

import time
from dataclasses import dataclass
from fractions import Fraction

from .exact_costs import rational


def pruning_arithmetic(mode):
    """Canonical arithmetic, with legacy point/interval aliases retained."""
    aliases = {
        "none": "none",
        "float": "float",
        "exact": "exact",
        "point": "float",
        "interval": "exact",
    }
    if mode not in aliases:
        raise ValueError(
            "pruning must be none, float or exact (legacy point/interval supported)"
        )
    return aliases[mode]


@dataclass(frozen=True)
class BudgetDomain:
    lower: Fraction
    upper: Fraction

    def __post_init__(self):
        if not 0 <= self.lower <= self.upper:
            raise ValueError("invalid budget domain")

    @property
    def is_point(self):
        return self.lower == self.upper


def dominates(lower, slope, segments, *, strict=False, margin=0):
    """Caller supplies a gap-free upper witness over its complete domain.

    A segment is (left,right,intercept,slope). A point uses one constant segment.
    The strict comparison preserves the legacy expression left > right + 1e-12.
    """
    if not segments:
        return False
    for left, right, intercept, upper_slope in segments:
        endpoints = (left,) if left == right else (left, right)
        for gamma in endpoints:
            candidate = lower + gamma * slope
            upper = intercept + gamma * upper_slope
            if strict:
                if not candidate > upper + margin:
                    return False
            elif not candidate >= upper:
                return False
    return True


class DominancePruner:
    def __init__(self, instance, domain, mode, upper_segments):
        arithmetic = pruning_arithmetic(mode)
        if mode == "point" and not domain.is_point:
            raise ValueError(
                "legacy point alias is singleton-only; use float for an interval"
            )
        self.instance, self.domain, self.mode = instance, domain, arithmetic
        self.upper_segments = upper_segments
        self.bound_calls = 0
        self.bound_seconds = self.check_seconds = 0.0
        self.certificates = []
        self._segment_key = self._numeric_segments = None
        self._float_screen = None
        self.screening_candidates = self.screening_no_witness = 0
        self.cheap_calls = self.cheap_pruned = self.structural_pruned = (
            self.numeric_kept
        ) = 0
        self.setup_seconds = self.cheap_seconds = self.structural_seconds = 0.0

    def screening_metrics(self):
        return {
            "screening_strategy": "staged_float_v1"
            if self.mode == "float"
            else self.mode,
            "screening_candidates": self.screening_candidates,
            "screening_no_witness": self.screening_no_witness,
            "screening_cheap_calls": self.cheap_calls,
            "screening_cheap_pruned_attempts": self.cheap_pruned,
            "screening_structural_calls": self.bound_calls,
            "screening_structural_pruned_attempts": self.structural_pruned,
            "screening_numeric_kept": self.numeric_kept,
            "screening_setup_seconds": self.setup_seconds,
            "screening_cheap_seconds": self.cheap_seconds,
            "screening_structural_seconds": self.structural_seconds,
            "screening_count_semantics": "attempted checks; a check finishing after deadline is not accepted pruning",
        }

    def accepted_certificates(self, candidates, statuses):
        if not self.certificates:
            return []
        accepted = {
            (candidate.alpha, candidate.theta)
            for candidate, status in zip(candidates, statuses)
            if status == "pruned"
        }
        return [
            {key: str(value) for key, value in item.items()}
            for item in self.certificates
            if (rational(item["alpha"]), rational(item["theta"])) in accepted
        ]

    def __call__(self, candidate):
        if self.mode == "none":
            return False
        self.screening_candidates += 1
        segments = self.upper_segments()
        if not segments:
            self.screening_no_witness += 1
            return False
        if self.mode == "float":
            return self._floating(candidate, segments)
        # A missing part of the domain must never be silently treated as proved.
        if segments[0][0] != self.domain.lower or segments[-1][1] != self.domain.upper:
            raise ArithmeticError(
                "upper witness does not cover the complete budget domain"
            )
        if any(a[1] != b[0] for a, b in zip(segments, segments[1:])):
            raise ArithmeticError("upper witness has a gap")
        if any(left > right for left, right, _, _ in segments):
            raise ArithmeticError("upper witness contains a reversed segment")
        begin = time.perf_counter()
        from .oracles import exact_coordination_lower_bound

        lower = exact_coordination_lower_bound(
            self.instance, candidate.alpha, candidate.theta
        )
        elapsed = time.perf_counter() - begin
        self.bound_seconds += elapsed
        self.structural_seconds += elapsed
        self.bound_calls += 1
        begin = time.perf_counter()
        prune = dominates(lower, candidate.theta, segments)
        if prune:
            gap = min(
                lower + gamma * candidate.theta - (intercept + gamma * slope)
                for left, right, intercept, slope in segments
                for gamma in ((left,) if left == right else (left, right))
            )
            # Defer textual serialization until the accepted result is returned.
            self.certificates.append(
                {
                    "alpha": candidate.alpha,
                    "theta": candidate.theta,
                    "lower_bound": lower,
                    "minimum_margin": gap,
                }
            )
        self.check_seconds += time.perf_counter() - begin
        self.structural_pruned += prune
        return prune

    def _floating(self, candidate, segments):
        if self._float_screen is None:
            begin = time.perf_counter()
            from .screening import FloatScreen

            self._float_screen = FloatScreen(self.instance)
            elapsed = time.perf_counter() - begin
            self.setup_seconds += elapsed
            self.bound_seconds += elapsed
        begin = time.perf_counter()
        key = tuple(tuple(segment) for segment in segments)
        if key != self._segment_key:
            if key[0][0] != self.domain.lower or key[-1][1] != self.domain.upper:
                raise ArithmeticError(
                    "upper witness does not cover the complete budget domain"
                )
            if any(a[1] != b[0] for a, b in zip(key, key[1:])):
                raise ArithmeticError("upper witness has a gap")
            if any(left > right for left, right, _, _ in key):
                raise ArithmeticError("upper witness contains a reversed segment")
            numeric = [tuple(float(value) for value in segment) for segment in key]
            self._float_screen.set_witness(key)
            self._segment_key, self._numeric_segments = key, numeric
        self.check_seconds += time.perf_counter() - begin
        begin = time.perf_counter()
        early = self._float_screen.cheap_dominates(candidate.alpha, candidate.theta)
        elapsed = time.perf_counter() - begin
        self.cheap_seconds += elapsed
        self.bound_seconds += elapsed
        self.cheap_calls += 1
        if early:
            self.cheap_pruned += 1
            return True
        begin = time.perf_counter()
        lower = self._float_screen.structural_lower(candidate.alpha, candidate.theta)
        elapsed = time.perf_counter() - begin
        self.structural_seconds += elapsed
        self.bound_seconds += elapsed
        self.bound_calls += 1
        if lower is None:
            self.numeric_kept += 1
            return False
        begin = time.perf_counter()
        prune = dominates(
            lower,
            float(candidate.theta),
            self._numeric_segments,
            strict=True,
            margin=1e-12,
        )
        self.check_seconds += time.perf_counter() - begin
        self.structural_pruned += prune
        return prune
