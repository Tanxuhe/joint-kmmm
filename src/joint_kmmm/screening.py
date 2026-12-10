"""Compute safe nominal and separable structural lower bounds as in Equation (27)."""

from __future__ import annotations

import math
from fractions import Fraction

import numpy as np

from .costs import knapsack_lp_lower_bound
from .exact_costs import lower_float, upper_float


class FloatScreen:
    def __init__(self, instance):
        self.instance = instance
        self.kind, self.p = instance.problem_type, instance.p
        self.weights = instance.weights
        self.capacity = instance.capacity
        self.instructions = []
        if self.kind == "series_parallel_path":
            self._compile_tree(instance.sp_tree)
        self.endpoints = []
        self.nominal_lower = None
        self.c = self.d = None
        try:
            self.c = np.asarray(instance.c, dtype=np.float64)
            self.d = np.asarray(instance.d, dtype=np.float64)
            if not np.isfinite(self.c).all() or not np.isfinite(self.d).all():
                self.c = self.d = None
            coefficients, denominator = instance._exact_nominal_scaling
            if self.kind == "selection":
                nominal = Fraction(sum(sorted(coefficients)[: self.p]), denominator)
            elif self.kind == "unconstrained_binary":
                nominal = Fraction(
                    sum(value for value in coefficients if value < 0), denominator
                )
            elif self.kind == "min_knapsack":
                from .oracles import _exact_knapsack_lp

                assert self.weights is not None
                nominal = (
                    _exact_knapsack_lp(coefficients, self.weights, self.capacity)
                    / denominator
                )
            else:
                nominal_int, _ = self._path_minima(coefficients, coefficients)
                nominal = Fraction(nominal_int, denominator)
            self.nominal_lower = lower_float(nominal)
        except (OverflowError, ValueError):
            # Keeping candidates is safe when a floating representation fails.
            self.nominal_lower = None

    def _compile_tree(self, root):
        if root is None:
            raise ValueError("missing SP decomposition")
        indices = {}
        stack = [(root, False)]
        while stack:
            node, ready = stack.pop()
            if node["type"] == "edge":
                operation = (0, int(node["edge"]), 0)
            elif ready:
                children = tuple(indices.pop(id(child)) for child in node["children"])
                series = node["type"] == "series"
                operation = (
                    ((1 if series else 2), *children)
                    if len(children) == 2
                    else (3 if series else 4, children, None)
                )
            else:
                stack.append((node, True))
                stack.extend((child, False) for child in reversed(node["children"]))
                continue
            indices[id(node)] = len(self.instructions)
            self.instructions.append(operation)
        self.values_a = [0] * len(self.instructions)
        self.values_b = [0] * len(self.instructions)

    def _path_minima(self, a, b):
        va, vb = self.values_a, self.values_b
        for index, (operation, left, right) in enumerate(self.instructions):
            if operation == 0:
                va[index], vb[index] = a[left], b[left]
            elif operation == 1:
                va[index], vb[index] = va[left] + va[right], vb[left] + vb[right]
            elif operation == 2:
                al, ar, bl, br = va[left], va[right], vb[left], vb[right]
                va[index] = al if al <= ar else ar
                vb[index] = bl if bl <= br else br
            elif operation == 3:
                va[index] = sum(va[child] for child in left)
                vb[index] = sum(vb[child] for child in left)
            else:
                va[index] = min(va[child] for child in left)
                vb[index] = min(vb[child] for child in left)
        return va[-1], vb[-1]

    def set_witness(self, segments):
        endpoints = []
        try:
            for left, right, intercept, slope in segments:
                for gamma in (left,) if left == right else (left, right):
                    # Fraction(float) denotes the exact binary value. A point
                    # witness is already an outward upper_float(incumbent).
                    upper = upper_float(
                        Fraction(intercept) + Fraction(gamma) * Fraction(slope)
                    )
                    gamma_lower = lower_float(Fraction(gamma))
                    limit = math.nextafter(upper + 1e-12, math.inf)
                    endpoints.append((max(0.0, gamma_lower), limit))
        except (OverflowError, ValueError):
            endpoints = []
        self.endpoints = endpoints

    def cheap_dominates(self, alpha, theta):
        if (
            self.nominal_lower is None
            or not self.endpoints
            or not 0 <= alpha <= 1
            or theta < 0
        ):
            return False
        try:
            tf = float(theta)
        except OverflowError:
            return False
        if not math.isfinite(tf):
            return False
        theta_lower = max(0.0, math.nextafter(tf, -math.inf))
        for gamma_lower, upper in self.endpoints:
            product_lower = math.nextafter(gamma_lower * theta_lower, -math.inf)
            lower = math.nextafter(self.nominal_lower + product_lower, -math.inf)
            if not lower > upper:
                return False
        return True

    def structural_lower(self, alpha, theta):
        """Return the reference floating relaxation, or None to keep the point."""
        if self.c is None or self.d is None:
            return None
        try:
            af, tf = float(alpha), float(theta)
        except OverflowError:
            return None
        if not (math.isfinite(af) and math.isfinite(tf)):
            return None
        if not 0 <= alpha <= 1 or theta < 0:
            raise ValueError("coordination requires 0 <= alpha <= 1 and theta >= 0")
        beta = 1.0 - af
        with np.errstate(over="ignore", invalid="ignore"):
            ha = np.maximum(0.0, af * self.d - tf)
            hb = np.maximum(0.0, beta * self.d - tf)
            a = af * self.c + ha
            b = beta * self.c + hb
            if self.kind == "unconstrained_binary":
                penalty = np.maximum(0.0, self.d - tf) - ha - hb
                bad = (penalty < -1e-8) & (penalty <= -1e-10 * np.maximum(1.0, self.d))
                if bad.any():
                    raise ArithmeticError("negative floating coordination interaction")
                penalty = np.maximum(0.0, penalty)
                values = np.minimum(np.minimum(np.minimum(0.0, a), b), a + b + penalty)
                value = sum(values.tolist())
            elif self.kind == "selection":
                if not np.isfinite(a).all() or not np.isfinite(b).all():
                    return None
                if self.p == 0:
                    return 0.0
                # The same p smallest values, sorted before Python sum, retain
                # sum(sorted(a)[:p]) even at ties; no numpy reduction is used.
                aa = np.partition(a, self.p - 1)[: self.p].tolist()
                bb = np.partition(b, self.p - 1)[: self.p].tolist()
                aa.sort()
                bb.sort()
                value = sum(aa) + sum(bb)
            elif self.kind == "min_knapsack":
                if not np.isfinite(a).all() or not np.isfinite(b).all():
                    return None
                assert self.weights is not None
                value = knapsack_lp_lower_bound(
                    a.tolist(), self.weights, self.capacity
                ) + knapsack_lp_lower_bound(b.tolist(), self.weights, self.capacity)
            else:
                if not np.isfinite(a).all() or not np.isfinite(b).all():
                    return None
                va, vb = self._path_minima(a.tolist(), b.tolist())
                value = va + vb
        return value if math.isfinite(value) else None
