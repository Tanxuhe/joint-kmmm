"""Concave-envelope screening, active-line maintenance, and candidate ordering."""

from __future__ import annotations

import bisect
import math
import random
import time
from fractions import Fraction
from typing import Any

from .candidates import Candidate, order_joint_candidates
from .exact_costs import lower_float, upper_float
from .model import Instance
from .screening import FloatScreen


def order_candidates(
    candidates: list[Candidate], order: str = "spine", seed: int = 0
) -> list[Candidate]:
    """Order the candidates without omitting or duplicating points from Proposition 3.3."""
    if order == "spine":
        return order_joint_candidates(candidates)
    if order == "lex":
        return sorted(candidates, key=lambda c: (c.alpha, c.theta))
    if order == "random":
        out = list(candidates)
        random.Random(int(seed)).shuffle(out)
        return out
    raise ValueError(f"unknown candidate_order {order!r}")


def apply_theta_cap(
    instance: Instance, candidates: list[Candidate], gamma: Fraction
) -> list[Candidate]:
    """Apply the static dual cutoff theta <= d_{(floor(Gamma_0) + 1)}.

    Since theta = d_{(t)} is itself a hyperplane of the common arrangement
    (pattern s = 1), truncating to theta <= d_{(t)} creates no new vertices.
    """
    t_idx = int(gamma)  # 0-based index of (floor(Gamma_0) + 1)-th largest d_i
    if t_idx >= instance.n:
        cap = Fraction(0)
    else:
        desc = sorted(instance.d, reverse=True)
        cap = Fraction(desc[t_idx])
    return [c for c in candidates if c.theta <= cap]


def _sp_single_policy_exact(
    ops: tuple[tuple[int, Any], ...], mod_costs: list[int]
) -> tuple[int, frozenset[int]]:
    """Exact iterative bottom-up single-path DP + top-down recovery on SP tree."""
    n_ops = len(ops)
    vals = [0] * n_ops
    choice = [-1] * n_ops
    for idx, (kind, payload) in enumerate(ops):
        if kind == 0:
            vals[idx] = mod_costs[payload]
        elif kind == 1:
            vals[idx] = sum(vals[ch] for ch in payload)
        else:
            best_c = payload[0]
            best_v = vals[best_c]
            for ch in payload[1:]:
                v = vals[ch]
                if v < best_v:
                    best_v = v
                    best_c = ch
            vals[idx] = best_v
            choice[idx] = best_c
    # Iterative top-down path recovery
    edges: list[int] = []
    stack = [n_ops - 1]
    while stack:
        idx = stack.pop()
        kind, payload = ops[idx]
        if kind == 0:
            edges.append(payload)
        elif kind == 1:
            stack.extend(payload)
        else:
            stack.append(choice[idx])
    return vals[-1], frozenset(edges)


def solve_single_policy_nominal_bound(
    instance: Instance,
) -> tuple[Fraction, Fraction | None, float]:
    """Return (exact_incumbent_nu, proven_exact_lower_nu_or_None, safe_lower_float)."""
    coeffs, denom = instance._exact_nominal_scaling
    n = instance.n
    kind = instance.problem_type
    if kind == "selection":
        val = Fraction(sum(sorted(coeffs)[: instance.p]), denom)
        return val, val, lower_float(val)
    if kind == "unconstrained_binary":
        val = Fraction(sum(v for v in coeffs if v < 0), denom)
        return val, val, lower_float(val)
    if kind == "series_parallel_path":
        val_int, _ = _sp_single_policy_exact(instance._compiled_sp_tree, list(coeffs))
        val = Fraction(val_int, denom)
        return val, val, lower_float(val)
    if kind == "min_knapsack":
        from .cplex_adapter import _configure, _cplex

        assert instance.weights is not None
        cplex = _cplex()
        model = cplex.Cplex()
        try:
            _configure(
                model, threads=1, time_limit=None, mip_rel_gap=1e-9, mip_abs_gap=1e-9
            )
            inv_d = 1.0 / float(denom)
            model.variables.add(
                obj=[v * inv_d for v in coeffs],
                lb=[0.0] * n,
                ub=[1.0] * n,
                types=[model.variables.type.binary] * n,
            )
            model.linear_constraints.add(
                lin_expr=[[list(range(n)), [float(w) for w in instance.weights]]],
                senses=["G"],
                rhs=[float(instance.capacity)],
            )
            model.solve()
            vals = model.solution.get_values()
            y = frozenset(i for i in range(n) if vals[i] >= 0.5)
            obj_int = sum(coeffs[i] for i in y)
            exact_obj = Fraction(obj_int, denom)
            best_b = float(model.solution.MIP.get_best_objective())
            if denom == 1 and math.isfinite(best_b) and best_b >= obj_int - 1e-4:
                return exact_obj, exact_obj, lower_float(exact_obj)
            if math.isfinite(best_b):
                safe_lb = min(
                    lower_float(exact_obj),
                    math.nextafter(
                        best_b - max(1e-7, 1e-8 * max(1.0, abs(best_b))), -math.inf
                    ),
                )
                return exact_obj, None, safe_lb
            from .oracles import _exact_knapsack_lp

            lp = _exact_knapsack_lp(coeffs, instance.weights, instance.capacity) / denom
            return exact_obj, None, lower_float(lp)
        finally:
            model.end()
    raise ValueError(kind)


def build_v1_warm_start(
    instance: Instance, source: str, deadline: float
) -> tuple[list[Any], Fraction | None, Fraction | None, float | None, float, bool]:
    """Evaluate all boundary candidates {(0, u) : u in D_0} via cheap single-policy solves.

    Returns (v1_lines, exact_nominal, nominal_lower_exact, nominal_lower_float, elapsed, timed_out).
    """
    from .curve import CurveLine

    started = time.perf_counter()
    if started >= deadline:
        return [], None, None, None, 0.0, True

    d_vals = sorted({0, *instance.d})
    u_max = d_vals[-1]
    coeffs, denom = instance._exact_nominal_scaling
    n = instance.n
    kind = instance.problem_type
    lines: list[CurveLine] = []
    exact_nom: Fraction | None = None
    nom_lb_exact: Fraction | None = None
    nom_lb_float: float | None = None

    if kind == "selection":
        p = instance.p
        for u in d_vals:
            if time.perf_counter() >= deadline:
                return (
                    lines,
                    exact_nom,
                    nom_lb_exact,
                    nom_lb_float,
                    time.perf_counter() - started,
                    True,
                )
            mod = [
                coeffs[i] + (instance.d[i] - u) * denom
                if instance.d[i] > u
                else coeffs[i]
                for i in range(n)
            ]
            if p == 0:
                y = frozenset()
                val = Fraction(0)
            elif p == n:
                y = frozenset(range(n))
                val = Fraction(sum(mod), denom)
            else:
                idxs = sorted(range(n), key=mod.__getitem__)[:p]
                y = frozenset(idxs)
                val = Fraction(sum(mod[i] for i in idxs), denom)
            if u == u_max:
                exact_nom = nom_lb_exact = val
                nom_lb_float = lower_float(val)
            lines.append(
                CurveLine(Candidate(Fraction(0), Fraction(u), source), val, (y, y))
            )
    elif kind == "unconstrained_binary":
        for u in d_vals:
            if time.perf_counter() >= deadline:
                return (
                    lines,
                    exact_nom,
                    nom_lb_exact,
                    nom_lb_float,
                    time.perf_counter() - started,
                    True,
                )
            mod = [
                coeffs[i] + (instance.d[i] - u) * denom
                if instance.d[i] > u
                else coeffs[i]
                for i in range(n)
            ]
            y = frozenset(i for i in range(n) if mod[i] < 0)
            val = Fraction(sum(mod[i] for i in y), denom)
            if u == u_max:
                exact_nom = nom_lb_exact = val
                nom_lb_float = lower_float(val)
            lines.append(
                CurveLine(Candidate(Fraction(0), Fraction(u), source), val, (y, y))
            )
    elif kind == "series_parallel_path":
        ops = instance._compiled_sp_tree
        for u in d_vals:
            if time.perf_counter() >= deadline:
                return (
                    lines,
                    exact_nom,
                    nom_lb_exact,
                    nom_lb_float,
                    time.perf_counter() - started,
                    True,
                )
            mod = [
                coeffs[i] + (instance.d[i] - u) * denom
                if instance.d[i] > u
                else coeffs[i]
                for i in range(n)
            ]
            val_int, y = _sp_single_policy_exact(ops, mod)
            val = Fraction(val_int, denom)
            if u == u_max:
                exact_nom = nom_lb_exact = val
                nom_lb_float = lower_float(val)
            lines.append(
                CurveLine(Candidate(Fraction(0), Fraction(u), source), val, (y, y))
            )
    elif kind == "min_knapsack":
        from .cplex_adapter import _configure, _cplex

        assert instance.weights is not None
        cplex = _cplex()
        model = cplex.Cplex()
        try:
            _configure(
                model, threads=1, time_limit=None, mip_rel_gap=1e-9, mip_abs_gap=1e-9
            )
            model.variables.add(
                obj=[0.0] * n,
                lb=[0.0] * n,
                ub=[1.0] * n,
                types=[model.variables.type.binary] * n,
            )
            model.linear_constraints.add(
                lin_expr=[[list(range(n)), [float(w) for w in instance.weights]]],
                senses=["G"],
                rhs=[float(instance.capacity)],
            )
            inv_d = 1.0 / float(denom)
            for u in d_vals:
                rem = deadline - time.perf_counter()
                if rem <= 0.0:
                    return (
                        lines,
                        exact_nom,
                        nom_lb_exact,
                        nom_lb_float,
                        time.perf_counter() - started,
                        True,
                    )
                model.parameters.timelimit.set(max(0.01, rem))
                mod = [
                    coeffs[i] + (instance.d[i] - u) * denom
                    if instance.d[i] > u
                    else coeffs[i]
                    for i in range(n)
                ]
                model.objective.set_linear([(i, mod[i] * inv_d) for i in range(n)])
                model.solve()
                st = int(model.solution.get_status())
                if st not in {1, 101, 102}:
                    return (
                        lines,
                        exact_nom,
                        nom_lb_exact,
                        nom_lb_float,
                        time.perf_counter() - started,
                        True,
                    )
                vals = model.solution.get_values()
                y = frozenset(i for i in range(n) if vals[i] >= 0.5)
                if sum(instance.weights[i] for i in y) < instance.capacity:
                    raise ArithmeticError(
                        "single-policy min_knapsack warm start returned infeasible policy"
                    )
                obj_int = sum(mod[i] for i in y)
                val = Fraction(obj_int, denom)
                if u == u_max:
                    exact_nom = val
                    best_b = float(model.solution.MIP.get_best_objective())
                    if (
                        denom == 1
                        and math.isfinite(best_b)
                        and best_b >= obj_int - 1e-4
                    ):
                        nom_lb_exact = val
                        nom_lb_float = lower_float(val)
                    elif math.isfinite(best_b):
                        nom_lb_exact = None
                        nom_lb_float = min(
                            lower_float(val),
                            math.nextafter(
                                best_b - max(1e-7, 1e-8 * max(1.0, abs(best_b))),
                                -math.inf,
                            ),
                        )
                    else:
                        from .oracles import _exact_knapsack_lp

                        lp = (
                            _exact_knapsack_lp(
                                coeffs, instance.weights, instance.capacity
                            )
                            / denom
                        )
                        nom_lb_exact = None
                        nom_lb_float = lower_float(lp)
                lines.append(
                    CurveLine(Candidate(Fraction(0), Fraction(u), source), val, (y, y))
                )
        finally:
            model.end()
    else:
        raise ValueError(kind)

    return (
        lines,
        exact_nom,
        nom_lb_exact,
        nom_lb_float,
        time.perf_counter() - started,
        False,
    )


class ActiveLowerEnvelope:
    """Incremental exact rational lower envelope retaining only active hull lines.

    Each batch rebuild merges only the M active lines of the current envelope
    with the b newly accepted lines in O((M + b) log(M + b)) exact arithmetic,
    avoiding O(|S| log |S|) full-history rebuilds.
    """

    def __init__(self, lo: Fraction, hi: Fraction) -> None:
        self.lo = lo
        self.hi = hi
        self.active_lines: list[Any] = []
        self.segments: list[tuple[Fraction, Fraction, Any]] = []
        self.pending: list[Any] = []
        self.maintenance_seconds: float = 0.0
        self.rebuild_count: int = 0
        self.version: int = 0

    def _rebuild(self) -> None:
        from .curve import lower_envelope

        begin = time.perf_counter()
        merged = self.active_lines + self.pending
        self.pending.clear()
        self.segments = lower_envelope(merged, self.lo, self.hi)
        self.active_lines = [line for _, _, line in self.segments]
        self.maintenance_seconds += time.perf_counter() - begin
        self.rebuild_count += 1
        self.version += 1

    def initialize(self, lines: list[Any]) -> None:
        if lines:
            self.pending.extend(lines)
            self._rebuild()

    def add_line(self, line: Any) -> None:
        self.pending.append(line)

    def current_segments(self, batch_size: int) -> list[tuple[Fraction, Fraction, Any]]:
        if self.pending and (not self.segments or len(self.pending) >= batch_size):
            self._rebuild()
        return self.segments

    def finalize(self) -> list[tuple[Fraction, Fraction, Any]]:
        if self.pending or (not self.segments and self.active_lines):
            self._rebuild()
        return self.segments


class ConcaveDominancePruner:
    """Apply Proposition 5.4 using cached slopes and outward-rounded bounds."""

    def __init__(
        self,
        instance: Instance,
        domain,
        mode: str,
        get_envelope_segments,
        *,
        nominal_lower_exact: Fraction | None = None,
        nominal_lower_float: float | None = None,
    ) -> None:
        if mode not in {"float", "tier1"}:
            raise ValueError(
                f"ConcaveDominancePruner supports mode in {{'float', 'tier1'}}, got {mode!r}"
            )
        self.instance = instance
        self.domain = domain
        self.mode = mode
        self._get_envelope_segments = get_envelope_segments
        self._nominal_lower_exact = nominal_lower_exact
        self._nominal_lower_override_float = nominal_lower_float
        self._float_screen: FloatScreen | None = None

        # Telemetry
        self.bound_calls = 0
        self.bound_seconds = 0.0
        self.check_seconds = 0.0
        self.certificates: list[dict[str, Any]] = []
        self.screening_candidates = 0
        self.screening_no_witness = 0
        self.cheap_calls = 0
        self.cheap_pruned = 0
        self.structural_pruned = 0
        self.numeric_kept = 0
        self.setup_seconds = 0.0
        self.cheap_seconds = 0.0
        self.structural_seconds = 0.0

        # Cached concave envelope representation
        self._env_token: Any = None
        self._is_singleton = False
        self._M = 0
        self._knots_exact: list[Fraction] = []
        self._values_exact: list[Fraction] = []
        self._exact_slopes: list[Fraction] = []
        self._s1_exact: Fraction = Fraction(0)
        self._slopes_f: list[float] = []
        self._neg_slopes_f: list[float] = []
        self._knots_f: list[float] = []
        self._knots_lower_f: list[float] = []
        self._values_upper_f: list[float] = []
        self._rel_margins: list[float] = []
        self._tier1_limits: list[float] = []
        self._exact_nominal_at_zero = False

    def _ensure_screen(self) -> FloatScreen:
        if self._float_screen is None:
            begin = time.perf_counter()
            self._float_screen = FloatScreen(self.instance)
            if self._nominal_lower_override_float is not None:
                if (
                    self._float_screen.nominal_lower is None
                    or self._nominal_lower_override_float
                    > self._float_screen.nominal_lower
                ):
                    self._float_screen.nominal_lower = (
                        self._nominal_lower_override_float
                    )
            elapsed = time.perf_counter() - begin
            self.setup_seconds += elapsed
            self.bound_seconds += elapsed
        return self._float_screen

    def _sync_envelope(self) -> bool:
        token, segs = self._get_envelope_segments()
        if not segs:
            return False
        if token == self._env_token:
            return True
        begin = time.perf_counter()
        # Normalize segments to (left, right, intercept_exact, slope_exact)
        norm: list[tuple[Fraction, Fraction, Fraction, Fraction]] = []
        for item in segs:
            if len(item) == 3:
                left, right, line = item
                norm.append((left, right, line.intercept, line.slope))
            else:
                left, right, intercept, slope = item
                norm.append(
                    (
                        Fraction(left),
                        Fraction(right),
                        Fraction(intercept),
                        Fraction(slope),
                    )
                )
        if norm[0][0] != self.domain.lower or norm[-1][1] != self.domain.upper:
            raise ArithmeticError(
                "upper witness does not cover the complete budget domain"
            )
        if any(a[1] != b[0] for a, b in zip(norm, norm[1:])):
            raise ArithmeticError("upper witness has a gap")
        if any(left > right for left, right, _, _ in norm):
            raise ArithmeticError("upper witness contains a reversed segment")

        M = len(norm)
        is_singleton = M == 1 and norm[0][0] == norm[0][1]
        if is_singleton:
            g0, _, ic, sl = norm[0]
            v0 = ic + sl * g0
            knots_e = [g0]
            vals_e = [v0]
            slopes_e = [Fraction(0)]
        else:
            knots_e = [norm[0][0]]
            vals_e = [norm[0][2] + norm[0][3] * norm[0][0]]
            slopes_e = []
            for left, right, ic, sl in norm:
                slopes_e.append(sl)
                knots_e.append(right)
                vals_e.append(ic + sl * right)
            # Enforce strictly decreasing slopes (concavity)
            for s_prev, s_next in zip(slopes_e, slopes_e[1:]):
                if not s_prev > s_next:
                    raise ArithmeticError(
                        "upper envelope is not strictly concave in slope"
                    )

        self._M = M
        self._is_singleton = is_singleton
        self._knots_exact = knots_e
        self._values_exact = vals_e
        self._exact_slopes = slopes_e
        self._s1_exact = slopes_e[0]
        self._slopes_f = [float(s) for s in slopes_e]
        self._neg_slopes_f = [-sf for sf in self._slopes_f]
        self._knots_f = [float(g) for g in knots_e]
        self._knots_lower_f = [max(0.0, lower_float(g)) for g in knots_e]
        self._values_upper_f = [upper_float(v) for v in vals_e]
        # The scale-relative margin prevents pruning on floating-point ties.
        self._rel_margins = [
            max(1e-12, 1e-10 * max(1.0, abs(u))) for u in self._values_upper_f
        ]
        self._tier1_limits = [
            math.nextafter(u + m, math.inf)
            for u, m in zip(self._values_upper_f, self._rel_margins)
        ]
        # The nominal value is attained at the zero-budget endpoint.
        self._exact_nominal_at_zero = (
            knots_e[0] == 0
            and self._nominal_lower_exact is not None
            and self._nominal_lower_exact >= vals_e[0]
        )
        self._env_token = token
        self.check_seconds += time.perf_counter() - begin
        return True

    def _critical_indices(self, theta_f: float) -> tuple[int, ...]:
        """O(log M) binary search for critical knot(s) minimizing L + Gamma*theta - U(Gamma)."""
        if self._is_singleton:
            return (0,)
        idx = bisect.bisect_left(self._neg_slopes_f, -theta_f)
        # Guard against float rounding when theta_f is within 1e-12 rel of a segment slope
        M = self._M
        if idx < M:
            s_cur = self._slopes_f[idx]
            if abs(theta_f - s_cur) <= 1e-12 * max(1.0, abs(s_cur)):
                return (idx, idx + 1)
        if idx > 0:
            s_prev = self._slopes_f[idx - 1]
            if abs(theta_f - s_prev) <= 1e-12 * max(1.0, abs(s_prev)):
                return (idx - 1, idx)
        return (idx,)

    def interval_cutoff(self, candidate: Candidate) -> float | None:
        """Exact scalar CPLEX uppercutoff H_w < max_{Gamma in I}(U(Gamma) - Gamma*theta_w).

        By concavity of U, the maximum is attained at the exact same critical knot(s).
        """
        if not self._sync_envelope():
            return None
        try:
            tf = float(candidate.theta)
        except OverflowError:
            return None
        if not math.isfinite(tf):
            return None
        idxs = self._critical_indices(tf)
        best = max(
            upper_float(self._values_exact[j] - self._knots_exact[j] * candidate.theta)
            for j in idxs
        )
        margin = max(1e-5, 1e-7 * max(1.0, abs(best)))
        return best + margin

    def screening_metrics(self) -> dict[str, Any]:
        return {
            "screening_strategy": (
                "concave_binsearch_tier1_v2"
                if self.mode == "tier1"
                else "staged_float_v1"
            ),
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

    def accepted_certificates(self, candidates, statuses) -> list[dict[str, Any]]:
        return []

    def __call__(self, candidate: Candidate) -> bool:
        self.screening_candidates += 1
        screen = self._ensure_screen()
        if not self._sync_envelope():
            self.screening_no_witness += 1
            return False

        # --- Tier-1: O(1) exact Gamma=0 check or O(log M) binary-search nominal check ---
        begin = time.perf_counter()
        self.cheap_calls += 1
        alpha, theta = candidate.alpha, candidate.theta
        early = False
        tf: float | None = None
        idxs: tuple[int, ...] = ()
        if 0 <= alpha <= 1 and theta >= 0:
            # When the bound touches at zero, a slope of at least s_1 suffices.
            if self._exact_nominal_at_zero and theta >= self._s1_exact:
                early = True
            elif screen.nominal_lower is not None:
                try:
                    tf_val = float(theta)
                except OverflowError:
                    tf_val = math.nan
                if math.isfinite(tf_val):
                    tf = tf_val
                    idxs = self._critical_indices(tf)
                    theta_lo = max(0.0, math.nextafter(tf, -math.inf))
                    nom_lo = screen.nominal_lower
                    dom = True
                    for j in idxs:
                        prod_lo = math.nextafter(
                            self._knots_lower_f[j] * theta_lo, -math.inf
                        )
                        cand_lo = math.nextafter(nom_lo + prod_lo, -math.inf)
                        if not (cand_lo > self._tier1_limits[j]):
                            dom = False
                            break
                    early = dom
        elapsed = time.perf_counter() - begin
        self.cheap_seconds += elapsed
        self.bound_seconds += elapsed
        if early:
            self.cheap_pruned += 1
            return True

        if self.mode == "tier1":
            return False

        # Combine the structural and nominal bounds before applying the safety margin.
        begin = time.perf_counter()
        lower_str = screen.structural_lower(alpha, theta)
        elapsed = time.perf_counter() - begin
        self.structural_seconds += elapsed
        self.bound_seconds += elapsed
        self.bound_calls += 1
        if lower_str is None:
            self.numeric_kept += 1
            return False

        begin = time.perf_counter()
        if tf is None:
            try:
                tf_val = float(theta)
            except OverflowError:
                tf_val = math.nan
            if not math.isfinite(tf_val):
                self.check_seconds += time.perf_counter() - begin
                self.numeric_kept += 1
                return False
            tf = tf_val
            idxs = self._critical_indices(tf)

        # The nominal optimum strengthens a loose structural LP relaxation.
        lower_eff = (
            max(screen.nominal_lower, lower_str)
            if screen.nominal_lower is not None
            else lower_str
        )

        pruned = True
        for j in idxs:
            cand_val = lower_eff + self._knots_f[j] * tf
            if not (cand_val > self._values_upper_f[j] + self._rel_margins[j]):
                pruned = False
                break
        self.check_seconds += time.perf_counter() - begin
        if pruned:
            self.structural_pruned += 1
        return pruned
