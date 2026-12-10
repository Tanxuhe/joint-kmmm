"""CGKP19 EA machinery, independent of JOINT candidates and coordination Oracles.

Paper: EJOR 279 (2019), 308--319, sections 2.2 and 3.
Rational arithmetic refers to the canonical loaded decimal data, not CPLEX.
"""

from __future__ import annotations

import math
import time
from bisect import bisect_left
from dataclasses import dataclass
from fractions import Fraction as Q

import numpy as np

from .cplex_adapter import SolverDeadlineExpired, solve_lp, solve_milp
from .model import Instance, pair_to_dict


def rational(value):
    return value if isinstance(value, Q) else Q(str(value))


def top(values, gamma):
    remaining, total = gamma, Q(0)
    for value in sorted(values, reverse=True):
        if remaining <= 0:
            break
        weight = min(Q(1), remaining)
        total += weight * value
        remaining -= weight
    return total


class PolicySpace:
    """Provide deterministic optimization and policy enumeration for the CGKP19 baselines."""

    def __init__(self, instance: Instance):
        self.instance = instance
        self.c = tuple(rational(v) for v in instance.c)
        self.nodes = []
        if instance.problem_type == "series_parallel_path":
            stack = [(instance.sp_tree, False)]
            indices = {}
            while stack:
                node, visited = stack.pop()
                if not visited and node["type"] != "edge":
                    stack.append((node, True))
                    stack.extend((child, False) for child in reversed(node["children"]))
                else:
                    indices[id(node)] = len(self.nodes)
                    self.nodes.append(
                        (
                            node["type"],
                            int(node["edge"])
                            if node["type"] == "edge"
                            else tuple(
                                indices[id(child)] for child in node["children"]
                            ),
                        )
                    )

    def optimize(
        self, costs=None, ones=frozenset(), zeros=frozenset(), check=lambda: None
    ):
        check()
        n, kind = self.instance.n, self.instance.problem_type
        if ones & zeros:
            return None
        costs = self.c if costs is None else costs
        if kind != "series_parallel_path":
            free = [i for i in range(n) if i not in ones and i not in zeros]
            if kind == "selection":
                need = self.instance.p - len(ones)
                if need < 0 or need > len(free):
                    return None
                selected = frozenset(ones) | frozenset(
                    sorted(free, key=lambda i: (costs[i], i))[:need]
                )
                unique = need == 0 or need == len(free)
            elif kind == "min_knapsack":
                from .cplex_adapter import solve_sparse_milp

                w = self.instance.weights
                assert w is not None
                rem_w = self.instance.capacity - sum(w[i] for i in ones)
                avail_w = sum(w[i] for i in free)
                if avail_w < rem_w:
                    return None
                unique = (not free) or (avail_w - min(w[i] for i in free) < rem_w)
                if rem_w <= 0:
                    selected = frozenset(ones) | frozenset(
                        i for i in free if costs[i] < 0
                    )
                elif unique:
                    selected = frozenset(ones) | frozenset(free)
                else:
                    nf = len(free)
                    rows = [
                        (
                            {j: float(w[free[j]]) for j in range(nf)},
                            float(rem_w),
                            math.inf,
                        )
                    ]
                    res = solve_sparse_milp(
                        [float(costs[i]) for i in free],
                        [1] * nf,
                        [0.0] * nf,
                        [1.0] * nf,
                        rows,
                        threads=1,
                        mip_rel_gap=1e-9,
                        mip_abs_gap=1e-9,
                    )
                    if not res.optimal or res.x is None:
                        raise TimeoutError(
                            "min_knapsack PolicySpace.optimize MIP incomplete"
                        )
                    selected = frozenset(ones) | frozenset(
                        free[j] for j in range(nf) if res.x[j] >= 0.5
                    )
            else:
                selected = frozenset(ones) | frozenset(i for i in free if costs[i] < 0)
                unique = not free
            check()
            return sum((costs[i] for i in selected), Q(0)), selected, unique
        states = []  # (value or None, required, count, chosen children)
        for index, (kind, children) in enumerate(self.nodes):
            if index % 64 == 0:
                check()
            if kind == "edge":
                edge = children
                states.append(
                    (
                        None if edge in zeros else costs[edge],
                        edge in ones,
                        0 if edge in zeros else 1,
                        (),
                    )
                )
                continue
            required = [j for j in children if states[j][1]]
            chosen = children if kind == "series" else tuple(required)
            if kind == "parallel" and not required:
                possible = [j for j in children if states[j][0] is not None]
                chosen = (
                    (min(possible, key=lambda j: (states[j][0], j)),)
                    if possible
                    else ()
                )
            feasible = (kind == "series" or len(required) <= 1) and bool(chosen)
            feasible = feasible and all(states[j][0] is not None for j in chosen)
            if not feasible:
                states.append((None, bool(required), 0, ()))
                continue
            value = sum((states[j][0] for j in chosen), Q(0))
            count = 1
            if kind == "series":
                for j in children:
                    count = min(2, count * states[j][2])
            else:
                count = (
                    states[required[0]][2]
                    if required
                    else min(2, sum(states[j][2] for j in children))
                )
            states.append((value, bool(required), count, chosen))
        if states[-1][0] is None:
            return None
        selected, stack = set(), [len(self.nodes) - 1]
        while stack:
            index = stack.pop()
            kind, children = self.nodes[index]
            if kind == "edge":
                selected.add(children)
            else:
                stack.extend(states[index][3])
        check()
        return states[-1][0], frozenset(selected), states[-1][2] == 1

    def feasible(self, policy):
        result = self.optimize(
            ones=policy, zeros=frozenset(range(self.instance.n)) - policy
        )
        return result is not None

    def below(self, ub, check=lambda: None, stats=None):
        """Enumerate policies below a cost threshold using feasibility and remainder bounds."""
        stats = {} if stats is None else stats
        stats.update(nodes=0, bound_pruned=0, emitted=0)
        check()
        C, D_c = self.instance._exact_nominal_scaling
        limit_int = math.ceil(D_c * rational(ub)) - 1
        n = self.instance.n
        kind = self.instance.problem_type

        if kind == "selection":
            p = self.instance.p
            if p == 0:
                stats["nodes"] += 1
                if 0 <= limit_int:
                    stats["emitted"] += 1
                    yield frozenset()
                else:
                    stats["bound_pruned"] += 1
                return
            order = sorted(range(n), key=lambda i: (C[i], i))
            sc = [C[i] for i in order]
            prefix = [0] * (n + 1)
            for idx, val in enumerate(sc):
                prefix[idx + 1] = prefix[idx] + val
            if prefix[p] > limit_int:
                stats["nodes"] += 1
                stats["bound_pruned"] += 1
                return
            chosen: list[int] = []
            # Frame: [idx, need, cur, step, did_push]
            stack: list[list] = [[0, p, 0, 0, False]]
            while stack:
                frame = stack[-1]
                idx, need, cur, step, did_push = frame
                if need == 0:
                    stats["nodes"] += 1
                    stats["emitted"] += 1
                    yield frozenset(chosen)
                    stack.pop()
                    continue
                if step == 0:
                    frame[3] = 1
                    stats["nodes"] += 1
                    if (stats["nodes"] & 255) == 0:
                        check()
                    if (
                        cur + sc[idx] + (prefix[idx + need] - prefix[idx + 1])
                        <= limit_int
                    ):
                        chosen.append(order[idx])
                        frame[4] = True
                        stack.append([idx + 1, need - 1, cur + sc[idx], 0, False])
                    else:
                        stats["bound_pruned"] += 1
                elif step == 1:
                    if did_push:
                        chosen.pop()
                        frame[4] = False
                    frame[3] = 2
                    if (
                        idx + 1 + need <= n
                        and cur + (prefix[idx + 1 + need] - prefix[idx + 1])
                        <= limit_int
                    ):
                        stack.append([idx + 1, need, cur, 0, False])
                    else:
                        stats["bound_pruned"] += 1
                else:
                    stack.pop()
            return

        if kind == "unconstrained_binary":
            min_suf = [0] * (n + 1)
            for idx in range(n - 1, -1, -1):
                min_suf[idx] = min_suf[idx + 1] + (C[idx] if C[idx] < 0 else 0)
            if min_suf[0] > limit_int:
                stats["nodes"] += 1
                stats["bound_pruned"] += 1
                return
            chosen = []
            # Frame: [idx, cur, step, did_push]
            stack = [[0, 0, 0, False]]
            while stack:
                frame = stack[-1]
                idx, cur, step, did_push = frame
                if idx == n:
                    stats["nodes"] += 1
                    stats["emitted"] += 1
                    yield frozenset(chosen)
                    stack.pop()
                    continue
                if step == 0:
                    frame[2] = 1
                    stats["nodes"] += 1
                    if (stats["nodes"] & 255) == 0:
                        check()
                    if cur + C[idx] + min_suf[idx + 1] <= limit_int:
                        chosen.append(idx)
                        frame[3] = True
                        stack.append([idx + 1, cur + C[idx], 0, False])
                    else:
                        stats["bound_pruned"] += 1
                elif step == 1:
                    if did_push:
                        chosen.pop()
                        frame[3] = False
                    frame[2] = 2
                    if cur + min_suf[idx + 1] <= limit_int:
                        stack.append([idx + 1, cur, 0, False])
                    else:
                        stats["bound_pruned"] += 1
                else:
                    stack.pop()
            return

        if kind == "series_parallel_path":
            from .baselines import SeriesParallelPathSpec

            nodes, source, sink, arcs = SeriesParallelPathSpec._graph(self.instance)
            outgoing: list[list[tuple[int, int, int]]] = [[] for _ in range(nodes)]
            indeg = [0] * nodes
            for edge, u, v in arcs:
                outgoing[u].append((edge, v, C[edge]))
                indeg[v] += 1
            queue = [u for u in range(nodes) if indeg[u] == 0]
            topo: list[int] = []
            for u in queue:
                topo.append(u)
                for _edge, v, _w in outgoing[u]:
                    indeg[v] -= 1
                    if indeg[v] == 0:
                        queue.append(v)
            dist: list[int | None] = [None] * nodes
            dist[sink] = 0
            for u in reversed(topo):
                if u == sink:
                    continue
                best: int | None = None
                for _edge, v, w in outgoing[u]:
                    dv = dist[v]
                    if dv is not None:
                        cand = dv + w
                        if best is None or cand < best:
                            best = cand
                dist[u] = best
            if dist[source] is None or dist[source] > limit_int:
                stats["nodes"] += 1
                stats["bound_pruned"] += 1
                return
            for u in range(nodes):
                outgoing[u] = [
                    item for item in outgoing[u] if dist[item[1]] is not None
                ]
                outgoing[u].sort(key=lambda item: (item[2] + dist[item[1]], item[0]))
            chosen = []
            # Frame: [node, cur_cost, next_arc_idx]
            stack = [[source, 0, 0]]
            while stack:
                frame = stack[-1]
                u, cur, arc_idx = frame[0], frame[1], frame[2]
                if u == sink:
                    stats["nodes"] += 1
                    stats["emitted"] += 1
                    yield frozenset(chosen)
                    stack.pop()
                    if chosen:
                        chosen.pop()
                    continue
                arcs_u = outgoing[u]
                if arc_idx < len(arcs_u):
                    frame[2] = arc_idx + 1
                    edge, v, w = arcs_u[arc_idx]
                    stats["nodes"] += 1
                    if (stats["nodes"] & 255) == 0:
                        check()
                    dv = dist[v]
                    if dv is not None and cur + w + dv <= limit_int:
                        chosen.append(edge)
                        stack.append([v, cur + w, 0])
                    else:
                        stats["bound_pruned"] += len(arcs_u) - arc_idx
                        frame[2] = len(arcs_u)
                else:
                    stack.pop()
                    if chosen:
                        chosen.pop()
            return

        if kind == "min_knapsack":
            w = self.instance.weights
            assert w is not None
            cap = self.instance.capacity
            nonpos = [i for i in range(n) if C[i] <= 0]
            pos_w = sorted(
                [i for i in range(n) if C[i] > 0 and w[i] > 0],
                key=lambda i: (Q(C[i], w[i]), i),
            )
            pos_zero_w = [i for i in range(n) if C[i] > 0 and w[i] == 0]
            order = nonpos + pos_w + pos_zero_w
            sc = [C[i] for i in order]
            sw = [w[i] for i in order]
            suf_w = [0] * (n + 1)
            min_neg_suf = [0] * (n + 1)
            for idx in range(n - 1, -1, -1):
                suf_w[idx] = suf_w[idx + 1] + sw[idx]
                min_neg_suf[idx] = min_neg_suf[idx + 1] + (
                    sc[idx] if sc[idx] < 0 else 0
                )

            def rem_lb(start_idx: int, rem_w: int) -> int | None:
                if rem_w <= 0:
                    return min_neg_suf[start_idx]
                if suf_w[start_idx] < rem_w:
                    return None
                acc = 0
                rw = rem_w
                for j in range(start_idx, n):
                    cj, wj = sc[j], sw[j]
                    if cj <= 0:
                        acc += cj
                        rw -= wj
                    elif wj > 0:
                        if rw <= 0:
                            break
                        if wj <= rw:
                            acc += cj
                            rw -= wj
                        else:
                            acc += (cj * rw) // wj
                            rw = 0
                            break
                return acc

            root_lb = rem_lb(0, cap)
            if root_lb is None or root_lb > limit_int:
                stats["nodes"] += 1
                stats["bound_pruned"] += 1
                return
            chosen = []
            # Frame: [idx, cur_c, cur_w, step, did_push]
            stack = [[0, 0, 0, 0, False]]
            while stack:
                frame = stack[-1]
                idx, cur_c, cur_w, step, did_push = frame
                if idx == n:
                    stats["nodes"] += 1
                    if cur_w >= cap and cur_c <= limit_int:
                        stats["emitted"] += 1
                        yield frozenset(chosen)
                    else:
                        stats["bound_pruned"] += 1
                    stack.pop()
                    continue
                if step == 0:
                    frame[3] = 1
                    stats["nodes"] += 1
                    if (stats["nodes"] & 255) == 0:
                        check()
                    next_c = cur_c + sc[idx]
                    next_w = cur_w + sw[idx]
                    lb_inc = rem_lb(idx + 1, cap - next_w)
                    if lb_inc is not None and next_c + lb_inc <= limit_int:
                        chosen.append(order[idx])
                        frame[4] = True
                        stack.append([idx + 1, next_c, next_w, 0, False])
                    else:
                        stats["bound_pruned"] += 1
                elif step == 1:
                    if did_push:
                        chosen.pop()
                        frame[4] = False
                    frame[3] = 2
                    lb_exc = rem_lb(idx + 1, cap - cur_w)
                    if lb_exc is not None and cur_c + lb_exc <= limit_int:
                        stack.append([idx + 1, cur_c, cur_w, 0, False])
                    else:
                        stats["bound_pruned"] += 1
                else:
                    stack.pop()
            return

        raise ValueError(f"unsupported problem_type {kind!r}")


def single_cost(instance, policy):
    return sum((rational(instance.c[i]) for i in policy), Q(0)) + top(
        [Q(instance.d[i]) for i in policy], rational(instance.gamma)
    )


def parameter_upper(instance, pair, alpha, theta):
    """A feasible dual witness; always an upper bound on this pair's cost."""
    alpha = min(Q(1), max(Q(0), rational(alpha)))
    theta = max(Q(0), rational(theta))
    x, y = pair
    out = rational(instance.gamma) * theta
    for i in x | y:
        weight = alpha * (i in x) + (1 - alpha) * (i in y)
        out += rational(instance.c[i]) * weight + max(
            Q(0), instance.d[i] * weight - theta
        )
    return out


def classical_robust(
    space, check=lambda: None, update=lambda value, policy: None, stats=None
):
    """Bertsimas--Sim threshold decomposition; never enumerate all policies."""
    instance = space.instance
    gamma = rational(instance.gamma)
    best, best_policy = None, None
    stats = {} if stats is None else stats
    stats["deterministic_calls"] = 0
    for theta in sorted({0, *instance.d}):
        check()
        costs = [c + max(0, d - theta) for c, d in zip(space.c, instance.d)]
        value, policy, _ = space.optimize(costs, check=check)
        stats["deterministic_calls"] += 1
        bound = value + gamma * theta
        # The returned policy itself is a usable incumbent even on interruption.
        actual = single_cost(instance, policy)
        update(actual, policy)
        if best is None or bound < best:
            best, best_policy = bound, policy
    check()
    return best, best_policy


class EABudget:
    def __init__(self, deadline, threads):
        self.deadline, self.threads = deadline, threads
        self.calls = self.seconds = self.nodes = 0
        self.last = None
        self.last_kind = None
        self.counts = {"local_x_mip": 0, "local_alpha_lp": 0, "adversary_lp": 0}
        self.history = []
        self.warm_start = None

    def check(self):
        if time.perf_counter() >= self.deadline:
            raise TimeoutError("EA global budget exhausted")

    def remaining(self):
        self.check()
        return max(0.0, self.deadline - time.perf_counter())

    def call(self, kind, function, *args, **kwargs):
        self.check()
        begin = time.perf_counter()
        try:
            result = function(
                *args,
                threads=self.threads,
                time_limit=self.remaining(),
                deadline=self.deadline,
                **kwargs,
            )
        except SolverDeadlineExpired:
            raise
        self.calls += 1
        self.counts[kind] += 1
        self.seconds += time.perf_counter() - begin
        self.nodes += int(result.node_count or 0)
        self.last, self.last_kind = result, kind
        # Keep initialization evidence without storing O(number of LP calls)
        # dictionaries in a potentially very long enumeration.
        if len(self.history) < 64:
            self.history.append(
                {
                    "kind": kind,
                    "status_code": result.status_code,
                    "settings": result.settings,
                }
            )
        return result

    def milp(self, *args, **kwargs):
        return self.call(
            "local_x_mip", solve_milp, *args, mip_start=self.warm_start, **kwargs
        )

    def lp(self, *args, **kwargs):
        return self.call("local_alpha_lp", solve_lp, *args, **kwargs)


def alpha_step(instance, budget, pair):
    n = instance.n
    x = np.array([i in pair[0] for i in range(n)], dtype=int)
    y = np.array([i in pair[1] for i in range(n)], dtype=int)
    d, c = np.asarray(instance.d), np.asarray(instance.c)
    matrix = np.zeros((n, n + 2))
    matrix[:, 0] = d * (x - y)
    matrix[:, 1] = -1
    matrix[:, 2:] = -np.eye(n)
    # d_i(x_i-y_i)*alpha - theta - u_i <= -d_i*y_i.
    return budget.lp(
        np.r_[c @ (x - y), instance.gamma, np.ones(n)],
        matrix,
        [-np.inf] * n,
        (-d * y).tolist(),
        [0.0] * (n + 2),
        [1.0, np.inf] + [np.inf] * n,
    )


def local_search(instance, space, budget, update, stats):
    from .baselines import _bb_h_alpha

    alpha, previous = 1.0 / 3.0, math.inf
    stats.update(
        initial_weights=[1.0 / 3.0, 2.0 / 3.0],
        tolerance=1e-8,
        iterations=0,
        complete=False,
        warm_start=True,
    )
    for iteration in range(10000):
        budget.check()
        result, x, y = _bb_h_alpha(instance, budget, alpha)
        if x is None or y is None:
            raise TimeoutError("EA local x-step has no incumbent")
        pair = (
            frozenset(map(int, np.flatnonzero(x))),
            frozenset(map(int, np.flatnonzero(y))),
        )
        if not all(space.feasible(policy) for policy in pair):
            raise ArithmeticError("EA local MIP rounded to infeasible policy")
        update(parameter_upper(instance, pair, alpha, result.x[3 * instance.n]), pair)
        budget.warm_start = {i: float(v) for i, v in enumerate(np.r_[x, y])}
        budget.check()
        if not result.optimal or result.objective is None:
            raise TimeoutError("EA local x-step incomplete")
        stats["iterations"] = iteration + 1
        if result.objective >= previous - 1e-8:
            stats["complete"] = True
            return
        previous = result.objective
        lp = alpha_step(instance, budget, pair)
        if lp.x is not None:
            update(parameter_upper(instance, pair, lp.x[0], lp.x[1]), pair)
        budget.check()
        if not lp.optimal or lp.x is None:
            raise TimeoutError("EA local alpha-step incomplete")
        alpha = min(1.0, max(0.0, float(lp.x[0])))
    raise ArithmeticError("EA local-search iteration guard")


@dataclass
class PolicyInfo:
    policy: frozenset[int]
    nominal: Q
    ordered: tuple[int, ...]
    prefix: tuple[int, ...]
    lb1: Q
    nominal_int: int = 0
    nominal_scale: int = 1

    @classmethod
    def prepare(cls, instance, policy, gamma):
        C, D_c = instance._exact_nominal_scaling
        d_vals = instance.d
        ordered = tuple(sorted(policy, key=lambda i: (d_vals[i], i), reverse=True))
        nominal_int = sum(C[i] for i in policy)
        nominal = Q(nominal_int, D_c)
        prefix = [0]
        acc = 0
        for i in ordered:
            acc += d_vals[i]
            prefix.append(acc)
        half_g = gamma / 2
        g_int = int(half_g)
        if g_int >= len(ordered):
            top_val = Q(acc)
        else:
            frac = half_g - g_int
            top_val = prefix[g_int] + frac * d_vals[ordered[g_int]]
        return cls(
            policy, nominal, ordered, tuple(prefix), nominal + top_val, nominal_int, D_c
        )

    def resistance(self, ub, gamma, q):
        target = ub - self.nominal
        if target <= 0:
            return 0
        index = bisect_left(self.prefix, target)
        if index >= len(self.prefix):
            raise ArithmeticError(
                "classical robust optimum must bound every policy's full cost"
            )
        deviation = self.prefix[index] - self.prefix[index - 1]
        amount = Q(index - 1) + (target - self.prefix[index - 1]) / deviation
        omega = math.ceil(q * amount)
        if omega > q * gamma:
            raise ArithmeticError("invalid resistance outside the paper's budget grid")
        return omega


def _cached_lb2_int(
    d_vals: tuple[int, ...],
    x: PolicyInfo,
    y: PolicyInfo,
    gamma_num: int,
    gamma_den: int,
) -> int:
    """Exact scaled-integer numerator of CGKP19 Section 3.3 LB2 (scale D_c * D_g)."""
    D_c = x.nominal_scale
    remaining = gamma_num
    unit = gamma_den
    c0 = x.nominal_int * gamma_den
    c1 = y.nominal_int * gamma_den
    ord0, ord1 = x.ordered, y.ordered
    len0, len1 = len(ord0), len(ord1)
    p0 = p1 = 0
    pol0, pol1 = x.policy, y.policy
    used: dict[int, int] = {}
    while remaining > 0:
        while p0 < len0 and used.get(ord0[p0], 0) >= unit:
            p0 += 1
        while p1 < len1 and used.get(ord1[p1], 0) >= unit:
            p1 += 1
        has0 = p0 < len0
        has1 = p1 < len1
        if not has0 and not has1:
            break
        if has0 and (not has1 or c0 <= c1):
            edge = ord0[p0]
        else:
            edge = ord1[p1]
        prev = used.get(edge, 0)
        cap = unit - prev
        amount = remaining if remaining < cap else cap
        used[edge] = prev + amount
        delta = amount * d_vals[edge] * D_c
        if edge in pol0:
            c0 += delta
        if edge in pol1:
            c1 += delta
        remaining -= amount
    return c0 if c0 <= c1 else c1


def cached_lb2(instance, x, y, gamma):
    """Exact scaled-integer evaluation of CGKP19 Section 3.3 LB2."""
    val = _cached_lb2_int(instance.d, x, y, gamma.numerator, gamma.denominator)
    return Q(val, x.nominal_scale * gamma.denominator)


_DEFAULT_CACHED_LB2 = cached_lb2


class _PersistentAdversaryLP:
    """Reusable single-model CPLEX LP for CGKP19 Eq. (7) across candidate pairs.

    Avoids destroying and reconstructing a CPLEX environment on every pair
    while keeping identical LP mathematics, tolerances, and wall-clock limits.
    """

    def __init__(self, instance: Instance, budget: EABudget):
        from .cplex_adapter import _configure, _cplex

        self.instance = instance
        self.budget = budget
        self.n = instance.n
        self.d_float = tuple(float(v) for v in instance.d)
        self.gamma_q = rational(instance.gamma)
        cplex = _cplex()
        self.model = cplex.Cplex()
        self.settings = _configure(
            self.model,
            threads=budget.threads,
            time_limit=budget.remaining(),
            mip_rel_gap=0.0,
            mip_abs_gap=0.0,
        )
        self.model.parameters.clocktype.set(2)
        self.settings["clocktype"] = 2
        self.model.variables.add(
            obj=[0.0] * self.n + [-1.0],
            lb=[0.0] * self.n + [-1e20],
            ub=[1.0] * self.n + [1e20],
        )
        self.model.set_problem_type(self.model.problem_type.LP)
        self.model.linear_constraints.add(
            lin_expr=[
                [[self.n], [1.0]],
                [[self.n], [1.0]],
                [list(range(self.n)), [1.0] * self.n],
            ],
            senses=["L", "L", "L"],
            rhs=[0.0, 0.0, float(instance.gamma)],
        )
        self.prev_x: frozenset[int] = frozenset()
        self.prev_y: frozenset[int] = frozenset()

    def close(self) -> None:
        if self.model is not None:
            self.model.end()
            self.model = None

    def evaluate(self, x_info: PolicyInfo, y_info: PolicyInfo, ub_float: float):
        """Solve Eq. (7) in-place; compute exact witnesses only near/below ub."""
        from .cplex_adapter import CplexResult

        budget = self.budget
        rem = budget.remaining()
        x_pol, y_pol = x_info.policy, y_info.policy
        triples = []
        d_f = self.d_float
        if x_pol != self.prev_x:
            for i in self.prev_x - x_pol:
                triples.append((0, i, 0.0))
            for i in x_pol - self.prev_x:
                triples.append((0, i, -d_f[i]))
            self.prev_x = x_pol
        if y_pol != self.prev_y:
            for i in self.prev_y - y_pol:
                triples.append((1, i, 0.0))
            for i in y_pol - self.prev_y:
                triples.append((1, i, -d_f[i]))
            self.prev_y = y_pol
        if triples:
            self.model.linear_constraints.set_coefficients(triples)
        self.model.linear_constraints.set_rhs(
            [
                (0, float(x_info.nominal)),
                (1, float(y_info.nominal)),
            ]
        )
        self.model.parameters.timelimit.set(max(0.0, rem))
        begin = time.perf_counter()
        self.model.solve()
        elapsed = time.perf_counter() - begin
        status_code = int(self.model.solution.get_status())
        optimal = status_code in {1, 101, 102}
        budget.calls += 1
        budget.counts["adversary_lp"] += 1
        budget.seconds += elapsed
        if not optimal:
            status_str = str(self.model.solution.get_status_string())
            native = CplexResult(status_code, status_str, settings=dict(self.settings))
            budget.last, budget.last_kind = native, "adversary_lp"
            raise TimeoutError("EA tuple LP incomplete")
        obj = -float(self.model.solution.get_objective_value())
        if len(budget.history) < 64:
            native = CplexResult(
                status_code,
                "optimal",
                objective=-obj,
                objective_bound=-obj,
                settings=dict(self.settings),
            )
            budget.last, budget.last_kind = native, "adversary_lp"
            budget.history.append(
                {
                    "kind": "adversary_lp",
                    "status_code": status_code,
                    "settings": native.settings,
                }
            )
        else:
            budget.last = CplexResult(
                status_code,
                "optimal",
                objective=-obj,
                objective_bound=-obj,
                settings=self.settings,
            )
            budget.last_kind = "adversary_lp"

        # Fast reject: optimal LP value clearly exceeds incumbent UB.
        if obj >= ub_float + 1e-6 * max(1.0, abs(ub_float)):
            return None, None, obj

        # Near or improving UB: extract primal/dual feasible rational witnesses.
        vals = self.model.solution.get_values()
        duals = self.model.solution.get_dual_values()
        z = [min(Q(1), max(Q(0), rational(v))) for v in vals[: self.n]]
        total = sum(z, Q(0))
        if total > self.gamma_q:
            z = [v * self.gamma_q / total for v in z]
        d_vals = self.instance.d
        lower = min(
            x_info.nominal + sum((d_vals[i] * z[i] for i in x_pol), Q(0)),
            y_info.nominal + sum((d_vals[i] * z[i] for i in y_pol), Q(0)),
        )
        m0 = max(Q(0), -rational(duals[0]))
        m1 = max(Q(0), -rational(duals[1]))
        weight = m0 + m1
        if weight == 0:
            raise ArithmeticError("invalid adversary LP dual simplex weights")
        alpha = m0 / weight
        theta = max(Q(0), -rational(duals[2])) / weight
        upper = parameter_upper(self.instance, (x_pol, y_pol), alpha, theta)
        if lower > upper:
            raise ArithmeticError("feasible primal/dual cost bounds crossed")
        return lower, upper, obj


def adversary(instance, budget, pair):
    """Paper (7), with independently feasible primal and dual witnesses."""
    n = instance.n
    x, y = pair
    matrix = np.zeros((3, n + 1))
    for j, policy in enumerate(pair):
        for i in policy:
            matrix[j, i] = -instance.d[i]
        matrix[j, -1] = 1
    matrix[2, :n] = 1
    nominal = [sum((rational(instance.c[i]) for i in policy), Q(0)) for policy in pair]
    result = budget.call(
        "adversary_lp",
        solve_lp,
        [0.0] * n + [-1.0],
        matrix,
        [-np.inf] * 3,
        [float(v) for v in nominal] + [instance.gamma],
        [0.0] * n + [-np.inf],
        [1.0] * n + [np.inf],
    )
    if result.x is None or result.dual_values is None:
        raise TimeoutError("EA adversary lacks primal/dual witnesses")
    z = [min(Q(1), max(Q(0), rational(v))) for v in result.x[:n]]
    gamma, total = rational(instance.gamma), sum(z, Q(0))
    if total > gamma:
        z = [v * gamma / total for v in z]
    lower = min(
        nominal[j] + sum((instance.d[i] * z[i] for i in policy), Q(0))
        for j, policy in enumerate(pair)
    )
    multipliers = [max(Q(0), -rational(v)) for v in result.dual_values[:2]]
    weight = sum(multipliers, Q(0))
    if weight == 0:
        raise ArithmeticError("invalid adversary LP dual simplex weights")
    alpha = multipliers[0] / weight
    theta = max(Q(0), -rational(result.dual_values[2])) / weight
    upper = parameter_upper(instance, pair, alpha, theta)
    if lower > upper:
        raise ArithmeticError("feasible primal/dual cost bounds crossed")
    return lower, upper, result


_DEFAULT_ADVERSARY = adversary


def solve_ea(instance, limit_seconds, solver_threads, resistance_q):
    from .baselines import _base, _ea_gamma_q, _finish

    if solver_threads < 1 or limit_seconds < 0 or not math.isfinite(limit_seconds):
        raise ValueError("positive threads and finite nonnegative budget required")
    started = time.perf_counter()
    budget = EABudget(started + limit_seconds, solver_threads)
    record = _base(instance, "cgkp19_ea", limit_seconds, solver_threads)
    gamma, q = _ea_gamma_q(instance, int(resistance_q))
    ub = best_pair = nominal_bound = rob_opt = None
    stage, complete, status = "nominal_initialization", False, "TIME_LIMIT"
    stats, enumeration, local = {}, {}, {}
    infos, checked, pruned1, pruned2, restarts = [], 0, 0, 0, 0
    removed, stage_times = 0, {}
    stage_started = started
    evaluated_lower = None
    prep_complete = False

    def update(value, pair):
        nonlocal ub, best_pair
        if ub is None or value < ub:
            ub, best_pair = value, pair

    def update_single(value, policy):
        update(value, (policy, policy))

    def enter(next_stage):
        nonlocal stage, stage_started
        now = time.perf_counter()
        stage_times[stage] = stage_times.get(stage, 0.0) + now - stage_started
        stage, stage_started = next_stage, now

    try:
        budget.check()
        space = PolicySpace(instance)
        nominal_bound, policy, _ = space.optimize(check=budget.check)
        update_single(single_cost(instance, policy), policy)
        enter("classical_robust_threshold_decomposition")
        rob_opt, policy = classical_robust(space, budget.check, update_single, stats)
        enter("local_search_section_2_2")
        local_search(instance, space, budget, update, local)
        prep_complete = True
        enter("threshold_enumeration_section_3_5")
        for policy in space.below(ub, budget.check, enumeration):
            infos.append(PolicyInfo.prepare(instance, policy, gamma))
        budget.check()
        record["threshold_enumeration_complete"] = True
        record["initial_candidate_count"] = len(infos)
        record["lb1_precomputations"] = len(infos)
        evaluated_lower = rob_opt
        enter("resistance_pair_enumeration")
        active = {info.policy for info in infos}
        use_fast_lb2 = cached_lb2 is _DEFAULT_CACHED_LB2
        use_fast_adv = adversary is _DEFAULT_ADVERSARY
        d_vals = instance.d
        gamma_num, gamma_den = gamma.numerator, gamma.denominator
        D_c = instance._exact_nominal_scaling[1]
        lb2_scale = D_c * gamma_den
        persistent_lp = (
            _PersistentAdversaryLP(instance, budget)
            if (use_fast_adv and infos)
            else None
        )
        try:
            while True:
                budget.check()
                groups = {}
                for info in infos:
                    budget.check()
                    groups.setdefault(info.resistance(ub, gamma, q), []).append(info)
                improved = False
                max_omega = int(q * gamma)
                ub_float = float(ub)
                ub_lb2_int = math.ceil(ub * lb2_scale)
                # Empty resistance groups are skipped without changing tuple order.
                keys = sorted(groups, reverse=True)
                for omega1 in keys:
                    for index, x in enumerate(groups[omega1]):
                        if x.policy not in active:
                            continue
                        x_lb1_ge_ub = x.lb1 >= ub
                        for omega2 in keys:
                            if omega1 + omega2 <= max_omega:
                                continue
                            group = groups[omega2]
                            start = index + 1 if omega1 == omega2 else 0
                            for y in group[start:]:
                                if y.policy not in active:
                                    continue
                                if (checked & 255) == 0:
                                    budget.check()
                                checked += 1
                                if x_lb1_ge_ub and y.lb1 >= ub:
                                    pruned1 += 1
                                    continue
                                if use_fast_lb2:
                                    if (
                                        _cached_lb2_int(
                                            d_vals, x, y, gamma_num, gamma_den
                                        )
                                        >= ub_lb2_int
                                    ):
                                        pruned2 += 1
                                        continue
                                else:
                                    if cached_lb2(instance, x, y, gamma) >= ub:
                                        pruned2 += 1
                                        continue
                                if persistent_lp is not None:
                                    lower, upper, _obj = persistent_lp.evaluate(
                                        x, y, ub_float
                                    )
                                    if lower is None:
                                        continue
                                    evaluated_lower = min(evaluated_lower, lower)
                                    old = ub
                                    update(upper, (x.policy, y.policy))
                                    budget.check()
                                    tolerance = 1e-8 * max(1.0, abs(float(upper)))
                                    if float(upper - lower) > tolerance:
                                        status = "NUMERICAL_STALL"
                                        raise ArithmeticError(
                                            "EA tuple primal/dual certificate gap"
                                        )
                                    if ub < old:
                                        improved = True
                                        break
                                else:
                                    lower, upper, native = adversary(
                                        instance, budget, (x.policy, y.policy)
                                    )
                                    evaluated_lower = min(evaluated_lower, lower)
                                    old = ub
                                    update(upper, (x.policy, y.policy))
                                    budget.check()
                                    if not native.optimal:
                                        raise TimeoutError("EA tuple LP incomplete")
                                    tolerance = 1e-8 * max(1.0, abs(float(upper)))
                                    if float(upper - lower) > tolerance:
                                        status = "NUMERICAL_STALL"
                                        raise ArithmeticError(
                                            "EA tuple primal/dual certificate gap"
                                        )
                                    if ub < old:
                                        improved = True
                                        break
                            if improved:
                                break
                        if improved:
                            break
                        # Section 3.4 / Algorithm 2 line 27: all relevant pairs
                        # containing this strategy are now covered. Its removal
                        # also prevents the reversed pair in other resistance bins.
                        active.remove(x.policy)
                        removed += 1
                    if improved:
                        break
                if not improved:
                    break
                restarts += 1
                infos = [
                    info
                    for info in infos
                    if info.policy in active and info.nominal < ub
                ]
                active = {info.policy for info in infos}
        finally:
            if persistent_lp is not None:
                persistent_lp.close()
        budget.check()
        complete = True
        status = "OPTIMAL_TOL"
    except TimeoutError as exc:
        record["stop_reason"] = str(exc)
        status = (
            "TIME_LIMIT"
            if (
                time.perf_counter() >= budget.deadline
                or (budget.last is not None and budget.last.budget_limited)
            )
            else "SOLVER_STOPPED"
        )
    except ArithmeticError as exc:
        record["stop_reason"] = str(exc)
        status = "NUMERICAL_STALL"
    stage_times[stage] = (
        stage_times.get(stage, 0.0) + time.perf_counter() - stage_started
    )
    lower_bound = min(ub, evaluated_lower) if complete else nominal_bound
    if complete and float(ub - lower_bound) > 1e-8 * max(1.0, abs(float(ub))):
        status = "NUMERICAL_STALL"
    record.update(
        implementation="cgkp19_ea_sections_2_2_3_algorithm2_v2",
        fidelity="paper algorithm with integral node-LP specializations",
        resistance_q=q,
        requested_resistance_q=resistance_q,
        preprocessing_complete=prep_complete,
        preprocessing_stage=stage,
        classical_robust_complete=rob_opt is not None,
        classical_robust_optimum=None if rob_opt is None else str(rob_opt),
        classical_robust_statistics=stats,
        local_search=local,
        threshold_enumeration=enumeration,
        stage_seconds=stage_times,
        fully_processed_policies_removed=removed,
        candidate_count=len(infos),
        candidate_checked=checked,
        candidate_pruned_lb1=pruned1,
        candidate_pruned_lb2=pruned2,
        restarts=restarts,
        enumeration_complete=complete,
        solver_calls=budget.calls,
        solver_call_counts=budget.counts,
        solver_seconds=budget.seconds,
        solver_call_history=budget.history,
        solver_call_history_omitted=max(0, budget.calls - len(budget.history)),
        native_solver_call_kind=budget.last_kind,
        native_objective_sense=(
            "minimize_negative_cost"
            if budget.last_kind == "adversary_lp"
            else "minimize_local_parameter_objective"
        ),
        time_budget_scope="end_to_end_including_preprocessing",
        exact_incumbent_upper=None if ub is None else str(ub),
        exact_global_lower=None if lower_bound is None else str(lower_bound),
        certificate_semantics="rational feasible witnesses; CPLEX completion within reported tolerance",
    )
    return _finish(
        record,
        started,
        status,
        None if ub is None else float(ub),
        None if lower_bound is None else float(lower_bound),
        None if best_pair is None else pair_to_dict(best_pair),
        budget.last,
    )
