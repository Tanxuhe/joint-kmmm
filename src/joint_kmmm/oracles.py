from __future__ import annotations

import heapq
import math
from dataclasses import dataclass
from fractions import Fraction
from typing import Any, Sequence

import numpy as np

from .costs import cheap_lower_bound, coordination_costs
from .exact_costs import (
    coordination_scaling,
    lower_float,
    scaled_coordination_costs,
    scaled_pair_value,
    upper_float,
)
from .model import Instance, PolicyPair


@dataclass(frozen=True)
class OracleResult:
    value: float
    pair: PolicyPair
    lower_bound: float
    upper_bound: float
    implementation: str
    diagnostics: dict[str, Any]
    exact_value: Fraction | None = None


class _Dinic:
    """Small integral max-flow helper used only by dual recovery.

    The graph has at most a constant number of group nodes; its purpose is to
    solve the bounded circulation in the complementary-slackness proof, not to
    replace the selection oracle.
    """

    def __init__(self, size: int) -> None:
        self.graph: list[list[list[int]]] = [[] for _ in range(size)]

    def add_edge(self, u: int, v: int, capacity: int) -> int:
        forward = [v, len(self.graph[v]), int(capacity)]
        reverse = [u, len(self.graph[u]), 0]
        index = len(self.graph[u])
        self.graph[u].append(forward)
        self.graph[v].append(reverse)
        return index

    def max_flow(self, source: int, sink: int) -> int:
        total = 0
        while True:
            level = [-1] * len(self.graph)
            level[source] = 0
            queue = [source]
            for u in queue:
                for v, _rev, capacity in self.graph[u]:
                    if capacity and level[v] < 0:
                        level[v] = level[u] + 1
                        queue.append(v)
            if level[sink] < 0:
                return total
            next_edge = [0] * len(self.graph)

            def dfs(u: int, amount: int) -> int:
                if u == sink:
                    return amount
                while next_edge[u] < len(self.graph[u]):
                    edge = self.graph[u][next_edge[u]]
                    v, reverse, capacity = edge
                    if capacity and level[v] == level[u] + 1:
                        pushed = dfs(v, min(amount, capacity))
                        if pushed:
                            edge[2] -= pushed
                            self.graph[v][reverse][2] += pushed
                            return pushed
                    next_edge[u] += 1
                return 0

            while True:
                pushed = dfs(source, 10**18)
                if not pushed:
                    break
                total += pushed


def _selection_dual_recovery(
    a: list[int], b: list[int], pi: list[int], p: int, v1: int, v2: int, value: int
) -> PolicyPair:
    """Recover an optimal selection pair from the dual multipliers via Appendix B.1 circulation."""
    n = len(a)
    if p == 0:
        return frozenset(), frozenset()
    if p == n:
        all_items = frozenset(range(n))
        return all_items, all_items
    # One exact recovery attempt; never enlarge the set of minimizing states.
    for _attempt in range(1):
        groups: dict[int, list[int]] = {}
        for i in range(n):
            local = (0, a[i] - v1, b[i] - v2, a[i] + b[i] + pi[i] - v1 - v2)
            minimum = min(local)
            mask = 0
            for state, candidate in enumerate(local):
                if candidate == minimum:
                    mask |= 1 << state
            groups.setdefault(mask, []).append(i)
        if any(mask in (9, 11, 13) for mask in groups):
            continue

        source, red, blue = 0, 1, 2
        sink = 3 + len(groups)
        super_source, super_sink = sink + 1, sink + 2
        flow = _Dinic(super_sink + 1)
        balance = [0] * (super_sink + 1)

        def bounded_edge(u: int, v: int, lower: int, upper: int):
            if upper < lower:
                raise ValueError("invalid bounded edge")
            edge_index = flow.add_edge(u, v, upper - lower)
            balance[u] -= lower
            balance[v] += lower
            return u, edge_index, lower, upper - lower

        bounded_edge(source, red, p, p)
        bounded_edge(source, blue, p, p)
        bounded_edge(sink, source, 0, 2 * p)
        group_edges: list[
            tuple[tuple[int, int, int, int], tuple[int, int, int, int]]
        ] = []
        group_items: list[list[int]] = []
        for group_number, (mask, indices) in enumerate(groups.items()):
            xl, xh, yl, yh = 1, 0, 1, 0
            sl, sh = 2, 0
            for state in range(4):
                if mask & (1 << state):
                    xx, yy = state & 1, (state >> 1) & 1
                    xl, xh = min(xl, xx), max(xh, xx)
                    yl, yh = min(yl, yy), max(yh, yy)
                    sl, sh = min(sl, xx + yy), max(sh, xx + yy)
            node = 3 + group_number
            rx = bounded_edge(red, node, xl * len(indices), xh * len(indices))
            ry = bounded_edge(blue, node, yl * len(indices), yh * len(indices))
            bounded_edge(node, sink, sl * len(indices), sh * len(indices))
            group_edges.append((rx, ry))
            group_items.append(indices)

        required = 0
        for node in range(sink + 1):
            if balance[node] > 0:
                flow.add_edge(super_source, node, balance[node])
                required += balance[node]
            elif balance[node] < 0:
                flow.add_edge(node, super_sink, -balance[node])
        if flow.max_flow(super_source, super_sink) != required:
            continue

        def used(reference: tuple[int, int, int, int]) -> int:
            u, edge_index, lower, capacity = reference
            residual = flow.graph[u][edge_index][2]
            return lower + capacity - residual

        states = [0] * n
        failed = False
        for group_number, indices in enumerate(group_items):
            mask = list(groups)[group_number]
            count_x = used(group_edges[group_number][0])
            count_y = used(group_edges[group_number][1])
            size = len(indices)
            overlap_low = max(0, count_x + count_y - size)
            overlap_high = min(count_x, count_y)
            if not (mask & 1):
                overlap_low = max(overlap_low, count_x + count_y - size)
                overlap_high = min(overlap_high, count_x + count_y - size)
            if not (mask & 2):
                overlap_low = max(overlap_low, count_x)
                overlap_high = min(overlap_high, count_x)
            if not (mask & 4):
                overlap_low = max(overlap_low, count_y)
                overlap_high = min(overlap_high, count_y)
            if not (mask & 8):
                overlap_high = min(overlap_high, 0)
            if overlap_low > overlap_high:
                failed = True
                break
            overlap = overlap_low
            cursor = 0
            for _ in range(overlap):
                states[indices[cursor]] = 3
                cursor += 1
            for _ in range(count_x - overlap):
                states[indices[cursor]] = 1
                cursor += 1
            for _ in range(count_y - overlap):
                states[indices[cursor]] = 2
                cursor += 1
        if failed:
            continue
        x = frozenset(i for i, state in enumerate(states) if state & 1)
        y = frozenset(i for i, state in enumerate(states) if state & 2)
        if len(x) != p or len(y) != p:
            continue
        recovered = sum(
            (a[i] if state & 1 else 0)
            + (b[i] if state & 2 else 0)
            + (pi[i] if state == 3 else 0)
            for i, state in enumerate(states)
        )
        if recovered == value:
            return x, y
    raise ArithmeticError("selection dual recovery failed")


def _selection_four_heap(a: list[float], b: list[float], pi: list[float], p: int):
    """Min-cost coordination for cardinality selection.

    The four heaps are the direct primal implementation of the exchange
    structure for the cardinality constraints.  A heap entry is versioned so
    stale entries never need an O(n) deletion.
    """
    n = len(a)
    if p == 0:
        return 0.0, (frozenset(), frozenset())
    if p == n:
        all_items = frozenset(range(n))
        return sum(a[i] + b[i] + pi[i] for i in range(n)), (all_items, all_items)
    state = [0] * n
    version = [0] * n
    heaps: list[list[tuple[float, int, int]]] = [[] for _ in range(4)]

    def update(i: int) -> None:
        version[i] += 1
        v = version[i]
        s = state[i]
        if s in (0, 2):
            heapq.heappush(heaps[0], (a[i] + (pi[i] if s == 2 else 0.0), i, v))
        if s in (0, 1):
            heapq.heappush(heaps[1], (b[i] + (pi[i] if s == 1 else 0.0), i, v))
        if s == 2:
            heapq.heappush(heaps[2], (a[i] - b[i], i, v))
        if s == 1:
            heapq.heappush(heaps[3], (b[i] - a[i], i, v))

    def clean(k: int) -> None:
        heap = heaps[k]
        while heap and heap[0][2] != version[heap[0][1]]:
            heapq.heappop(heap)

    def tops(k: int, count: int = 2):
        clean(k)
        heap = heaps[k]
        popped: list[tuple[float, int, int]] = []
        out: list[tuple[float, int, int]] = []
        while heap and len(out) < count:
            item = heapq.heappop(heap)
            if item[2] == version[item[1]]:
                out.append(item)
                popped.append(item)
        for item in popped:
            heapq.heappush(heap, item)
        return out

    for i in range(n):
        update(i)
    nx = ny = 0
    for _ in range(2 * p):
        e0 = tops(0, 1)
        e1 = tops(1, 1)
        e2 = tops(2, 2)
        e3 = tops(3, 2)
        options: list[tuple[float, int, tuple[Any, ...]]] = []
        if nx < p and e0:
            options.append((e0[0][0], 0, (e0[0],)))
        if ny < p and e1:
            options.append((e1[0][0], 1, (e1[0],)))
        if nx < p and e2 and e1:
            for left in e2:
                for right in e1:
                    if left[1] != right[1]:
                        options.append((left[0] + right[0], 2, (left, right)))
                        break
                if options and options[-1][1] == 2:
                    break
        if ny < p and e3 and e0:
            for left in e3:
                for right in e0:
                    if left[1] != right[1]:
                        options.append((left[0] + right[0], 3, (left, right)))
                        break
                if options and options[-1][1] == 3:
                    break
        if not options:
            raise ArithmeticError("selection exchange oracle found no augmenting path")
        _, kind, entries = min(options, key=lambda item: (item[0], item[1]))
        if kind == 0:
            i = entries[0][1]
            state[i] |= 1
            nx += 1
            update(i)
        elif kind == 1:
            i = entries[0][1]
            state[i] |= 2
            ny += 1
            update(i)
        elif kind == 2:
            i, j = entries[0][1], entries[1][1]
            state[i] = 1
            state[j] |= 2
            nx += 1
            update(i)
            update(j)
        else:
            i, j = entries[0][1], entries[1][1]
            state[i] = 2
            state[j] |= 1
            ny += 1
            update(i)
            update(j)
    x = frozenset(i for i, s in enumerate(state) if s & 1)
    y = frozenset(i for i, s in enumerate(state) if s & 2)
    value = sum(
        (a[i] if s & 1 else 0.0) + (b[i] if s & 2 else 0.0) + (pi[i] if s == 3 else 0.0)
        for i, s in enumerate(state)
    )
    return value, (x, y)


def _collapse(values: list[int]) -> list[int]:
    return sorted(set(values))


def _integer_order_statistic(values: list[int], index: int) -> int:
    """Exact selection: int64 introselect, or linear median-of-medians."""
    if not 0 <= index < len(values):
        raise IndexError(index)
    try:
        # NumPy checks Python integer overflow during conversion. Avoid a
        # separate Python scan of every value on each dual slice.
        array = np.asarray(values, dtype=np.int64)
    except OverflowError:
        array = None
    if array is not None:
        return int(np.partition(array, index)[index])

    def select(items: list[int], k: int) -> int:
        if len(items) <= 32:
            return sorted(items)[k]
        medians = [
            sorted(items[i : i + 5])[len(items[i : i + 5]) // 2]
            for i in range(0, len(items), 5)
        ]
        pivot = select(medians, len(medians) // 2)
        left = [value for value in items if value < pivot]
        equal = sum(value == pivot for value in items)
        if k < len(left):
            return select(left, k)
        if k < len(left) + equal:
            return pivot
        return select(
            [value for value in items if value > pivot], k - len(left) - equal
        )

    return select(values, index)


def _slice_value(
    a: list[int], b: list[int], pi: list[int], p: int, t: int
) -> tuple[int, int]:
    # min(b, a+b+pi-t) = b + min(0, a+pi-t). Fuse the two
    # traversals and avoid materializing m; all arithmetic stays integral.
    r, minimum_sum = [], 0
    for ai, bi, pp in zip(a, b, pi):
        residual = ai - t
        mi = residual if residual < 0 else 0
        penalized = residual + pp
        r.append(bi + (penalized if penalized < 0 else 0) - mi)
        minimum_sum += mi
    v2 = _integer_order_statistic(r, p - 1)
    return p * t + minimum_sum + p * v2 + sum(ri - v2 for ri in r if ri < v2), v2


def _concave_grid_max(grid: list[float], evaluate):
    if not grid:
        raise ArithmeticError("empty dual breakpoint grid")
    cache: dict[int, tuple[float, float]] = {}

    def get(i: int):
        if i not in cache:
            cache[i] = evaluate(grid[i])
        return cache[i]

    lo, hi = 0, len(grid) - 1
    while hi - lo > 6:
        width = hi - lo
        left = lo + max(1, int(round(0.38196601125 * width)))
        right = hi - max(1, int(round(0.38196601125 * width)))
        if left >= right:
            left, right = lo + width // 3, hi - width // 3
        fl = get(left)[0]
        fr = get(right)[0]
        if fl < fr:
            lo = left + 1
        elif fl > fr:
            hi = right - 1
        else:
            lo, hi = left, right
    best_i = max(range(lo, hi + 1), key=lambda i: get(i)[0])
    return get(best_i)[0], grid[best_i], get(best_i)[1], len(cache)


def _slice_value_np(
    u: np.ndarray, w: np.ndarray, pi: np.ndarray, p: int, t: int
) -> tuple[int, int]:
    """Exact int64 vectorized equivalent of _slice_value (overflow-guarded by caller)."""
    res = u - t
    m = np.minimum(0, res)
    r = w + np.minimum(0, res + pi) - m
    part = np.partition(r, p - 1)
    v2 = int(part[p - 1])
    # Exact identity: p*v2 + sum_{r_i < v2} (r_i - v2) == sum(part[:p]).
    return p * t + int(m.sum()) + int(part[:p].sum()), v2


def _selection_dual(a: list[int], b: list[int], pi: list[int], p: int):
    n = len(a)
    if p == 0:
        return 0, min(a), min(b), 0
    if p == n:
        return (
            sum(ai + bi + pp for ai, bi, pp in zip(a, b, pi)),
            max(ai + pp for ai, pp in zip(a, pi)),
            max(bi + pp for bi, pp in zip(b, pi)),
            0,
        )
    # Safe int64 threshold: 4 * n * max_abs < 2^60 < int64 max (2^63 - 1).
    max_abs = max(
        max((abs(v) for v in a), default=0),
        max((abs(v) for v in b), default=0),
        max((abs(v) for v in pi), default=0),
    )
    use_np = (max_abs * max(1, n)) < (1 << 58)
    best = (-math.inf, 0.0, 0.0, 0)
    total_calls = 0
    if use_np:
        a_arr = np.asarray(a, dtype=np.int64)
        b_arr = np.asarray(b, dtype=np.int64)
        pi_arr = np.asarray(pi, dtype=np.int64)
        for swapped, (u_arr, w_arr) in enumerate(((a_arr, b_arr), (b_arr, a_arr))):
            grid = np.unique(np.concatenate((u_arr, u_arr + pi_arr))).tolist()
            value, fixed, other, calls = _concave_grid_max(
                grid,
                lambda t, _u=u_arr, _w=w_arr: _slice_value_np(_u, _w, pi_arr, p, t),
            )
            pair = (other, fixed) if swapped else (fixed, other)
            total_calls += calls
            if value > best[0]:
                best = (value, pair[0], pair[1], calls)
    else:
        for swapped, (u, w) in enumerate(((a, b), (b, a))):
            grid = _collapse(
                [value for value in u] + [value + pp for value, pp in zip(u, pi)]
            )
            value, fixed, other, calls = _concave_grid_max(
                grid, lambda t, _u=u, _w=w: _slice_value(_u, _w, pi, p, t)
            )
            pair = (other, fixed) if swapped else (fixed, other)
            total_calls += calls
            if value > best[0]:
                best = (value, pair[0], pair[1], calls)
    return best[0], best[1], best[2], total_calls


def selection_paper_oracle(
    instance: Instance, alpha: Fraction, theta: Fraction
) -> OracleResult:
    a, b, pi, scale = scaled_coordination_costs(instance, alpha, theta)
    dual_value, v1, v2, calls = _selection_dual(a, b, pi, instance.p)
    pair = _selection_dual_recovery(a, b, pi, instance.p, v1, v2, dual_value)
    primal_value = scaled_pair_value(a, b, pi, pair)
    if primal_value != dual_value:
        raise ArithmeticError("exact selection primal/dual gap")
    exact = Fraction(primal_value, scale)
    return OracleResult(
        float(exact),
        pair,
        lower_float(exact),
        upper_float(exact),
        "selection_paper_dual",
        {
            "dual_breakpoint_calls": calls,
            "v1": str(Fraction(v1, scale)),
            "v2": str(Fraction(v2, scale)),
            "arithmetic": "scaled_integer",
            "primal_dual_gap_exact": "0",
        },
        exact,
    )


def selection_reference_oracle(
    instance: Instance, alpha: Fraction, theta: Fraction
) -> OracleResult:
    """Independent primal four-heap reference for small-instance checking."""
    a, b, pi = coordination_costs(instance, alpha, theta)
    value, pair = _selection_four_heap(a, b, pi, instance.p)
    return OracleResult(
        float(value),
        pair,
        float(value),
        float(value),
        "selection_four_heap_reference",
        {},
    )


def unconstrained_binary_oracle(
    instance: Instance, alpha: Fraction, theta: Fraction
) -> OracleResult:
    nominal, scale, an, bn, ad, bd, threshold = coordination_scaling(
        instance, alpha, theta
    )
    total_nominal = an + bn
    x: set[int] = set()
    y: set[int] = set()
    value = 0
    for i, (ci, di) in enumerate(zip(nominal, instance.d)):
        da, db, both = ad * di - threshold, bd * di - threshold, scale * di - threshold
        ai = an * ci + (da if da > 0 else 0)
        bi = bn * ci + (db if db > 0 else 0)
        shared = total_nominal * ci + (both if both > 0 else 0)
        # Strict improvement preserves the lowest-index state under ties.
        local, state = 0, 0
        if ai < local:
            local, state = ai, 1
        if bi < local:
            local, state = bi, 2
        if shared < local:
            local, state = shared, 3
        value += local
        if state & 1:
            x.add(i)
        if state & 2:
            y.add(i)
    pair = frozenset(x), frozenset(y)
    exact = Fraction(value, scale)
    return OracleResult(
        float(exact),
        pair,
        lower_float(exact),
        upper_float(exact),
        "unconstrained_binary_linear",
        {"items": instance.n, "arithmetic": "scaled_integer"},
        exact,
    )


@dataclass(frozen=True, slots=True)
class _Path:
    edge: int | None
    parts: tuple[_Path, ...]
    a_cost: int
    b_cost: int


@dataclass(frozen=True, slots=True)
class _SPTriple:
    x: _Path
    y: _Path
    coord_value: int
    shortest_a: _Path
    shortest_b: _Path


def _sp_node(
    node: dict[str, Any],
    children: list[_SPTriple],
    a: list[int],
    b: list[int],
    pi: list[int],
) -> _SPTriple:
    kind = node["type"]
    if kind == "edge":
        i = int(node["edge"])
        path = _Path(i, (), a[i], b[i])
        return _SPTriple(path, path, a[i] + b[i] + pi[i], path, path)
    if kind == "series":

        def concat(paths: tuple[_Path, ...]) -> _Path:
            return _Path(
                None,
                paths,
                sum(path.a_cost for path in paths),
                sum(path.b_cost for path in paths),
            )

        return _SPTriple(
            concat(tuple(child.x for child in children)),
            concat(tuple(child.y for child in children)),
            sum(child.coord_value for child in children),
            concat(tuple(child.shortest_a for child in children)),
            concat(tuple(child.shortest_b for child in children)),
        )
    if kind == "parallel":
        best_pair = min(
            [(child.x, child.y, child.coord_value) for child in children],
            key=lambda item: item[2],
        )
        # For different parallel branches the interaction term is zero, so
        # only the shortest-a path on one branch and shortest-b path on the
        # other branch are needed.  Find the smallest and second-smallest
        # shortest-a branch costs once; each b branch then chooses the best
        # a branch with a different index.  This replaces the old all-pairs
        # loop with O(number of children), and the full decomposition remains
        # O(m) in the number of edges.
        first_a: tuple[int, int] | None = None
        second_a: tuple[int, int] | None = None
        for index, child in enumerate(children):
            value = child.shortest_a.a_cost
            if first_a is None or value < first_a[0]:
                second_a = first_a
                first_a = (value, index)
            elif second_a is None or value < second_a[0]:
                second_a = (value, index)
        if first_a is not None and second_a is not None:
            for index, right in enumerate(children):
                left_index = first_a[1] if first_a[1] != index else second_a[1]
                left = children[left_index]
                candidate = (
                    left.shortest_a,
                    right.shortest_b,
                    left.shortest_a.a_cost + right.shortest_b.b_cost,
                )
                if candidate[2] < best_pair[2]:
                    best_pair = candidate
        shortest_a = min(
            (child.shortest_a for child in children), key=lambda path: path.a_cost
        )
        shortest_b = min(
            (child.shortest_b for child in children), key=lambda path: path.b_cost
        )
        return _SPTriple(
            best_pair[0], best_pair[1], best_pair[2], shortest_a, shortest_b
        )
    raise ValueError(f"unknown SP node {kind!r}")


def _sp_combine(
    instance: Instance, node: dict[str, Any], a: list[int], b: list[int], pi: list[int]
) -> tuple[_SPTriple, int]:
    """Iterative postorder DP, with O(m) scalar/trace-pointer operations."""
    stack = [(node, False)]
    completed: dict[int, _SPTriple] = {}
    visited = 0
    while stack:
        current, ready = stack.pop()
        if current["type"] == "edge" or ready:
            children = [
                completed.pop(id(child)) for child in current.get("children", [])
            ]
            completed[id(current)] = _sp_node(current, children, a, b, pi)
            visited += 1
        else:
            stack.append((current, True))
            stack.extend((child, False) for child in reversed(current["children"]))
    return completed[id(node)], visited


def _path_edges(path: _Path) -> tuple[frozenset[int], int]:
    stack = [path]
    edges: list[int] = []
    visits = 0
    while stack:
        current = stack.pop()
        visits += 1
        if current.edge is not None:
            edges.append(current.edge)
        else:
            stack.extend(current.parts)
    return frozenset(edges), visits


def series_parallel_path_oracle(
    instance: Instance, alpha: Fraction, theta: Fraction
) -> OracleResult:
    a, b, pi, scale = scaled_coordination_costs(instance, alpha, theta)
    if instance.sp_tree is None:
        raise ValueError("series-parallel path instance has no decomposition tree")
    compiled = instance._compiled_sp_tree
    node_count = len(compiled)
    sa = [0] * node_count
    sb = [0] * node_count
    cc = [0] * node_count
    choice_a = [0] * node_count
    choice_b = [0] * node_count
    choice_cl = [0] * node_count
    choice_cr = [-1] * node_count

    for idx, (kind, payload) in enumerate(compiled):
        if kind == 0:
            e = payload
            ae = a[e]
            be = b[e]
            sa[idx] = ae
            sb[idx] = be
            cc[idx] = ae + be + pi[e]
        elif kind == 1:
            if len(payload) == 2:
                c0, c1 = payload
                sa[idx] = sa[c0] + sa[c1]
                sb[idx] = sb[c0] + sb[c1]
                cc[idx] = cc[c0] + cc[c1]
            else:
                sa[idx] = sum(sa[c] for c in payload)
                sb[idx] = sum(sb[c] for c in payload)
                cc[idx] = sum(cc[c] for c in payload)
        else:
            # Parallel node: single pass for best_a, second_a, best_b, best_cc.
            first_a_val = second_a_val = None
            first_a_c = second_a_c = -1
            best_b_val = None
            best_b_c = -1
            best_cc_val = None
            best_cc_c = -1
            for c in payload:
                va = sa[c]
                if first_a_val is None or va < first_a_val:
                    second_a_val, second_a_c = first_a_val, first_a_c
                    first_a_val, first_a_c = va, c
                elif second_a_val is None or va < second_a_val:
                    second_a_val, second_a_c = va, c
                vb = sb[c]
                if best_b_val is None or vb < best_b_val:
                    best_b_val, best_b_c = vb, c
                vc = cc[c]
                if best_cc_val is None or vc < best_cc_val:
                    best_cc_val, best_cc_c = vc, c
            best_l, best_r = best_cc_c, -1
            if second_a_val is not None:
                for c in payload:
                    left_c = first_a_c if first_a_c != c else second_a_c
                    left_v = first_a_val if first_a_c != c else second_a_val
                    cand = left_v + sb[c]
                    if cand < best_cc_val:
                        best_cc_val = cand
                        best_l, best_r = left_c, c
            sa[idx] = first_a_val
            sb[idx] = best_b_val
            cc[idx] = best_cc_val
            choice_a[idx] = first_a_c
            choice_b[idx] = best_b_c
            choice_cl[idx] = best_l
            choice_cr[idx] = best_r

    # Lightweight iterative traceback visiting only the winning paths.
    x_edges: list[int] = []
    y_edges: list[int] = []
    visits = 0

    def trace_single(root_idx: int, choices: list[int], out: list[int]) -> None:
        nonlocal visits
        st = [root_idx]
        while st:
            u = st.pop()
            visits += 1
            k, pl = compiled[u]
            if k == 0:
                out.append(pl)
            elif k == 1:
                st.extend(pl)
            else:
                st.append(choices[u])

    coupled_stack = [node_count - 1]
    while coupled_stack:
        u = coupled_stack.pop()
        visits += 1
        k, pl = compiled[u]
        if k == 0:
            x_edges.append(pl)
            y_edges.append(pl)
        elif k == 1:
            coupled_stack.extend(pl)
        else:
            rc = choice_cr[u]
            if rc == -1:
                coupled_stack.append(choice_cl[u])
            else:
                trace_single(choice_cl[u], choice_a, x_edges)
                trace_single(rc, choice_b, y_edges)

    pair = frozenset(x_edges), frozenset(y_edges)
    coord_value = cc[-1]
    if scaled_pair_value(a, b, pi, pair) != coord_value:
        raise ArithmeticError("SP recovery value mismatch")
    exact = Fraction(coord_value, scale)
    lower = Fraction(sa[-1] + sb[-1], scale)
    return OracleResult(
        float(exact),
        pair,
        lower_float(lower),
        upper_float(exact),
        "series_parallel_path_decomposition",
        {
            "edges": instance.n,
            "shortest_a": float(Fraction(sa[-1], scale)),
            "shortest_b": float(Fraction(sb[-1], scale)),
            "dp_nodes": node_count,
            "trace_nodes": visits,
            "arithmetic": "scaled_integer",
        },
        exact,
    )


def _exact_knapsack_lp(
    costs: Sequence[int], weights: tuple[int, ...], capacity: int
) -> Fraction:
    """Exact rational Dantzig LP relaxation for Min-Knapsack (w^T x >= capacity)."""
    rem = int(capacity)
    total = Fraction(0)
    pos: list[int] = []
    for i, (ci, wi) in enumerate(zip(costs, weights)):
        if ci <= 0:
            total += ci
            rem -= wi
        elif wi > 0:
            pos.append(i)
    if rem <= 0:
        return total
    pos.sort(key=lambda i: (Fraction(costs[i], weights[i]), i))
    for i in pos:
        wi = weights[i]
        if wi <= rem:
            total += costs[i]
            rem -= wi
        else:
            total += Fraction(costs[i] * rem, wi)
            rem = 0
            break
    return total


class _PersistentKnapsackMIP:
    """Reusable process-local CPLEX MIP for k=2 Min-Knapsack coordination.

    Keeps the 2n binary variables, n continuous interaction variables z_i, and
    all knapsack/McCormick-lower constraints fixed across candidates; each call
    only updates linear objective coefficients and optional uppercutoff in-place.
    """

    def __init__(self, weights: tuple[int, ...], capacity: int):
        from .cplex_adapter import _configure, _cplex

        self.n = len(weights)
        self.weights = weights
        self.capacity = capacity
        cplex = _cplex()
        self.model = cplex.Cplex()
        _configure(
            self.model, threads=1, time_limit=None, mip_rel_gap=1e-9, mip_abs_gap=1e-9
        )
        n = self.n
        types = [self.model.variables.type.binary] * (2 * n) + [
            self.model.variables.type.continuous
        ] * n
        self.model.variables.add(
            obj=[0.0] * (3 * n),
            lb=[0.0] * (3 * n),
            ub=[1.0] * (3 * n),
            types=types,
        )
        w_f = [float(v) for v in weights]
        idx_x = list(range(n))
        idx_y = [n + i for i in range(n)]
        lin_expr = [[idx_x, w_f], [idx_y, w_f]]
        senses = ["G", "G"]
        rhs = [float(capacity), float(capacity)]
        for i in range(n):
            lin_expr.append([[i, n + i, 2 * n + i], [1.0, 1.0, -1.0]])
            senses.append("L")
            rhs.append(1.0)
        self.model.linear_constraints.add(lin_expr=lin_expr, senses=senses, rhs=rhs)

    def close(self) -> None:
        if self.model is not None:
            self.model.end()
            self.model = None

    def solve(self, obj: list[float], upper_cutoff: float | None = None):
        self.model.objective.set_linear(list(enumerate(obj)))
        if upper_cutoff is not None and math.isfinite(upper_cutoff):
            self.model.parameters.mip.tolerances.uppercutoff.set(float(upper_cutoff))
        else:
            self.model.parameters.mip.tolerances.uppercutoff.set(1e75)
        self.model.solve()
        status_code = int(self.model.solution.get_status())
        if status_code in {103, 118, 119} and upper_cutoff is not None:
            return status_code, None, None, None
        if status_code not in {1, 101, 102}:
            status_str = str(self.model.solution.get_status_string())
            raise RuntimeError(
                f"min_knapsack coordination MIP failed: {status_str} ({status_code})"
            )
        vals = self.model.solution.get_values()
        try:
            best_bound = float(self.model.solution.MIP.get_best_objective())
        except Exception:
            best_bound = None
        try:
            nodes = int(self.model.solution.MIP.get_num_nodes())
        except Exception:
            nodes = None
        return status_code, vals, best_bound, nodes


_KNAPSACK_MIP_CACHE: dict[tuple[tuple[int, ...], int], _PersistentKnapsackMIP] = {}


def _cleanup_knapsack_cache() -> None:
    for solver in list(_KNAPSACK_MIP_CACHE.values()):
        try:
            solver.close()
        except Exception:
            pass
    _KNAPSACK_MIP_CACHE.clear()


import atexit

atexit.register(_cleanup_knapsack_cache)


def _get_knapsack_mip(
    weights: tuple[int, ...], capacity: int
) -> _PersistentKnapsackMIP:
    key = (weights, capacity)
    solver = _KNAPSACK_MIP_CACHE.get(key)
    if solver is None:
        if len(_KNAPSACK_MIP_CACHE) >= 2:
            old_key = next(iter(_KNAPSACK_MIP_CACHE))
            _KNAPSACK_MIP_CACHE.pop(old_key).close()
        solver = _PersistentKnapsackMIP(weights, capacity)
        _KNAPSACK_MIP_CACHE[key] = solver
    return solver


def min_knapsack_oracle(
    instance: Instance,
    alpha: Fraction,
    theta: Fraction,
    *,
    upper_cutoff: float | None = None,
) -> OracleResult:
    """Exact MIP coordination oracle for k=2 Min-Knapsack (w^T x >= W, w^T y >= W).

    Reuses a process-local persistent CPLEX MIP model across candidates and
    supports an optional CPLEX uppercutoff for single-Gamma point solves.
    """
    if instance.weights is None:
        raise ValueError("min_knapsack instance has no weights")
    a, b, pi, scale = scaled_coordination_costs(instance, alpha, theta)
    n = instance.n
    w = instance.weights
    cap = instance.capacity
    inv_scale = 1.0 / float(scale)
    obj = (
        [v * inv_scale for v in a]
        + [v * inv_scale for v in b]
        + [v * inv_scale for v in pi]
    )
    solver = _get_knapsack_mip(w, cap)
    status_code, vals, best_bound, nodes = solver.solve(obj, upper_cutoff=upper_cutoff)
    if vals is None and upper_cutoff is not None:
        return OracleResult(
            float(upper_cutoff),
            (frozenset(), frozenset()),
            float(upper_cutoff),
            float(upper_cutoff),
            "min_knapsack_cplex_mip",
            {
                "n": n,
                "capacity": cap,
                "cplex_status": status_code,
                "cutoff_pruned": True,
            },
            None,
        )
    assert vals is not None
    x = frozenset(i for i in range(n) if vals[i] >= 0.5)
    y = frozenset(i for i in range(n) if vals[n + i] >= 0.5)
    if sum(w[i] for i in x) < cap or sum(w[i] for i in y) < cap:
        raise ArithmeticError(
            "min_knapsack coordination MIP returned infeasible policy"
        )
    pair = (x, y)
    exact = Fraction(scaled_pair_value(a, b, pi, pair), scale)
    lb_val = (
        lower_float(exact)
        if best_bound is None
        else min(lower_float(exact), float(best_bound))
    )
    return OracleResult(
        float(exact),
        pair,
        lb_val,
        upper_float(exact),
        "min_knapsack_cplex_mip",
        {
            "n": n,
            "capacity": cap,
            "cplex_status": status_code,
            "mip_nodes": nodes,
            "cutoff_pruned": False,
        },
        exact,
    )


def solve_coordination(
    instance: Instance,
    alpha: Fraction,
    theta: Fraction,
    *,
    upper_cutoff: float | None = None,
) -> OracleResult:
    if instance.problem_type == "selection":
        return selection_paper_oracle(instance, alpha, theta)
    if instance.problem_type == "unconstrained_binary":
        return unconstrained_binary_oracle(instance, alpha, theta)
    if instance.problem_type == "series_parallel_path":
        return series_parallel_path_oracle(instance, alpha, theta)
    if instance.problem_type == "min_knapsack":
        return min_knapsack_oracle(instance, alpha, theta, upper_cutoff=upper_cutoff)
    raise ValueError(instance.problem_type)


def coordination_lower_bound(
    instance: Instance, alpha: Fraction, theta: Fraction
) -> float:
    if instance.problem_type in {"selection", "unconstrained_binary", "min_knapsack"}:
        # For a minimization PCoord, dropping the nonnegative interaction term
        # gives a relaxation.  This is a valid bound on H(alpha,theta), but it
        # cannot be combined with an arbitrary incumbent if the incumbent is
        # already based on the robust value of a policy pair; the caller adds
        # Gamma*theta exactly once.
        return cheap_lower_bound(instance, alpha, theta)
    if instance.problem_type != "series_parallel_path":
        raise NotImplementedError(instance.problem_type)
    a, b, _ = coordination_costs(instance, alpha, theta)
    if instance.sp_tree is None:
        raise ValueError("series-parallel path instance has no decomposition tree")

    # The path oracle's shortest-a/shortest-b values are a valid independent
    # relaxation of the coupled PCoord objective.
    def shortest(node: dict[str, Any], costs: list[float]) -> float:
        if node["type"] == "edge":
            return costs[int(node["edge"])]
        vals = [shortest(child, costs) for child in node["children"]]
        return sum(vals) if node["type"] == "series" else min(vals)

    return shortest(instance.sp_tree, a) + shortest(instance.sp_tree, b)


def exact_coordination_lower_bound(
    instance: Instance, alpha: Fraction, theta: Fraction
) -> Fraction:
    """Exact candidate relaxation for exact dominance on any budget domain."""
    a, b, pi, scale = scaled_coordination_costs(instance, alpha, theta)
    if instance.problem_type == "selection":
        value = sum(sorted(a)[: instance.p]) + sum(sorted(b)[: instance.p])
        return Fraction(value, scale)
    if instance.problem_type == "unconstrained_binary":
        value = sum(min(0, ai, bi, ai + bi + pp) for ai, bi, pp in zip(a, b, pi))
        return Fraction(value, scale)
    if instance.problem_type == "min_knapsack":
        if instance.weights is None:
            raise ValueError("missing min_knapsack weights")
        lp_a = _exact_knapsack_lp(a, instance.weights, instance.capacity)
        lp_b = _exact_knapsack_lp(b, instance.weights, instance.capacity)
        return (lp_a + lp_b) / scale
    if instance.problem_type == "series_parallel_path":
        if instance.sp_tree is None:
            raise ValueError("missing SP tree")
        stack = [(instance.sp_tree, False)]
        values: dict[int, tuple[int, int]] = {}
        while stack:
            node, ready = stack.pop()
            if node["type"] == "edge":
                i = int(node["edge"])
                values[id(node)] = a[i], b[i]
            elif ready:
                children = [values.pop(id(child)) for child in node["children"]]
                combine = sum if node["type"] == "series" else min
                values[id(node)] = (
                    combine(child[0] for child in children),
                    combine(child[1] for child in children),
                )
            else:
                stack.append((node, True))
                stack.extend((child, False) for child in reversed(node["children"]))
        value = sum(values[id(instance.sp_tree)])
        return Fraction(value, scale)
    raise ValueError(instance.problem_type)
