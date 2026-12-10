"""Generate seeded benchmark instances for the feasible sets in Section 6.1."""

from __future__ import annotations

import argparse
import json
import math
import random
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]


def _gamma(gamma_kind: str, n: int, rng: random.Random) -> float:
    if gamma_kind == "half":
        return 0.5 * n
    if gamma_kind == "quarter":
        return 0.25 * n
    if gamma_kind == "unit":
        return 1.0
    raise ValueError(gamma_kind)


def _sample_controlled_q_deviations(
    n: int, q_target: int, d_max: int, rng: random.Random
) -> list[int]:
    """Sample n positive integer deviations with exact distinct count q_target (when n >= q_target)."""
    if q_target < 1:
        raise ValueError("controlled_q must be >= 1")
    if q_target > d_max:
        raise ValueError(f"controlled_q ({q_target}) cannot exceed d_max ({d_max})")
    levels = sorted(rng.sample(range(1, d_max + 1), q_target))
    if n < q_target:
        return [rng.choice(levels) for _ in range(n)]
    # Guarantee every selected level appears at least once so q == q_target exactly.
    d = list(levels) + [rng.choice(levels) for _ in range(n - q_target)]
    rng.shuffle(d)
    return d


def _selection_costs(
    family: str,
    n: int,
    rng: random.Random,
    *,
    d_max: int = 100,
    controlled_q: int | None = None,
) -> tuple[list[int], list[int]]:
    if controlled_q is not None:
        if family == "iid":
            c = [rng.randint(1, 100) for _ in range(n)]
        elif family == "near_tie":
            center = rng.randint(35, 65)
            c = [max(1, min(100, center + rng.randint(-3, 3))) for _ in range(n)]
        elif family == "anticorrelated":
            c = [rng.randint(1, 10) for _ in range(n)]
        else:
            c = [rng.randint(1, 100) for _ in range(n)]
        d = _sample_controlled_q_deviations(n, controlled_q, d_max, rng)
        return c, d

    if family == "iid":
        return (
            [rng.randint(1, 100) for _ in range(n)],
            [rng.randint(1, d_max) for _ in range(n)],
        )
    if family == "common_upper":
        c = [rng.randint(1, 100) for _ in range(n)]
        return c, [100 - value for value in c]
    if family == "anticorrelated":
        # Goerigk & Khosravi (2024, COR 166, §3.2.2) MM-B-2:
        # c_i in {1..10}, d_i in {100 - c_i - 1 .. 100}.
        c = [rng.randint(1, 10) for _ in range(n)]
        return c, [rng.randint(100 - value - 1, 100) for value in c]
    if family == "near_tie":
        center = rng.randint(35, 65)
        c = [max(1, min(100, center + rng.randint(-3, 3))) for _ in range(n)]
        return c, [rng.randint(1, d_max) for _ in range(n)]
    raise ValueError(f"unknown selection family {family!r}")


def _binary_costs(
    family: str,
    n: int,
    rng: random.Random,
    *,
    d_max: int = 100,
    controlled_q: int | None = None,
) -> tuple[list[int], list[int]]:
    if controlled_q is not None:
        # Ensure minimum deviation >= 2 when contested so -d_i < c_i < 0 is nonempty.
        if family in {"contested_iid", "contested_anticorrelated"}:
            if controlled_q > d_max - 1:
                raise ValueError(
                    f"controlled_q ({controlled_q}) exceeds available deviations in [2, {d_max}]"
                )
            levels = sorted(rng.sample(range(2, d_max + 1), controlled_q))
            if n < controlled_q:
                d = [rng.choice(levels) for _ in range(n)]
            else:
                d = list(levels) + [rng.choice(levels) for _ in range(n - controlled_q)]
                rng.shuffle(d)
            c = [rng.randint(-val + 1, -1) for val in d]
            return c, d
        d = _sample_controlled_q_deviations(n, controlled_q, d_max, rng)
        c = [rng.randint(-100, 100) for _ in range(n)]
        return c, d

    if family == "contested_iid":
        # 100% active/contested coordinates: -d_i < c_i < 0 for every i.
        lo_d = min(10, max(2, d_max))
        d = [rng.randint(lo_d, max(lo_d, d_max)) for _ in range(n)]
        c = [rng.randint(-val + 1, -1) for val in d]
        return c, d
    if family == "contested_anticorrelated":
        # Strongly attractive nominally (-c_i in [40, 90]) and strongly penalized
        # under full attack (c_i + d_i in [10, 60]), 100% contested.
        c = [-rng.randint(40, 90) for _ in range(n)]
        d = [-val + rng.randint(10, 60) for val in c]
        return c, d
    if family == "signed_mixed":
        # Diagnostic mixed regime: ~70% contested, ~15% always-on, ~15% always-off.
        c, d = [], []
        n_contested = int(round(0.70 * n))
        n_always_on = int(round(0.15 * n))
        n_always_off = max(0, n - n_contested - n_always_on)
        roles = (
            ["contested"] * n_contested
            + ["always_on"] * n_always_on
            + ["always_off"] * n_always_off
        )
        while len(roles) < n:
            roles.append("contested")
        rng.shuffle(roles)
        for role in roles[:n]:
            if role == "contested":
                di = rng.randint(10, max(10, d_max))
                ci = rng.randint(-di + 1, -1)
            elif role == "always_on":
                di = rng.randint(1, max(1, d_max // 2))
                ci = -di - rng.randint(0, 40)
            else:
                di = rng.randint(1, max(1, d_max))
                ci = rng.randint(0, 80)
            c.append(ci)
            d.append(di)
        return c, d
    if family == "signed_iid":
        return (
            [rng.randint(-100, 100) for _ in range(n)],
            [rng.randint(1, d_max) for _ in range(n)],
        )
    if family == "negative_high_deviation":
        c = [
            rng.randint(-80, 20) if i < n // 2 else rng.randint(1, 100)
            for i in range(n)
        ]
        d = [rng.randint(60, 100) if value < 0 else rng.randint(1, 50) for value in c]
        return c, d
    if family == "near_zero":
        return (
            [rng.randint(-10, 10) for _ in range(n)],
            [rng.randint(1, 40) for _ in range(n)],
        )
    raise ValueError(f"unknown unconstrained_binary family {family!r}")


def _compress_sp_tree(node: dict[str, Any]) -> dict[str, Any]:
    if node["type"] == "edge":
        return node
    flat: list[dict[str, Any]] = []
    for child in node["children"]:
        compressed = _compress_sp_tree(child)
        if compressed["type"] == node["type"]:
            flat.extend(compressed["children"])
        else:
            flat.append(compressed)
    return {"type": node["type"], "children": flat}


def _sp_tree_stats(node: dict[str, Any]) -> tuple[int, int, int]:
    """Return exact (min_path_edges, max_path_edges, path_count) for an SP tree."""
    if node["type"] == "edge":
        return 1, 1, 1
    subs = [_sp_tree_stats(child) for child in node["children"]]
    if node["type"] == "series":
        lo = sum(item[0] for item in subs)
        hi = sum(item[1] for item in subs)
        count = 1
        for item in subs:
            count *= item[2]
        return lo, hi, count
    lo = min(item[0] for item in subs)
    hi = max(item[1] for item in subs)
    count = sum(item[2] for item in subs)
    return lo, hi, count


def _sp_nominal_path_len(node: dict[str, Any], costs: list[int]) -> tuple[int, int]:
    """Return (nominal_shortest_path_cost, edge_count_of_nominal_shortest_path)."""
    if node["type"] == "edge":
        return costs[int(node["edge"])], 1
    subs = [_sp_nominal_path_len(child, costs) for child in node["children"]]
    if node["type"] == "series":
        return sum(c for c, _ in subs), sum(length for _, length in subs)
    return min(subs, key=lambda item: (item[0], item[1]))


def _sp_tree(branches: int, chain_length: int) -> tuple[dict[str, Any], int]:
    edge = 0

    def branch() -> dict[str, Any]:
        nonlocal edge
        children = []
        for _ in range(chain_length):
            children.append({"type": "edge", "edge": edge})
            edge += 1
        if len(children) == 1:
            return children[0]
        return {"type": "series", "children": children}

    children = [branch() for _ in range(branches)]
    if len(children) == 1:
        return children[0], edge
    return {"type": "parallel", "children": children}, edge


def _sp_nested_tree(pair_count: int) -> tuple[dict[str, Any], int]:
    """Series of parallel edge pairs; it has 2**pair_count paths."""
    edge = 0
    children: list[dict[str, Any]] = []
    for _ in range(pair_count):
        children.append(
            {
                "type": "parallel",
                "children": [
                    {"type": "edge", "edge": edge},
                    {"type": "edge", "edge": edge + 1},
                ],
            }
        )
        edge += 2
    if len(children) == 1:
        return children[0], edge
    return {"type": "series", "children": children}, edge


def _sp_random_tree(
    m: int,
    rng: random.Random,
    *,
    p_parallel: float = 0.5,
    stages: int | None = None,
) -> tuple[dict[str, Any], int]:
    """Construct a balanced random two-terminal series-parallel graph with a series root."""
    if m < 2:
        raise ValueError("series-parallel path needs at least two edges")
    next_edge = 0

    def build_sub(k: int) -> dict[str, Any]:
        nonlocal next_edge
        if k == 1:
            e = next_edge
            next_edge += 1
            return {"type": "edge", "edge": e}
        if k == 2:
            kind = "parallel" if rng.random() < p_parallel else "series"
            return {"type": kind, "children": [build_sub(1), build_sub(1)]}
        lo = max(1, int(math.ceil(0.30 * k)))
        hi = min(k - 1, int(math.floor(0.70 * k)))
        if lo > hi:
            lo = hi = k // 2
        k1 = rng.randint(lo, hi)
        k2 = k - k1
        kind = "parallel" if rng.random() < p_parallel else "series"
        return {"type": kind, "children": [build_sub(k1), build_sub(k2)]}

    if stages is None:
        num_stages = 1 if m < 4 else min(4, m // 2)
    else:
        num_stages = max(1, min(int(stages), m))

    if num_stages == 1:
        tree = _compress_sp_tree(build_sub(m))
        return tree, next_edge

    # Partition m edges into num_stages positive balanced stage sizes.
    stage_sizes: list[int] = []
    remaining = m
    for idx in range(num_stages):
        left_stages = num_stages - idx
        if left_stages == 1:
            stage_sizes.append(remaining)
        else:
            avg = remaining / left_stages
            lo_s = max(
                2 if remaining >= 2 * left_stages else 1, int(math.floor(0.8 * avg))
            )
            hi_s = min(
                remaining - (left_stages - 1), max(lo_s, int(math.ceil(1.2 * avg)))
            )
            size_s = rng.randint(lo_s, hi_s)
            stage_sizes.append(size_s)
            remaining -= size_s

    children = [build_sub(sz) for sz in stage_sizes]
    tree = _compress_sp_tree({"type": "series", "children": children})
    return tree, next_edge


def _sp_shape(
    m: int,
    profile: str,
    rng: random.Random | None = None,
    *,
    p_parallel: float = 0.5,
) -> tuple[dict[str, Any], int, dict[str, Any]]:
    if m < 2:
        raise ValueError("series-parallel path needs at least two edges")
    if profile == "random_sp":
        gen_rng = random.Random(0) if rng is None else rng
        tree, edge_count = _sp_random_tree(m, gen_rng, p_parallel=p_parallel)
        lo_len, hi_len, path_count = _sp_tree_stats(tree)
        meta: dict[str, Any] = {
            "graph_profile": profile,
            "p_parallel": p_parallel,
            "min_path_len": lo_len,
            "max_path_len": hi_len,
            "path_count_log2": round(math.log2(path_count), 3)
            if path_count > 0
            else 0.0,
        }
        if path_count <= 10**12:
            meta["path_count"] = path_count
        return tree, edge_count, meta
    if profile == "nested":
        if m % 2:
            raise ValueError("nested profile requires an even edge count")
        tree, edge_count = _sp_nested_tree(m // 2)
        lo_len, hi_len, path_count = _sp_tree_stats(tree)
        return (
            tree,
            edge_count,
            {
                "graph_profile": profile,
                "parallel_nodes": m // 2,
                "series_nodes": 1,
                "min_path_len": lo_len,
                "max_path_len": hi_len,
                "path_count_log2": m // 2,
            },
        )
    if profile != "wide":
        raise ValueError(f"unknown SP graph_profile {profile!r}")
    branches = min(12, max(2, m // max(2, int(m**0.5))))
    while m % branches and branches > 2:
        branches -= 1
    if m % branches:
        branches, chain_length = 2, m // 2
    else:
        chain_length = m // branches
    tree, edge_count = _sp_tree(branches, chain_length)
    return (
        tree,
        edge_count,
        {
            "graph_profile": profile,
            "parallel_branches": branches,
            "series_chain_length": chain_length,
            "min_path_len": chain_length,
            "max_path_len": chain_length,
            "path_count": branches,
            "path_count_log2": round(math.log2(branches), 3),
        },
    )


def _sp_costs(
    family: str,
    m: int,
    rng: random.Random,
    *,
    d_max: int = 100,
    controlled_q: int | None = None,
) -> tuple[list[int], list[int]]:
    if controlled_q is not None:
        c = (
            [rng.randint(20, 100) for _ in range(m)]
            if family == "proportional"
            else [rng.randint(1, 100) for _ in range(m)]
        )
        d = _sample_controlled_q_deviations(m, controlled_q, d_max, rng)
        return c, d

    if family == "iid":
        return (
            [rng.randint(1, 100) for _ in range(m)],
            [rng.randint(1, d_max) for _ in range(m)],
        )
    if family == "proportional":
        # HKW15 / CGKP19-inspired proportional travel-time uncertainty:
        # c_e in {20..100}, d_e = max(1, floor(delta_e * c_e)), delta_e in [0.25, 0.75].
        c = [rng.randint(20, 100) for _ in range(m)]
        d = [max(1, int(math.floor(rng.uniform(0.25, 0.75) * val))) for val in c]
        return c, d
    if family == "branch_tie":
        return (
            [50 + rng.randint(-8, 8) for _ in range(m)],
            [rng.randint(1, d_max) for _ in range(m)],
        )
    if family == "anticorrelated":
        c = [rng.randint(1, 20) for _ in range(m)]
        return c, [max(1, 100 - 3 * value + rng.randint(-5, 5)) for value in c]
    raise ValueError(f"unknown series_parallel_path family {family!r}")


def _knapsack_data(
    family: str,
    n: int,
    rng: random.Random,
    *,
    capacity_ratio: float = 0.35,
    d_max: int = 100,
    controlled_q: int | None = None,
) -> tuple[list[int], list[int], list[int], int]:
    """Min-Knapsack (w^T x >= W) families following CGKP19 §4.2.1."""
    if family == "iid":
        # Exact CGKP19 §4.2.1: c_i, w_i ~ U{1..100}, W = floor(0.35 * sum w_i), d_i ~ U{1..c_i}.
        c = [rng.randint(1, 100) for _ in range(n)]
        w = [rng.randint(1, 100) for _ in range(n)]
        d = (
            _sample_controlled_q_deviations(n, controlled_q, d_max, rng)
            if controlled_q is not None
            else [rng.randint(1, val) for val in c]
        )
    elif family == "correlated":
        # Tightly correlated cost-to-weight ratios (Pisinger / Martello-Toth style).
        w = [rng.randint(1, 100) for _ in range(n)]
        c = [wi + rng.randint(1, 20) for wi in w]
        d = (
            _sample_controlled_q_deviations(n, controlled_q, d_max, rng)
            if controlled_q is not None
            else [rng.randint(1, min(d_max, val)) for val in c]
        )
    elif family == "anticorrelated":
        # Cheap nominal items carry the largest deviations.
        w = [rng.randint(20, 100) for _ in range(n)]
        c = [rng.randint(1, 20) for _ in range(n)]
        d = (
            _sample_controlled_q_deviations(n, controlled_q, d_max, rng)
            if controlled_q is not None
            else [rng.randint(max(1, 100 - val - 1), 100) for val in c]
        )
    else:
        raise ValueError(f"unknown min_knapsack family {family!r}")
    cap = max(1, int(math.floor(float(capacity_ratio) * sum(w))))
    cap = min(cap, sum(w))
    return c, d, w, cap


def _common_deviation_meta(d: list[int]) -> dict[str, int]:
    pos = [v for v in d if v > 0]
    return {
        "r": len(pos),
        "q": len(set(pos)),
        "d_max_observed": max(d, default=0),
    }


def _id_suffix(d_max: int, controlled_q: int | None) -> str:
    parts: list[str] = []
    if d_max != 100:
        parts.append(f"dmax{d_max}")
    if controlled_q is not None:
        parts.append(f"q{controlled_q}")
    return ("_" + "_".join(parts)) if parts else ""


def generate_instance(
    problem_type: str,
    family: str,
    n: int,
    seed: int,
    gamma_kind: str = "quarter",
    p_fraction: float = 0.5,
    branches: int | None = None,
    chain_length: int | None = None,
    graph_profile: str = "wide",
    *,
    gamma_ratio: float | None = None,
    gamma_value: float | None = None,
    capacity_ratio: float = 0.35,
    d_max: int = 100,
    controlled_q: int | None = None,
    p_parallel: float = 0.5,
) -> dict[str, Any]:
    rng = random.Random(int(seed))
    suffix = _id_suffix(d_max, controlled_q)
    if problem_type == "selection":
        p = max(1, min(n - 1, int(round(n * p_fraction))))
        c, d = _selection_costs(family, n, rng, d_max=d_max, controlled_q=controlled_q)
        gamma = (
            _gamma(gamma_kind, n, rng)
            if gamma_ratio is None
            else (0.0 if gamma_ratio == 0 else round(float(gamma_ratio) * p, 4))
        )
        meta = _common_deviation_meta(d)
        record: dict[str, Any] = {
            "id": f"selection_{family}_n{n}{suffix}_seed{seed}",
            "problem_type": problem_type,
            "generator_family": family,
            "generator_seed": seed,
            "generator_reference": "Goerigk-Khosravi-2024-MM-B",
            "n": n,
            "p": p,
            "Gamma": gamma,
            "c": c,
            "d": d,
            **meta,
        }
        if gamma_ratio is not None:
            record["gamma_ratio"] = float(gamma_ratio)
            record["gamma_normalization"] = "p"
        return record

    if problem_type == "unconstrained_binary":
        c, d = _binary_costs(family, n, rng, d_max=d_max, controlled_q=controlled_q)
        active_count = sum(1 for ci, di in zip(c, d) if -di < ci < 0)
        gamma = (
            _gamma(gamma_kind, n, rng)
            if gamma_ratio is None
            else (
                0.0
                if gamma_ratio == 0
                else max(1.0, round(float(gamma_ratio) * max(1, active_count), 4))
            )
        )
        meta = _common_deviation_meta(d)
        record = {
            "id": f"binary_{family}_n{n}{suffix}_seed{seed}",
            "problem_type": problem_type,
            "generator_family": family,
            "generator_seed": seed,
            "generator_reference": "Contested-Signed-Binary-MMM",
            "n": n,
            "Gamma": gamma,
            "c": c,
            "d": d,
            "active_count": active_count,
            "active_fraction": round(active_count / n, 4),
            **meta,
        }
        if gamma_ratio is not None:
            record["gamma_ratio"] = float(gamma_ratio)
            record["gamma_normalization"] = "active_count"
        return record

    if problem_type == "series_parallel_path":
        if branches is None or chain_length is None:
            tree, m, shape_meta = _sp_shape(
                n, graph_profile, rng, p_parallel=p_parallel
            )
        else:
            tree, m = _sp_tree(branches, chain_length)
            shape_meta = {
                "graph_profile": graph_profile,
                "parallel_branches": branches,
                "series_chain_length": chain_length,
                "min_path_len": chain_length,
                "max_path_len": chain_length,
                "path_count": branches,
            }
        c, d = _sp_costs(family, m, rng, d_max=d_max, controlled_q=controlled_q)
        _, nom_len = _sp_nominal_path_len(tree, c)
        gamma = (
            _gamma(gamma_kind, m, rng)
            if gamma_ratio is None
            else (
                0.0
                if gamma_ratio == 0
                else max(1.0, round(float(gamma_ratio) * nom_len, 4))
            )
        )
        meta = _common_deviation_meta(d)
        record = {
            "id": f"sp_{family}_{graph_profile}_m{m}{suffix}_seed{seed}",
            "problem_type": problem_type,
            "generator_family": family,
            "generator_seed": seed,
            "generator_reference": "CGKP19-HKW15-Random-TTSP",
            "Gamma": gamma,
            "c": c,
            "d": d,
            "sp_tree": tree,
            "edge_count": m,
            "nominal_path_len": nom_len,
            **shape_meta,
            **meta,
        }
        if gamma_ratio is not None:
            record["gamma_ratio"] = float(gamma_ratio)
            record["gamma_normalization"] = "nominal_path_len"
        return record

    if problem_type == "min_knapsack":
        c, d, weights, capacity = _knapsack_data(
            family,
            n,
            rng,
            capacity_ratio=capacity_ratio,
            d_max=d_max,
            controlled_q=controlled_q,
        )
        if gamma_value is not None:
            gamma = float(gamma_value)
        elif gamma_ratio is not None:
            gamma = (
                0.0 if gamma_ratio == 0 else max(1.0, round(float(gamma_ratio) * n, 4))
            )
        else:
            gamma = _gamma(gamma_kind, n, rng)
        meta = _common_deviation_meta(d)
        record = {
            "id": f"knapsack_{family}_n{n}{suffix}_seed{seed}",
            "problem_type": problem_type,
            "generator_family": family,
            "generator_seed": seed,
            "generator_reference": "CGKP19-Section-4.2-Min-Knapsack",
            "n": n,
            "Gamma": gamma,
            "c": c,
            "d": d,
            "weights": weights,
            "capacity": capacity,
            "capacity_ratio": float(capacity_ratio),
            "total_weight": sum(weights),
            **meta,
        }
        if gamma_ratio is not None:
            record["gamma_ratio"] = float(gamma_ratio)
            record["gamma_normalization"] = "n"
        return record

    raise ValueError(f"unknown problem_type {problem_type!r}")


def generate_manifest(output_dir: Path, sizes: str = "small") -> dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=True)
    if sizes == "small":
        selection_sizes = [10, 14]
        binary_sizes = [10, 14]
        path_sizes = [12, 16]
    elif sizes == "medium":
        selection_sizes = [20, 30]
        binary_sizes = [20, 30]
        path_sizes = [24, 32]
    elif sizes == "scale":
        selection_sizes = [40, 80, 160, 240, 480]
        binary_sizes = [40, 80, 160, 240, 480]
        path_sizes = [40, 80, 160, 240, 480]
    else:
        raise ValueError(sizes)
    records: list[dict[str, Any]] = []
    for family in ("iid", "common_upper", "anticorrelated"):
        for n in selection_sizes:
            records.append(
                generate_instance("selection", family, n, 1000 + n, gamma_ratio=0.5)
            )
    for family in ("contested_iid", "contested_anticorrelated", "signed_mixed"):
        for n in binary_sizes:
            records.append(
                generate_instance(
                    "unconstrained_binary", family, n, 2000 + n, gamma_ratio=0.25
                )
            )
    for family in ("iid", "proportional", "anticorrelated"):
        for m in path_sizes:
            for profile in (
                ("random_sp", "wide", "nested")
                if sizes == "scale"
                else ("random_sp", "wide")
            ):
                records.append(
                    generate_instance(
                        "series_parallel_path",
                        family,
                        m,
                        3000
                        + m * 10
                        + {"random_sp": 0, "wide": 1, "nested": 2}[profile],
                        gamma_ratio=0.5,
                        graph_profile=profile,
                    )
                )
    files = []
    for record in records:
        path = output_dir / f"{record['id']}.json"
        path.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
        files.append(str(path))
    manifest = {
        "generator_version": "0.2",
        "sizes": sizes,
        "instance_count": len(files),
        "instances": files,
        "families": sorted({record["generator_family"] for record in records}),
    }
    (output_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--sizes", choices=("small", "medium", "scale"), default="small"
    )
    args = parser.parse_args()
    print(json.dumps(generate_manifest(args.output_dir, args.sizes), indent=2))


if __name__ == "__main__":
    main()
