from __future__ import annotations

import json
import math
from dataclasses import dataclass
from fractions import Fraction
from functools import cached_property
from numbers import Integral
from pathlib import Path
from typing import Any


def _parse_nonneg_int(value: Any) -> int:
    if isinstance(value, bool):
        raise ValueError("d must be nonnegative integers")
    if isinstance(value, Integral):
        parsed = int(value)
    else:
        if isinstance(value, float) and not math.isfinite(value):
            raise ValueError("d must be nonnegative integers")
        try:
            exact = value if isinstance(value, Fraction) else Fraction(str(value))
        except (TypeError, ValueError) as exc:
            raise ValueError("d must be nonnegative integers") from exc
        if exact.denominator != 1:
            raise ValueError("d must be nonnegative integers")
        parsed = int(exact)
    if parsed < 0:
        raise ValueError("d must be nonnegative integers")
    return parsed


@dataclass(frozen=True)
class Instance:
    """Store nominal costs, deviations, and the feasible-domain data for one instance."""

    id: str
    problem_type: str
    gamma: float
    c: tuple[float, ...]
    d: tuple[int, ...]
    p: int = 0
    sp_tree: dict[str, Any] | None = None
    weights: tuple[int, ...] | None = None
    capacity: int = 0

    @property
    def n(self) -> int:
        return len(self.c)

    @property
    def r(self) -> int:
        """Number of items/edges with strictly positive deviation (d_i > 0)."""
        return sum(1 for v in self.d if v > 0)

    @cached_property
    def _exact_nominal_scaling(self) -> tuple[tuple[int, ...], int]:
        # c is an immutable tuple. Cache per instance, including in each
        # worker, without retaining unrelated instances in a global cache.
        from .exact_costs import prepare_nominal_scaling

        return prepare_nominal_scaling(self.c)

    @cached_property
    def _compiled_sp_tree(self) -> tuple[tuple[int, Any], ...]:
        """Post-order compiled SP decomposition: (0, edge) | (1, children) | (2, children)."""
        if self.sp_tree is None:
            raise ValueError("series-parallel path instance has no decomposition tree")
        ops: list[tuple[int, Any]] = []
        indices: dict[int, int] = {}
        stack: list[tuple[dict[str, Any], bool]] = [(self.sp_tree, False)]
        while stack:
            node, ready = stack.pop()
            kind = node["type"]
            if kind == "edge":
                indices[id(node)] = len(ops)
                ops.append((0, int(node["edge"])))
            elif ready:
                children = tuple(indices.pop(id(child)) for child in node["children"])
                indices[id(node)] = len(ops)
                ops.append((1 if kind == "series" else 2, children))
            else:
                stack.append((node, True))
                stack.extend((child, False) for child in reversed(node["children"]))
        return tuple(ops)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Instance":
        problem_type = str(data.get("problem_type", "selection"))
        if problem_type not in {
            "selection",
            "unconstrained_binary",
            "series_parallel_path",
            "min_knapsack",
        }:
            raise ValueError(f"unknown problem_type {problem_type!r}")
        c = tuple(float(v) for v in data.get("c", ()))
        d = tuple(_parse_nonneg_int(v) for v in data.get("d", ()))
        if not c or len(c) != len(d):
            raise ValueError("c and d must be nonempty and have the same length")
        if any(not math.isfinite(v) for v in c):
            raise ValueError("c must be finite")
        if any(v < 0 for v in d):
            raise ValueError("d must be nonnegative integers")
        gamma = float(data.get("Gamma", data.get("gamma", 0.0)))
        if not math.isfinite(gamma) or gamma < 0:
            raise ValueError("Gamma must be finite and nonnegative")
        p = int(data.get("p", 0))
        if problem_type == "selection" and not 0 <= p <= len(c):
            raise ValueError("selection requires 0 <= p <= n")
        if problem_type != "selection":
            p = 0
        tree = data.get("sp_tree")
        if problem_type == "series_parallel_path":
            if not isinstance(tree, dict):
                raise ValueError("series_parallel_path requires sp_tree")
            _validate_tree(tree, len(c))
        else:
            tree = None
        weights: tuple[int, ...] | None = None
        capacity = 0
        if problem_type == "min_knapsack":
            raw_w = data.get("weights", data.get("w"))
            if raw_w is None:
                raise ValueError("min_knapsack requires weights")
            weights = tuple(_parse_nonneg_int(v) for v in raw_w)
            if len(weights) != len(c):
                raise ValueError("min_knapsack weights must match length of c")
            raw_cap = data.get("capacity", data.get("W"))
            if raw_cap is None:
                raise ValueError("min_knapsack requires capacity")
            capacity = _parse_nonneg_int(raw_cap)
            if capacity > sum(weights):
                raise ValueError(
                    "min_knapsack capacity exceeds total weight (infeasible)"
                )
        return cls(
            str(data.get("id", "unnamed")),
            problem_type,
            gamma,
            c,
            d,
            p,
            tree,
            weights,
            capacity,
        )

    @classmethod
    def load(cls, path: str | Path) -> "Instance":
        path = Path(path)
        data = json.loads(path.read_text(encoding="utf-8-sig"))
        data.setdefault("id", path.stem)
        return cls.from_dict(data)

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "id": self.id,
            "problem_type": self.problem_type,
            "Gamma": self.gamma,
            "c": list(self.c),
            "d": list(self.d),
        }
        if self.problem_type == "selection":
            out["p"] = self.p
        if self.sp_tree is not None:
            out["sp_tree"] = self.sp_tree
        if self.problem_type == "min_knapsack":
            out["weights"] = list(self.weights or ())
            out["capacity"] = self.capacity
        return out


def _validate_tree(node: dict[str, Any], n: int) -> None:
    stack = [node]
    seen_nodes: set[int] = set()
    seen_edges: set[int] = set()
    while stack:
        current = stack.pop()
        if not isinstance(current, dict):
            raise ValueError("series-parallel children must be objects")
        if id(current) in seen_nodes:
            raise ValueError("SP decomposition must be a tree without reused nodes")
        seen_nodes.add(id(current))
        kind = current.get("type")
        if kind == "edge":
            edge = int(current.get("edge", -1))
            if not 0 <= edge < n or edge in seen_edges:
                raise ValueError(
                    "SP leaf edges must be distinct valid original indices"
                )
            seen_edges.add(edge)
        else:
            if kind not in {"series", "parallel"}:
                raise ValueError(f"invalid series-parallel node type {kind!r}")
            children = current.get("children")
            if not isinstance(children, list) or len(children) < 2:
                raise ValueError(f"{kind} node needs at least two children")
            stack.extend(children)
    if len(seen_edges) != n:
        raise ValueError(
            "SP decomposition must contain every original edge exactly once"
        )


PolicyPair = tuple[frozenset[int], frozenset[int]]


def pair_to_dict(pair: PolicyPair) -> dict[str, list[int]]:
    return {"x": sorted(pair[0]), "y": sorted(pair[1])}


def pair_from_dict(data: dict[str, Any]) -> PolicyPair:
    return frozenset(int(v) for v in data["x"]), frozenset(int(v) for v in data["y"])
