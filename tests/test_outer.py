from __future__ import annotations

from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]

from joint_kmmm.model import Instance
from joint_kmmm.solve import solve


def test_joint_and_cg21_serial_close_on_small_selection():
    instance = Instance.from_dict(
        {
            "id": "outer",
            "problem_type": "selection",
            "n": 6,
            "p": 2,
            "Gamma": 1.5,
            "c": [1, 2, 4, 6, 7, 9],
            "d": [8, 1, 5, 3, 7, 2],
        }
    )
    joint = solve(instance, "joint_par", "serial", 30)
    cg21 = solve(instance, "cg21", "serial", 30)
    assert joint["status"] == "OPTIMAL_TOL"
    assert cg21["status"] == "OPTIMAL_TOL"
    assert joint["upper_bound"] == pytest.approx(cg21["upper_bound"], abs=1e-7)


def test_parallel_schedules_return_same_small_value():
    instance = Instance.from_dict(
        {
            "id": "outer_parallel",
            "problem_type": "selection",
            "n": 7,
            "p": 3,
            "Gamma": 2,
            "c": [1, 2, 3, 5, 8, 13, 21],
            "d": [9, 7, 5, 3, 2, 1, 4],
        }
    )
    serial = solve(instance, "joint_par", "serial", 30)
    batch = solve(instance, "joint_par", "batch", 30, workers=2, batch_size=8)
    async_result = solve(instance, "joint_par", "async", 30, workers=2, batch_size=8)
    assert (
        serial["status"] == batch["status"] == async_result["status"] == "OPTIMAL_TOL"
    )
    assert batch["upper_bound"] == pytest.approx(serial["upper_bound"], abs=1e-7)
    assert async_result["upper_bound"] == pytest.approx(serial["upper_bound"], abs=1e-7)


def test_cg21_parallel_schedules_match_cg21_serial():
    instance = Instance.from_dict(
        {
            "id": "cg21_parallel",
            "problem_type": "selection",
            "n": 7,
            "p": 3,
            "Gamma": 2,
            "c": [1, 2, 3, 5, 8, 13, 21],
            "d": [9, 7, 5, 3, 2, 1, 4],
        }
    )
    serial = solve(instance, "cg21", "serial", 30)
    batch = solve(instance, "cg21", "batch", 30, workers=2, batch_size=16)
    async_result = solve(instance, "cg21", "async", 30, workers=2, batch_size=16)
    assert (
        serial["status"] == batch["status"] == async_result["status"] == "OPTIMAL_TOL"
    )
    assert batch["upper_bound"] == pytest.approx(serial["upper_bound"], abs=1e-7)
    assert async_result["upper_bound"] == pytest.approx(serial["upper_bound"], abs=1e-7)


def test_outer_runs_on_the_two_nonselection_oracles():
    free = Instance.from_dict(
        {
            "id": "free_outer",
            "problem_type": "unconstrained_binary",
            "Gamma": 1,
            "c": [-4, 3, -2, 7, -1, 5],
            "d": [6, 2, 5, 1, 3, 4],
        }
    )
    path = Instance.from_dict(
        {
            "id": "path_outer",
            "problem_type": "series_parallel_path",
            "Gamma": 1,
            "c": [2, 5, 3, 4],
            "d": [3, 1, 6, 2],
            "sp_tree": {
                "type": "parallel",
                "children": [
                    {
                        "type": "series",
                        "children": [
                            {"type": "edge", "edge": 0},
                            {"type": "edge", "edge": 1},
                        ],
                    },
                    {
                        "type": "series",
                        "children": [
                            {"type": "edge", "edge": 2},
                            {"type": "edge", "edge": 3},
                        ],
                    },
                ],
            },
        }
    )
    for instance in (free, path):
        result = solve(instance, "joint_par", "serial", 30)
        assert result["status"] == "OPTIMAL_TOL"
        assert result["upper_bound"] is not None
        assert result["lower_bound"] == pytest.approx(result["upper_bound"], abs=1e-7)
