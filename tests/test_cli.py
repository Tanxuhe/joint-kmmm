import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize(
    "algorithm,extra,status",
    [
        ("joint_par", ["--curve", "--curve-pruning", "interval"], "OPTIMAL_EXACT"),
        ("joint_par", ["--curve", "--curve-pruning", "float"], "OPTIMAL_TOL"),
        ("joint_par", ["--curve"], "OPTIMAL_TOL"),
        ("cg21", ["--curve"], "OPTIMAL_EXACT"),
        ("do23", [], "OPTIMAL_TOL"),
    ],
)
def test_run_one_entry_point(tmp_path, algorithm, extra, status):
    if algorithm == "do23":
        pytest.importorskip("cplex")
    output = tmp_path / "result.json"
    completed = subprocess.run(
        [
            sys.executable,
            "-m",
            "joint_kmmm",
            "--instance",
            str(ROOT / "data" / "smoke_selection.json"),
            "--algorithm",
            algorithm,
            "--workers",
            "1",
            "--limit",
            "15",
            "--output",
            str(output),
            *extra,
        ],
        env={**os.environ, "PYTHONPATH": str(ROOT / "src")},
        capture_output=True,
        text=True,
        timeout=25,
    )
    assert completed.returncode == 0, completed.stderr
    record = json.loads(output.read_text(encoding="utf-8"))
    assert record["method"] == algorithm
    assert record["status"] == status
