import pytest
from test_exact_arithmetic import tiny_instance

from joint_kmmm.curve import solve_curve
from joint_kmmm.experiment import atomic_json, prepare_task
from joint_kmmm.solve import solve


@pytest.mark.parametrize("algorithm", ["joint_par", "cg21"])
@pytest.mark.parametrize("kind", ["point", "curve"])
def test_entry_and_manifest_share_algorithm_default(tmp_path, algorithm, kind):
    instance = tiny_instance("selection", 2)
    mode = "float" if algorithm == "joint_par" else "none"
    record = (
        solve(instance, algorithm)
        if kind == "point"
        else solve_curve(instance, algorithm)
    )
    assert record["pruning"] == record["pruning_arithmetic"] == mode
    path = tmp_path / "instance.json"
    atomic_json(path, instance.to_dict())
    task = prepare_task(
        {"instance": str(path), "algorithm": algorithm, "kind": kind}, {}
    )
    assert task["identity"]["pruning"] == task["identity"]["pruning_arithmetic"] == mode
    if kind == "curve":
        assert record["status"] == (
            "OPTIMAL_TOL" if mode == "float" else "OPTIMAL_EXACT"
        )
        assert record["exact_certificate"] == (mode == "none")
