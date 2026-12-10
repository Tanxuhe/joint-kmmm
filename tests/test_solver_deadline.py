from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
import joint_kmmm.baselines as baseline
import joint_kmmm.cplex_adapter as adapter
from joint_kmmm.model import Instance


def tiny():
    return Instance.from_dict(
        dict(problem_type="selection", p=1, c=[0, 0], d=[1, 1], Gamma=1)
    )


@pytest.mark.parametrize("build_seconds,expires", [(5, False), (20, True)])
def test_native_limit_recomputed_after_build_and_no_solve_after_expiry(
    monkeypatch, build_seconds, expires
):
    cplex = pytest.importorskip("cplex")
    clock = [100.0]
    native = cplex.Cplex()
    observed = {"solves": 0, "ended": False}

    class Proxy:
        def __getattr__(self, name):
            return getattr(native, name)

        def solve(self):
            observed["solves"] += 1
            observed["limit"] = native.parameters.timelimit.get()
            native.solve()
            clock[0] += 0.01

        def end(self):
            observed["ended"] = True
            native.end()

    monkeypatch.setattr(adapter, "_cplex", lambda: SimpleNamespace(Cplex=Proxy))
    monkeypatch.setattr(adapter, "time", SimpleNamespace(perf_counter=lambda: clock[0]))
    configure = adapter._configure

    def delayed(*args, **kwargs):
        settings = configure(*args, **kwargs)
        clock[0] += build_seconds
        return settings

    monkeypatch.setattr(adapter, "_configure", delayed)

    def run():
        return adapter.solve_lp(
            [1.0],
            np.array([[1.0]]),
            [0.0],
            [1.0],
            [0.0],
            [1.0],
            time_limit=10.0,
            deadline=110.0,
        )

    if expires:
        with pytest.raises(adapter.SolverDeadlineExpired) as exc:
            run()
        assert exc.value.settings["optimizer_started"] is False
        assert observed["solves"] == 0
    else:
        result = run()
        assert result.optimal
        assert observed["limit"] == pytest.approx(5.0)
        assert result.settings["remaining_at_solve"] == 5.0
        assert result.settings["clocktype"] == 2
        assert result.dual_values is not None
    assert observed["ended"]


def test_zero_coefficient_constraint_is_not_dropped():
    pytest.importorskip("cplex")
    result = adapter.solve_lp(
        [1.0], np.zeros((1, 1)), [1.0], [1.0], [0.0], [1.0], time_limit=5
    )
    assert not result.optimal
    assert result.x is None


def test_hkw_budget_includes_python_model_build(monkeypatch):
    clock = [0.0]
    monkeypatch.setattr(
        baseline, "time", SimpleNamespace(perf_counter=lambda: clock[0])
    )
    original = baseline._policy_rows

    def slow(*args):
        rows = original(*args)
        clock[0] = 11.0
        return rows

    monkeypatch.setattr(baseline, "_policy_rows", slow)

    def forbidden(*a, **kw):
        raise AssertionError("optimizer called after global deadline")

    monkeypatch.setattr(baseline, "solve_milp", forbidden)
    result = baseline.solve_hkw_mip(tiny(), 10)
    assert result["status"] == "TIME_LIMIT"
    assert result["optimizer_started"] is False
    assert result["native_status_code"] is None


def test_hkw_late_optimum_does_not_count_as_in_budget_proof(monkeypatch):
    clock = [0.0]
    monkeypatch.setattr(
        baseline, "time", SimpleNamespace(perf_counter=lambda: clock[0])
    )

    def native(*args, **kwargs):
        assert kwargs["deadline"] == 10.0
        assert 0 < kwargs["time_limit"] <= 10.0
        clock[0] = 11.0
        values = np.zeros(12)
        values[0] = values[3] = 1  # x={0}, y={1}
        values[10] = values[11] = 0.5
        return adapter.CplexResult(
            101,
            "optimal",
            x=values,
            objective=0.5,
            objective_bound=0.5,
            settings={"solve_returned_at": 11.0},
        )

    monkeypatch.setattr(baseline, "solve_milp", native)
    monkeypatch.setattr(
        baseline,
        "robust_value",
        lambda *a: (_ for _ in ()).throw(AssertionError("expensive post optimization")),
        raising=False,
    )
    result = baseline.solve_hkw_mip(tiny(), 10)
    assert result["status"] == "TIME_LIMIT"
    assert result["native_status_code"] == 101
    assert result["native_proof_after_deadline"]
    assert result["upper_bound"] == 0.5
    assert result["incumbent_evaluation"] == "linear_pass_feasible_alpha_theta_witness"


def test_hkw_zero_budget_does_not_start_solver(monkeypatch):
    monkeypatch.setattr(
        baseline,
        "solve_milp",
        lambda *a, **kw: (_ for _ in ()).throw(AssertionError("solver")),
    )
    result = baseline.solve_hkw_mip(tiny(), 0)
    assert result["status"] == "TIME_LIMIT"
    assert result["native_status_code"] is None
