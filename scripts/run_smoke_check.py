"""Check fixed-budget and full-curve optima on small, enumerable instances."""

import argparse
from dataclasses import replace
from fractions import Fraction
from importlib.util import find_spec
from itertools import product

from joint_kmmm.baselines import _enumerate_policies, solve_baseline
from joint_kmmm.curve import evaluate_curve, solve_curve
from joint_kmmm.generators import generate_instance
from joint_kmmm.model import Instance
from joint_kmmm.robust import robust_value
from joint_kmmm.sg22 import solve_sg22
from joint_kmmm.solve import solve

OPTIMAL = {"OPTIMAL_EXACT", "OPTIMAL_TOL"}


def check_domain(record, solver_available):
    """Compare objective values exactly using the original rational evaluator."""
    instance = Instance.from_dict(record)
    policies = list(_enumerate_policies(instance))
    pairs = list(product(policies, repeat=2))
    curves = [solve_curve(instance, alg) for alg in ("joint_par", "cg21")]
    if any(not curve["curve_complete"] for curve in curves):
        raise RuntimeError(f"Incomplete curve for {instance.problem_type}.")
    points = {Fraction(k) for curve in curves for k in curve["breakpoints"]}
    points.update((Fraction(0), Fraction(str(instance.gamma)), Fraction(instance.r)))
    knots = sorted(points)
    points.update((lo + hi) / 2 for lo, hi in zip(knots, knots[1:]))

    def require_match(actual, expected, method, gamma):
        if actual != expected:
            raise RuntimeError(
                f"{instance.problem_type}, {method}, Gamma={gamma}: "
                f"expected {expected}, received {actual}."
            )

    for gamma in sorted(points):
        model = replace(instance, gamma=gamma)
        truth = min(robust_value(model, pair) for pair in pairs)
        for method, curve in zip(("joint_par", "cg21"), curves):
            record = solve(model, method)
            if record["status"] not in OPTIMAL:
                raise RuntimeError(f"{method} did not solve {instance.problem_type}.")
            state = record["state"]
            pair = (frozenset(state["x"]), frozenset(state["y"]))
            require_match(robust_value(model, pair), truth, method, gamma)
            require_match(evaluate_curve(curve, gamma), truth, f"{method} curve", gamma)

    if solver_available:
        truth = min(robust_value(instance, pair) for pair in pairs)
        methods = ("hkw_mip", "cgkp19_bb", "cgkp19_ea", "do23", "sg22")
        for method in methods:
            result = (
                solve_sg22(instance, 30, solver_threads=1, mode="exact")
                if method == "sg22"
                else solve_baseline(instance, method, 30, solver_threads=1)
            )
            if result["status"] not in OPTIMAL:
                raise RuntimeError(
                    f"{method} did not solve {instance.problem_type}: {result['status']}."
                )
            state = result["state"]
            pair = (frozenset(state["x"]), frozenset(state["y"]))
            require_match(robust_value(instance, pair), truth, method, instance.gamma)
    return len(points)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--require-cplex",
        action="store_true",
        help="require all domains and mathematical programming baselines",
    )
    args = parser.parse_args()
    solver_available = find_spec("cplex") is not None
    if args.require_cplex and not solver_available:
        parser.error(
            "install cplex==22.2.0.1 to verify minimum knapsack and the CPLEX-backed baselines"
        )
    records = [
        generate_instance("selection", "iid", 6, 1, gamma_ratio=0.5, d_max=8),
        generate_instance(
            "series_parallel_path",
            "proportional",
            8,
            1,
            graph_profile="nested",
            gamma_ratio=0.5,
            d_max=8,
        ),
    ]
    if solver_available:
        records.append(
            generate_instance("min_knapsack", "iid", 6, 1, gamma_value=2, d_max=8)
        )
    for record in records:
        count = check_domain(record, solver_available)
        print(
            f"{record['problem_type']}: {count} budget points, exact agreement with enumeration."
        )
    if not solver_available:
        print(
            "CPLEX was unavailable. Verified the two polynomial coordination domains."
        )


if __name__ == "__main__":
    main()
