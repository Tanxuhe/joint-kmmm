"""Replay the paper's experiment plans with regenerated instances."""

import argparse
from pathlib import Path

import psutil

from joint_kmmm.experiment import atomic_json, load_json, run_manifest
from joint_kmmm.generators import generate_instance

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
STUDIES = (
    "main_comparison",
    "large_scale",
    "large_q",
    "budget_sensitivity",
    "correlation",
    "topology",
    "sensitivity",
    "ablation",
    "parallel_scaling",
    "complete_curves",
    "curve_breakeven",
)


def run_study(name, output_dir, specs, args):
    """Materialize one archived plan and run it through the task controller."""
    tasks = load_json(DATA / "plans" / f"{name}.json")
    if args.python_only:
        tasks = [
            task
            for task in tasks
            if task["algorithm"] in {"joint_par", "cg21", "cg21_screen"}
            and specs[task["instance"]]["problem_type"] != "min_knapsack"
        ]
    if not tasks:
        raise ValueError(f"The selected options leave no tasks in {name}.")

    inputs = output_dir / "instances"
    for key in sorted({task["instance"] for task in tasks}):
        path = inputs / f"{key}.json"
        instance = generate_instance(**specs[key])
        if path.exists():
            if load_json(path) != instance:
                raise ValueError(
                    f"Existing replay input differs from the generator: {path}"
                )
        else:
            atomic_json(path, instance)
    for task in tasks:
        task["instance"] = str(inputs / f"{task['instance']}.json")

    manifest_path = output_dir / "plan.json"
    atomic_json(
        manifest_path,
        {
            "schema_version": "experiment-plan-2",
            "group": name,
            "enabled_algorithms": sorted({task["algorithm"] for task in tasks}),
            "tasks": tasks,
        },
    )
    return run_manifest(
        manifest_path,
        output_dir / "runs",
        dry_run=args.dry_run,
        max_new_tasks=args.max_new_tasks,
        retry_failed=args.retry_failed,
        retry_interrupted=args.retry_interrupted,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", choices=STUDIES)
    parser.add_argument(
        "--output-dir", type=Path, default=ROOT / "artifacts" / "experiments"
    )
    parser.add_argument(
        "--dry-run", action="store_true", help="preflight without solving"
    )
    parser.add_argument(
        "--max-new-tasks", type=int, help="cap new solves for each selected plan"
    )
    parser.add_argument("--retry-failed", action="store_true")
    parser.add_argument("--retry-interrupted", action="store_true")
    parser.add_argument(
        "--python-only",
        action="store_true",
        help="run only the non-CPLEX decomposition tasks",
    )
    parser.add_argument(
        "--cpu-affinity",
        help="comma-separated logical CPU IDs for the controller and its workers",
    )
    args = parser.parse_args()
    if args.cpu_affinity:
        process = psutil.Process()
        if not hasattr(process, "cpu_affinity"):
            parser.error("explicit CPU affinity is unavailable on this platform")
        try:
            cpus = sorted({int(cpu) for cpu in args.cpu_affinity.split(",")})
            if not cpus or any(cpu < 0 for cpu in cpus):
                raise ValueError("expected nonnegative logical CPU IDs")
            process.cpu_affinity(cpus)
        except (ValueError, OSError, psutil.Error) as exc:
            parser.error(f"could not set CPU affinity: {exc}")
    specs = {row.pop("key"): row for row in load_json(DATA / "instance_specs.json")}
    studies = (
        ("budget_sensitivity", "correlation", "topology")
        if args.study == "sensitivity"
        else (args.study,)
    )
    failed = {"FAILED", "INTERRUPTED"}
    for study in studies:
        output = args.output_dir.resolve() / study
        rows = run_study(study, output, specs, args)
        print(f"{study}: {len(rows)} tasks recorded in {output}.")
        if any(row["status"] in failed for row in rows):
            return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
