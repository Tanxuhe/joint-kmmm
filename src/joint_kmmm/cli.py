from __future__ import annotations

import argparse
import json
from pathlib import Path

from .baselines import solve_baseline
from .model import Instance
from .solve import solve


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Solve one budgeted min-max-min instance."
    )
    parser.add_argument("--instance", type=Path, required=True)
    parser.add_argument(
        "--algorithm",
        choices=(
            "joint_par",
            "cg21",
            "hkw_mip",
            "cgkp19_bb",
            "cgkp19_ea",
            "sg22",
            "do23",
        ),
        required=True,
    )
    parser.add_argument(
        "--curve", action="store_true", help="compute the complete k=2 Gamma envelope"
    )
    parser.add_argument("--gamma-min", default="0")
    parser.add_argument("--gamma-max", default=None)
    parser.add_argument(
        "--curve-pruning",
        choices=("none", "float", "exact", "interval"),
        default=None,
        help="JOINT defaults to float; CG21 defaults to none",
    )
    parser.add_argument(
        "--pruning",
        choices=("none", "float", "exact", "point", "interval"),
        default=None,
        help="point-task pruning; JOINT defaults to float, CG21 to none",
    )
    parser.add_argument("--async-window", type=int, default=None)
    parser.add_argument("--prune-batch-size", type=int, default=32)
    parser.add_argument("--memory-sample-interval", type=float, default=0.02)
    parser.add_argument(
        "--sg22-mode", choices=("auto", "exact", "heuristic"), default="auto"
    )
    parser.add_argument("--sg22-max-solutions", type=int, default=10000)
    parser.add_argument("--sg22-pool-size", type=int, default=128)
    parser.add_argument("--sg22-max-scenarios", type=int, default=256)
    parser.add_argument(
        "--schedule", choices=("serial", "batch", "async"), default="serial"
    )
    parser.add_argument("--limit", type=float, default=30.0)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    instance = Instance.load(args.instance)
    if args.curve:
        from .curve import solve_curve

        if args.algorithm not in {"joint_par", "cg21"}:
            parser.error("--curve requires joint_par or cg21")
        if args.pruning is not None:
            parser.error("use --curve-pruning for a curve task")
        result = solve_curve(
            instance,
            args.algorithm,
            gamma_min=args.gamma_min,
            gamma_max=args.gamma_max,
            pruning=args.curve_pruning,
            limit_seconds=args.limit,
            schedule=args.schedule,
            workers=args.workers,
            batch_size=args.batch_size,
            async_window=args.async_window,
            prune_batch_size=args.prune_batch_size,
            memory_sample_interval=args.memory_sample_interval,
        )
    elif args.algorithm == "sg22":
        from .sg22 import solve_sg22

        result = solve_sg22(
            instance,
            args.limit,
            solver_threads=args.workers,
            mode=args.sg22_mode,
            max_solutions=args.sg22_max_solutions,
            pool_size=args.sg22_pool_size,
            max_scenarios=args.sg22_max_scenarios,
        )
    elif args.algorithm in {"hkw_mip", "cgkp19_bb", "cgkp19_ea", "do23"}:
        result = solve_baseline(
            instance, args.algorithm, args.limit, solver_threads=args.workers
        )
    else:
        result = solve(
            instance,
            args.algorithm,
            args.schedule,
            args.limit,
            args.workers,
            args.batch_size,
            async_window=args.async_window,
            pruning=args.pruning,
            memory_sample_interval=args.memory_sample_interval,
        )
    payload = json.dumps(result, ensure_ascii=False, indent=2) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(payload, encoding="utf-8")
    else:
        print(payload, end="")


if __name__ == "__main__":
    main()
