# joint-kmmm

Research code from the joint-kmmm authors, distributed under the MIT License.

## Cite

Paper DOI: `10.1287/ijoc.XXXX.YYYY` (placeholder pending assignment).

Code DOI: `10.1287/ijoc.XXXX.YYYY.cd` (placeholder pending assignment).

~~~bibtex
@misc{JointKMMMCode,
  author    = {Author Name},
  title     = {Joint Parameter Decomposition and Exact Algorithms for
               Min--Max--Min Robust Combinatorial Optimization under
               Budgeted Uncertainty},
  publisher = {INFORMS Journal on Computing},
  year      = {YYYY},
  doi       = {10.1287/ijoc.XXXX.YYYY.cd},
  note      = {Available for download at https://github.com/INFORMSJoC/XXXX.YYYY}
}
~~~

## Description

This repository implements joint hyperplane-arrangement decomposition for
min-max-min robust combinatorial optimization under continuous budgeted
uncertainty. JOINT solves a fixed uncertainty budget and JOINT-C computes the
full budget-response curve. The experiments cover two alternatives for
cardinality-constrained selection, two-terminal series-parallel shortest path,
and minimum knapsack. The six published comparison methods are CG21, HKW15,
CGKP19-BB, CGKP19-EA, APS22 (exact and heuristic modes), and GSGD23.

## Repository Structure

| Location | Contents |
| --- | --- |
| `src/joint_kmmm/` | Solvers, candidate generation, screening, coordination oracles, baseline implementations, and the manifest runner |
| `tests/` | Correctness, arithmetic, screening, curve, and runner regression tests |
| `data/` | Deterministic instance configurations, paper experiment plans, and small smoke instances |
| `scripts/` | Quick verification, experiment execution, and paper asset regeneration |
| `results/summary/` | Compact frozen measurements and curve inputs for the published tables and figures |

## Installation and Requirements

The reproduction environment uses Python 3.11. Create a virtual environment.

~~~sh
python -m venv .venv
~~~

Activate it with `source .venv/bin/activate` on Linux or macOS, or
`.\.venv\Scripts\Activate.ps1` in Windows PowerShell. Then install the pinned
requirements and package.

~~~sh
python -m pip install -r requirements.txt
python -m pip install -e .
~~~

Selection and series-parallel JOINT, JOINT-C, and sequential decomposition can
run with just the base dependencies. Minimum knapsack and CPLEX-backed baselines
require the IBM ILOG CPLEX Python API. Install the reference Python API in the
same environment.

~~~sh
python -m pip install "cplex==22.2.0.1"
~~~

The PyPI distribution uses the Community Edition runtime. To run the full
benchmark sizes, configure a licensed IBM ILOG CPLEX Optimization Studio
runtime according to the
[IBM Python API installation instructions](https://www.ibm.com/docs/en/icos/22.1.2?topic=rnco2-cplex-python-api-now-installed-using-pip-conda).

## Quick Verification (Smoke Test)

~~~sh
python scripts/run_smoke_check.py
python -m pytest
~~~

The quick check should finish within a few minutes. It compares fixed-budget
and complete-curve values against exhaustive enumeration on small instances.
The smoke check reports the domains it verified and includes all three when
CPLEX is available. Use `--require-cplex` to require the complete check.
The full test suite uses a licensed CPLEX runtime for large models.
Without CPLEX, solver-dependent tests are skipped. With Community Edition,
the extended double-oracle test skips if it reaches the edition's size limit.

## Replicating Paper Experiments and Assets

Run these commands from the repository root. Each study regenerates its own
instances from the included parameters. Results and resumable attempts are
written under `artifacts/experiments/` by default.

| Paper output | Experiment command |
| --- | --- |
| Table 1 (coordination complexity) | Analytical table included in the asset inputs |
| Table 2 (benchmark comparison) | `python scripts/run_experiments.py main_comparison` |
| Table 3 (large-scale comparison) | `python scripts/run_experiments.py large_scale` |
| Table 4 (screening ablation) | `python scripts/run_experiments.py ablation` |
| Table 5 (complete budget-response curves) | `python scripts/run_experiments.py complete_curves` |
| Table 6 (circulation bounds) | Analytical table included in the asset inputs |
| Table 7 and Figure 3 (large deviation diversity) | `python scripts/run_experiments.py large_q` |
| Figure 4 (budget sensitivity) | `python scripts/run_experiments.py budget_sensitivity` |
| Figure 5 (correlation and topology) | `python scripts/run_experiments.py sensitivity` |
| Figure 6 (parallel scaling) | `python scripts/run_experiments.py parallel_scaling --cpu-affinity CORE_IDS` |
| Figure 7 (representative curves and budget checks) | `python scripts/run_experiments.py complete_curves` and `python scripts/run_experiments.py curve_breakeven --cpu-affinity CORE_IDS` |
| Table 8 (peak memory) | Aggregates the experiments listed above |

Replace `CORE_IDS` with the comma-separated logical CPU IDs corresponding to
the performance cores on your machine. Keep the affinity set fixed across the
one-, two-, four-, and eight-worker runs. Use `--dry-run` to preflight any plan,
or `--python-only` for a subset using the polynomial coordination problems
without CPLEX. Wall time, memory use, and timeout counts can vary with hardware
and solver configuration. The numerical inputs for rebuilding the paper
assets are the frozen measurements in `results/summary/`.

~~~sh
python scripts/reproduce_assets.py --output-dir artifacts/paper
~~~

This command recreates Tables 1-8 and Figures 3-7 from the bundled summaries
and Figure 7 curve values. It runs without CPLEX and without executing the full
benchmark matrix.
