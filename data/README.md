# Experimental inputs

`instance_specs.json` records the inputs to
`joint_kmmm.generators.generate_instance`. Each plan in `plans/` refers to
those records by key and supplies the original algorithms, budgets,
scheduling options and time limits. The runner generates the actual instance
files within its output directory. The released parameters regenerate all
paper instances exactly, including the recursive graph and each cost and
deviation. The seeds for the benchmark cells are the integers 1 through 10.
The budget break-even study uses seed 1 and ten interior points on each of
three budget intervals.

## Domains and generator families

- **Cardinality-constrained selection.** Choose exactly half of the items.
  For `iid`, draw costs and deviations independently and uniformly from
  1 through 100. For `common_upper`, draw costs from 1 through 100 and
  set the deviation to 100 minus the cost. For `anticorrelated`, draw a
  cost `c` from 1 through 10 and a deviation from `100 - c - 1` through
  100. The default budget is half the cardinality. The sampling patterns
  follow Goerigk and Khosravi (2024), Section 3.2.2. [Benchmarking Problems for Robust Discrete Optimization](https://doi.org/10.1016/j.cor.2024.106608)
- **Series-parallel shortest path.** The main graphs are random two-terminal
  series-parallel graphs with four series stages and recursive series or
  parallel composition, using a parallel probability of 0.5 and recursive
  split proportions from 0.30 through 0.70. The topology comparison also uses
  `wide` parallel chains and `nested` pairs of parallel edges in series.
  The `proportional` family draws cost `c` from 20 through 100 and sets the
  deviation to `max(1, floor(delta * c))` for a uniform `delta` between 0.25
  and 0.75. The `iid` family uses independent costs and deviations from 1
  through 100. The `anticorrelated` family draws `c` from 1 through 20 and
  sets the deviation to `max(1, 100 - 3*c + noise)` for integer noise from
  -5 through 5. Budgets are normalized by the nominal shortest path's edge
  count. [The Recognition of Series Parallel Digraphs](https://doi.org/10.1137/0211023) · [K-Adaptability in Two-Stage Robust Binary Programming](https://doi.org/10.1287/opre.2015.1392)
- **Minimum knapsack.** A solution must meet a demand of
  `floor(0.35 * sum(weights))`. The `iid` family draws costs and weights
  independently from 1 through 100 and each deviation from 1 through the
  item's cost. The `correlated` family draws weights from 1 through 100,
  adds an independent integer from 1 through 20 to obtain the cost, and draws
  deviations up to the smaller of the cost and 100. The `anticorrelated`
  family draws weights from 20 through 100, costs `c` from 1 through 20,
  and deviations from `100 - c - 1` through 100. The main comparison uses
  budget 6 and the larger experiments scale it with dimension. The
  benchmark generator follows Chassein et al. (2019), Section 4.2.1.
  [Faster Algorithms for Min-Max-Min Robustness for Combinatorial Problems with Budgeted Uncertainty](https://doi.org/10.1016/j.ejor.2019.05.045)

The large-deviation-diversity plan controls the number of distinct
deviations directly. The small JSON instances support solver regression
tests and can also be passed to the single-instance CLI.

## Frozen results

`results/summary/` contains the fields needed to rebuild the paper assets.
`instance_key` distinguishes exact archived instance inputs when computing
cross-method or heuristic gaps. The Figure 7 inputs include the rational
affine segments, merged intervals, and sampled static robust curve.
Keeping those values with the published results allows the asset script to
rebuild the figure without a solver call. Instance digests use lowercase
Base32, a reversible encoding of the archived SHA-256 input fingerprint. The
summaries round timing measurements to the nearest microsecond and peak
memory to six decimal places in MiB. A floating-point value containing the
reserved private-port token as four consecutive digits is encoded as
`~f64:<Base32>`. The asset script decodes it to the original IEEE 754 double.
