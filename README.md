# BEATS: Bandit-guided Elastic Adaptive Tabu Search for the MDFSMOVRP

Code, instances and results of the paper

> R. Lahyani and M. Khemakhem. *Learning-Enhanced Tabu Search for the Multi-Depot Fleet Size
> and Mix Open Vehicle Routing Problem.* Manuscript submitted to Computers & Operations Research, 2026.

The **multi-depot fleet size and mix open vehicle routing problem (MDFSMOVRP)** decides which
depot serves each customer, which vehicle type performs each route, and in which order the
customers of each route are visited. Routes end at their last customer, as when a shipper hires
carriers and does not pay for the empty return. The fleet is unlimited, with several vehicle
types that differ in capacity, fixed cost and cost per kilometre.

**BEATS** is a Tabu Search on feasible solutions with four components:

| Component | What it does |
|---|---|
| Elastic fleet moves | Relocate and 2-opt* moves change the vehicle types of the two routes they modify, so a customer can join a vehicle that is too small for it. |
| Granular candidate lists | Moves between routes are drawn among the 8 nearest customers (Toth and Vigo, 2003). |
| UCB1 bandit | When the search stalls, a multi-armed bandit chooses among four ruin-and-recreate rules from their success earlier in the same run. No training data is needed. |
| Set partitioning | Every route found is kept in a pool, and Gurobi selects the cheapest set of pool routes that covers each customer once. |

The repository also contains the two mixed integer formulations used as exact references
(Models 4 and 5 of Lahyani, Coelho and Renaud, 2018), a reimplementation of the matheuristic
HILS-RVRP of Penna et al. (2019) used for comparison, the earlier version of the method (TS-ML)
with its learned depot partition, 184 instances, the record of every run, and the scripts that
produce every table, figure and number of the paper.

## Repository layout

```
ovrp-beats-git/
├── src/
│   ├── tabu_search/      BEATS and TS-ML (Tabu Search, elastic moves, candidate lists,
│   │                     bandit, set partitioning, learned depot partition)
│   ├── hils_rvrp/        reimplementation of HILS-RVRP (Penna et al., 2013, 2019)
│   └── exact/            Models 4 and 5 with Gurobi
├── scripts/              experiments, instance generation, checks and paper outputs
├── config/               parameters of the Tabu Search and definition of every variant
├── instances/            the 184 instances, by set, with pictures (see instances/README.md)
├── results/              exact results, detailed Excel tables, learning results,
│                         archived run records, plots of the best solution of every method
│                         (see results/README.md)
├── paper/                tables, figures and LaTeX macros of the paper
└── docs/protocol.md      how BEATS was developed: every step, its rule and its outcome
```

## Installation

Python 3.13 and the packages of `requirements.txt`. Gurobi 13.0.1 with a licence is needed for
the exact models, for the set-partitioning step of BEATS and for HILS-RVRP.

```bash
git clone https://github.com/makopt/ovrp-beats-git.git
cd ovrp-beats-git
python3 -m pip install -r requirements.txt
bash scripts/unpack_results.sh        # run records -> results/runs/ (needed to rebuild the paper)
```

Every script finds its files from its own location, so the commands below work from any
directory. They are written here from the root of the repository.

## Quick start

Solve one instance with BEATS (seed 42) and check the solution:

```bash
python3 scripts/run_benchmark.py --variants BEATS --instances 21-nC100-nD4 --seeds 42 --force
python3 scripts/check_solutions.py
```

The run writes `results/runs/benchmark/BEATS/21-nC100-nD4/seed_42.json` with the routes (depot,
vehicle type and customers of each route), the cost, the run times, the convergence of the
search, the choices of the bandit and the statistics of the set-partitioning step. Without
`--force`, a run whose record already exists is skipped.

## Reproducing the paper

| Step | Command | Output |
|---|---|---|
| Exact models (01-24) | `python3 scripts/run_exact.py` | `results/exact/` |
| TS-ML and its ablation (01-24) | `python3 scripts/run_ts_ml.py` | `results/runs/ts_ml_study/` |
| Partition model of TS-ML | `python3 scripts/train_partition.py` | `results/learning/partition_model/` |
| Its offline evaluation | `python3 scripts/analyse_partition.py` | `results/learning/partition_analysis/` |
| Sensitivity of TS-ML | `python3 scripts/run_sensitivity.py` | `results/runs/sensitivity/` |
| BEATS and its variants (01-24) | `python3 scripts/run_benchmark.py --variants BEATS,BEATS-noSP,BEATS-noUCB,BEATS-noElastic,BEATS-noLists,BEATS-learned` | `results/runs/benchmark/` |
| Variants on new instances | `python3 scripts/run_new_instances.py --set fresh_b --variants BEATS --seeds 42,43,44,45,46,47,48,49,50,51` | `results/runs/new_instances/` |
| HILS-RVRP | `python3 scripts/run_hils.py --sets benchmark,fresh_b,fresh_a,held_out` | `results/runs/hils_rvrp/` |
| Feasibility check | `python3 scripts/check_solutions.py` | `results/validation/` |
| Tables, figures, macros, detailed Excel tables | `python3 scripts/make_paper_outputs.py` | `results/paper/`, `results/detailed_tables/` |
| Plots of the best solution of every method | `python3 scripts/plot_solutions.py` | `results/solution_plots/` |

Runs use one thread each and run eight at a time (`--workers`). Settings of the exact models
and of the TS-ML study are in `config/experiments.json`, the parameters of the Tabu Search in
`config/tabu_parameters.json`, and the definition of BEATS and of every other variant in
`config/variants.json`. The variants of the paper are:

| Variant | Description |
|---|---|
| `BEATS` | the final method (also recorded as `K8-x2-noML-UCB-SP`, the same settings) |
| `BEATS-noSP`, `BEATS-noUCB`, `BEATS-noElastic`, `BEATS-noLists` | BEATS without one component |
| `BEATS-learned` | BEATS with the learned depot partition of TS-ML |
| `K8-x2-noML` | candidate lists, elastic moves and the longer budget, without the bandit and set partitioning |
| `K8-x2-noML-UCB`, `K8-x2-noML-RND`, `K8-x2-noML-SP` | development tests of the bandit, of its random control and of set partitioning |
| `K8-x2-LT`, `K8-x2-LB` | the two corrections of the learned openings |
| `G-none` | TS-ML through the same code path |

`make_paper_outputs.py` reads only the run records. It also writes `results/detailed_tables/`,
one formatted Excel workbook per results table of the paper, with the result of every instance
and every run and the best BEATS solution of every benchmark instance (see `results/README.md`). It checks every reference solution again
and writes every number quoted in the paper as a LaTeX macro (`results/paper/values_beats.tex`).
On the archived records it reproduces the files of `paper/` exactly.

## Instances

See `instances/README.md`: format, the benchmark (01-24), the five sets of new instances
(tuning, held-out, development, fresh A, fresh B), their generation and their split. The
generators reproduce the new instances byte for byte:

```bash
python3 scripts/make_new_instances.py
python3 scripts/make_fresh_instances.py --set fresh_a
python3 scripts/make_fresh_instances.py --set fresh_b --exclude fresh_a
```

## Scripts

| Script | Purpose |
|---|---|
| `run_exact.py` | Models 4 and 5 with Gurobi |
| `run_ts_ml.py` | TS-ML study on 01-24; also the run function used by the other runners |
| `run_benchmark.py` | BEATS and the variants of `config/variants.json` on 01-24 |
| `run_new_instances.py` | the same variants on a set of new instances |
| `run_hils.py` | HILS-RVRP at the time budget of BEATS |
| `run_sensitivity.py` | sensitivity of TS-ML to its depot partition |
| `train_partition.py`, `analyse_partition.py`, `partition_variants.py` | partition model of TS-ML |
| `check_solutions.py` | independent check of solutions (cost, capacity, route length, coverage) |
| `summarize.py` | summary tables of the exact and TS-ML results |
| `make_paper_outputs.py` | tables, figures and macros of the paper |
| `plot_solutions.py` | one picture per instance with the best solution of every method |
| `make_new_instances.py`, `make_fresh_instances.py`, `split_new_instances.py`, `plot_instances.py` | instances |
| `unpack_results.sh` | unpack the archived run records |
| `common.py` | paths, instance sets and helpers shared by the scripts |

## Licence

The code is under the MIT licence. The instances and the results are under CC BY 4.0, except
the original files of Cordeau et al. (1997) in `instances/sources/`, which are included unchanged
(see `LICENSE`).

## How to cite

See `CITATION.cff`. This section will give the reference of the paper once it is published.

## References

- Lahyani, R., Coelho, L.C., Renaud, J. (2018). Alternative formulations and improved bounds
  for the multi-depot fleet size and mix vehicle routing problem. OR Spectrum 40(1), 125-157.
- Penna, P.H.V., Subramanian, A., Ochi, L.S. (2013). An iterated local search heuristic for the
  heterogeneous fleet vehicle routing problem. Journal of Heuristics 19(2), 201-232.
- Penna, P.H.V., Subramanian, A., Ochi, L.S., Vidal, T., Prins, C. (2019). A hybrid heuristic
  for a broad class of vehicle routing problems with heterogeneous fleet. Annals of Operations
  Research 273(1), 5-74.
- Toth, P., Vigo, D. (2003). The granular tabu search and its application to the
  vehicle-routing problem. INFORMS Journal on Computing 15(4), 333-346.
