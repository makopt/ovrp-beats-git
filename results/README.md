# Results

Every run of the paper, as written by the run scripts. Every solution was checked against the
instance data by `scripts/check_solutions.py` (cost recomputed, capacities, route lengths and
customer coverage), and none is invalid.

## Contents

| Path | Content |
|---|---|
| `detailed_tables/` | One Excel workbook per results table of the paper (see below). |
| `solution_plots/<set>/<instance>.png` | The best solution of every method on every instance (see below). |
| `runs_summary.xlsx` | One line per heuristic run: group, method, instance, seed, cost, feasibility, number of routes, wall and CPU time, time to the best solution, iterations. |
| `exact/model4/`, `exact/model5/` | One record per instance and model (status, objective, best bound, gap, times, model size, routes), and the Gurobi log of every solve in `logs/`. |
| `learning/partition_model/` | The gradient-boosting partition model of TS-ML and its training report. |
| `learning/sensitivity_models/` | The two alternative classifiers of the sensitivity study. |
| `learning/partition_analysis/` | Leave-one-instance-out evaluation of the partition model. |
| `archives/<group>.tar.xz` | The run records of each group, unpacked to `runs/<group>/`. |

To unpack the run records (from any directory):

```bash
bash scripts/unpack_results.sh
```

Archives larger than 95 MB would be stored in parts (`.part00`, `.part01`, ...), which the
script joins.

## Detailed tables

`detailed_tables/` holds one workbook per results table of the paper, written by
`scripts/make_paper_outputs.py` from the run records with the reference values of the paper.
Each workbook starts with a README sheet that describes its columns and sources. Header rows
are coloured, gap columns have a green-to-red colour scale, and the lines of BEATS are
highlighted.

| Workbook | Paper table or figure | Sheets |
|---|---|---|
| `exact_formulations.xlsx` | exact formulations | Models 4 and 5: status, objective, bound, gap, time, model size |
| `small_instances.xlsx` | small instances (01-10) | Summary (BEATS, TS-ML, HILS-RVRP per instance), Runs, BEATS best solutions (every route) |
| `large_instances.xlsx` | large instances (11-24) | Summary, Runs, BEATS best solutions |
| `hils_rvrp_comparison.xlsx` | comparison with HILS-RVRP | Summary, Instances, HILS-RVRP runs (budget, restarts, iterations) |
| `ablation.xlsx` | ablation table and figure | Summary per instance and variant, Runs |
| `bandit_and_set_partitioning.xlsx` | figure of the bandit and set partitioning | bandit choices and rewards, set-partitioning gain of every BEATS run |
| `development_tests.xlsx` | development tests | Summary per instance and variant, Runs |
| `fresh_and_held_out_sets.xlsx` | fresh and held-out sets | Summary per set, instance and method, Runs |
| `learned_partition.xlsx` | learned depot partition | Comparisons per instance, route counts on the held-out set |

## Solution plots

`solution_plots/` holds one picture per instance (24 benchmark and 160 new instances), written by
`scripts/plot_solutions.py`. Each picture has one panel per method run on the instance: Model 4
and Model 5 (instances 01-24, when the solve found a solution), BEATS, the core method (candidate
lists, elastic moves and the longer budget, without the bandit and set partitioning), TS-ML and
HILS-RVRP (01-24, held-out set, fresh sets A and B). A heuristic panel shows the cheapest of its
runs. The panel title gives the cost, the number of routes and the gap to the cheapest panel.
The color of a route is its vehicle type, customers are circles whose area is proportional to
their demand, depots are black squares, and an edge that would pass over a customer it does not
visit is drawn as a dashed curve around that customer.

## Run groups

| Group (`runs/...`) | Instances | Content |
|---|---|---|
| `ts_ml_study/<configuration>/` | 01-24 | TS-ML and its ablation: `TS-ML`, `TS-ML-noElastic`, `TS-noML`, `TS-noML-noElastic`. |
| `benchmark/<variant>/` | 01-24 | BEATS, its ablation and the other unguided variants of `config/variants.json`. |
| `sensitivity/<variant>/` | 11-24 | Sensitivity of TS-ML to its partition model and penalties (`config/sensitivity.json`). |
| `new_instances/<variant>/` | new sets | Tabu Search variants on the tuning, held-out, development and fresh sets. |
| `hils_rvrp/` | 01-24, held-out, fresh A, fresh B | HILS-RVRP at the time budget of BEATS. |

BEATS has the same settings as the configuration `K8-x2-noML-UCB-SP`, its name during
development. Its runs of the paper are in `benchmark/K8-x2-noML-UCB-SP` (01-24),
`new_instances/K8-x2-noML-UCB-SP` (development set and fresh set B) and `new_instances/BEATS`
(held-out set and fresh set A). The method without the bandit and set partitioning is
`benchmark/K8-x2` on 01-10 (the learned openings are not used below 50 customers) and
`benchmark/K8-x2-noML` on 11-24 and on the new instances. TS-ML is `ts_ml_study/TS-ML` on 01-24
and `new_instances/G-none` on the new instances.

## Record format

A Tabu Search record `runs/<group>/<method>/<instance>/seed_<s>.json` holds:

- `configuration`, `instance`, `seed`, `settings`: what was run;
- `cost`, `feasible`, `routes` (depot, vehicle type and ordered customers of each route),
  `n_routes`, `vehicle_type_count`: the solution;
- `wall_time_s`, `cpu_time_s`, `time_to_best_s`, `total_iterations`: the effort;
- `openings`: every starting solution with its cost and the convergence of the search started
  from it (`convergence`: elapsed time and best cost);
- `variant_info` (variants of `config/variants.json` only): the options of the variant and
  `guidance_stats`, which holds, when the option is on, the choices and rewards of the bandit
  (`bandit_choices`, `bandit_successes`) and the statistics of the set-partitioning step (`sp`).

A HILS-RVRP record `runs/hils_rvrp/<instance>/seed_<s>.json` holds the solution and the times,
the time budget (`budget_s`), the number of restarts and iterations, the statistics of the
set-partitioning steps (`sp`), the number of times each perturbation was used, and the list of
adaptations of the reimplementation (`adaptations`).

In customer lists, depots are numbered from 0 and customers are numbered after the depots.

## Notes on the archived records

The records were rewritten in compact JSON for this repository. In the working folder of the
study, the `variant_info` block was named `oracle`, and it held two more fields,
`reference_cost` and `reference_source`, which named a reference solution that the exported
variants do not use. The block was renamed and the two fields were removed. Runs of exploratory
variants guided by a known solution of the instance are not included (see `docs/protocol.md`,
step 1), and neither are two superseded Model 4 records of instances 16 and 17. HILS-RVRP stops on a
wall-clock budget: 106 of its runs, during which the machine had gone to sleep, were redone with
the machine kept awake, and only the redone runs are included.
