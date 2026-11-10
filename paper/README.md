# Tables, figures and macros of the paper

These files are those used in the manuscript. `python3 scripts/make_paper_outputs.py` rebuilds
them in `results/paper/` from the run records (after `bash scripts/unpack_results.sh`), and the
rebuilt files are identical to these.

| File | Content |
|---|---|
| `values_beats.tex` | every number quoted in the text, as LaTeX macros (`\valB...`) |
| `beats_summary.json` | the same results in machine-readable form |
| `tables/tab_*.tex` | tables of the paper |
| `figures/fig_*.{pdf,png}` | figures of the paper |

Four files come from the earlier study of TS-ML and are copied as they are used in the paper:
`tables/tab_instances.tex` (the benchmark instances), `tables/tab_exact.tex` (Models 4 and 5 on
01-24), `figures/fig_tuning` (parameter tuning of the Tabu Search, data in
`config/parameter_tuning/`) and `values_analysis.tex` (accuracy of the partition classifiers,
from `results/learning/`).

## Where each table, figure and algorithm of the paper comes from

The paper gives no file names in its captions. This map gives, for each item, the file that holds it
and the code or data behind it. Numbers are those of the manuscript version of December 2026.

| Item | Content | File | Code and data |
|---|---|---|---|
| Table 1 | Neighborhood operators and their sampling weights | written in the manuscript | `src/tabu_search/tabu_improved.py` |
| Table 2 | Parameters of BEATS | written in the manuscript | `config/tabu_parameters.json`, `config/variants.json` |
| Table 3 | Benchmark instances | `paper/tables/tab_instances.tex`, copied from the earlier study (see above) | `instances/benchmark/` |
| Table 4 | New instance sets and their use | `paper/tables/tab_newsets.tex`, made by `scripts/make_paper_outputs.py` | `instances/<set>/`, `scripts/make_new_instances.py`, `scripts/make_fresh_instances.py` |
| Table 5 | Reimplementation of HILS-RVRP for the MDFSMOVRP | written in the manuscript | `src/hils_rvrp/hils.py`, `scripts/run_hils.py` |
| Table 6 | Exact formulations on instances 01–24 | `paper/tables/tab_exact.tex`, copied from the earlier study (see above) | `results/detailed_tables/exact_formulations.xlsx`, `results/exact/`, `src/exact/` |
| Table 7 | Results on the small instances 01–10 | `paper/tables/tab_small.tex`, made by `scripts/make_paper_outputs.py` | `results/detailed_tables/small_instances.xlsx`, `results/runs/benchmark/K8-x2-noML-UCB-SP/`, `results/runs/ts_ml_study/TS-ML/` |
| Table 8 | Results on the large instances 11–24 | `paper/tables/tab_large.tex`, made by `scripts/make_paper_outputs.py` | `results/detailed_tables/large_instances.xlsx`, `results/runs/benchmark/K8-x2-noML-UCB-SP/`, `results/runs/ts_ml_study/TS-ML/`, `results/exact/model4/` |
| Table 9 | BEATS against HILS-RVRP at the same time budget | `paper/tables/tab_hils.tex`, made by `scripts/make_paper_outputs.py` | `results/detailed_tables/hils_rvrp_comparison.xlsx`, `results/runs/hils_rvrp/` |
| Table 10 | Ablation of BEATS on instances 01–24 | `paper/tables/tab_ablation.tex`, made by `scripts/make_paper_outputs.py` | `results/detailed_tables/ablation.xlsx`, `results/runs/benchmark/<variant>/`, `config/variants.json` |
| Table 11 | Tests of the bandit and of set partitioning on the development set | `paper/tables/tab_development.tex`, made by `scripts/make_paper_outputs.py` | `results/detailed_tables/development_tests.xlsx`, `results/runs/new_instances/<variant>/` |
| Table 12 | Results on the fresh and held-out sets | `paper/tables/tab_fresh.tex`, made by `scripts/make_paper_outputs.py` | `results/detailed_tables/fresh_and_held_out_sets.xlsx`, `results/runs/new_instances/`, `results/runs/hils_rvrp/` |
| Table 13 | Learned depot partition against the savings opening, all else equal | `paper/tables/tab_learned.tex`, made by `scripts/make_paper_outputs.py` | `results/detailed_tables/learned_partition.xlsx`, `results/runs/new_instances/<variant>/`, `results/runs/benchmark/<variant>/` |
| Table A.1 | Features of a pair (i,d) of a customer and a depot in the learned partition of TS-ML | written in the manuscript | `src/tabu_search/ml_partition.py` |
| Figure 1 | Structure of BEATS | drawn in the manuscript (TikZ) | – |
| Figure 2 | Classical and elastic relocate of the red customer | drawn in the manuscript (TikZ) | – |
| Figure 3 | Tuning of the Tabu Search parameters of the earlier version on instances 01–10 | `paper/figures/fig_tuning`, copied from the earlier study (see above) | `config/parameter_tuning/` |
| Figure 4 | Best BEATS solutions of instances 21 and 22 | `paper/figures/fig_solutions`, made by `scripts/make_paper_outputs.py` | `results/runs/benchmark/K8-x2-noML-UCB-SP/` |
| Figure 5 | Mean gap of BEATS against mean gap of HILS-RVRP on each instance of Table 9 | `paper/figures/fig_hils`, made by `scripts/make_paper_outputs.py` | `results/detailed_tables/hils_rvrp_comparison.xlsx` |
| Figure 6 | Mean gap to the best known value over wall time on instances 11–24 | `paper/figures/fig_convergence`, made by `scripts/make_paper_outputs.py` | `results/runs/benchmark/`, `results/runs/ts_ml_study/` |
| Figure 7 | Use of the ruin-and-recreate rules by the bandit in the BEATS runs on the benchmark | `paper/figures/fig_bandit_sp`, made by `scripts/make_paper_outputs.py` | `results/detailed_tables/bandit_and_set_partitioning.xlsx`, `results/runs/benchmark/K8-x2-noML-UCB-SP/` |
| Figure 8 | Number of routes of the openings and of the final solutions on the held-out set, with learned openings (a) and with the savings opening (b) | `paper/figures/fig_learned_routes`, made by `scripts/make_paper_outputs.py` | `results/detailed_tables/learned_partition.xlsx`, `results/runs/new_instances/K8-x2/`, `results/runs/new_instances/K8-x2-noML/` |

| Algorithm | Content | Code (functions) |
|---|---|---|
| Algorithm 1 | One run of BEATS | scripts/run_benchmark.py (run_variant_job), src/tabu_search/guided_search.py (solve), src/tabu_search/tabu_improved.py (solve); steps: `_solve_from_savings_pool`, `_solve_multi_start`, `_sp_recombine` |
| Algorithm 2 | One elastic relocate move with candidate lists | src/tabu_search/guided_search.py (_relocate_move, _guided_pair), tabu_improved.py; steps: `_partner`, `_prepare_route_capacity`, `Route.find_best_position`, `_resize_affected_routes`, `Solution.is_feasible` |
| Algorithm 3 | Tabu Search from one opening | src/tabu_search/tabu_improved.py (_solve_from_initial); steps: `_record_route_pool`, `generate_neighbors`, `_shell_reshuffle_improve` |
| Algorithm 4 | Intensification | src/tabu_search/tabu_improved.py (intensify, _route_wipe_reinsert, _vt_sweep); steps: `_route_wipe_reinsert`, `_vt_sweep`, `generate_neighbors` |
| Algorithm 5 | Bandit choice of the ruin-and-recreate rule | src/tabu_search/guided_search.py (diversify) and tabu_improved.py (ruin rules); steps: `_<rule>_ruin_recreate` |

The figures `figures/fig_ablation` (gap of each ablation variant on each large instance) and
`figures/fig_fresh` (gap of each method on each instance of fresh set B) were removed from the
paper during its revision, because they repeat Tables 10 and 12 instance by instance. They are
kept here as supplementary figures and are still rebuilt by `scripts/make_paper_outputs.py`.
