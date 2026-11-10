# Development protocol of BEATS

This file records how BEATS was obtained from TS-ML: every step, the instances it used, the
rule that decided it and the outcome. Each rule was written down before the runs it decided.
The numbers below are recomputed from the run records of `results/` with the references of the
paper:

- instances 11-24: the best known value (cheapest solution of Model 4, Model 5 or any unguided
  Tabu Search run, every one checked by `scripts/validate.py`);
- new instances: the best run of the variants compared in the step, as the rule of the step
  states. The gaps of different steps are therefore not comparable with each other.

"Mean gap" is the mean over instances of the mean gap of the seeds. Tests are two-sided Wilcoxon
signed-rank tests on the instance means. "Better" counts the instances where the first variant
has the lower mean. Rule 1, used for every component: a component is adopted if it lowers the
mean gap by at least 0.5 points with p < 0.05. Variant names are those of
`config/variants.json`. G-none is TS-ML run through the class of `guided_search.py` with no
option, and it gives the same runs as TS-ML.

Instance sets (`instances/<set>/`, split rule in `scripts/split_new_instances.py`):

| Set | Instances | Seeds | Role |
|---|---|---|---|
| 11-24 | 14 | 42-51 | benchmark, also used to explore the lists and the budget (steps 1-2) |
| tuning | 21 of the 100 | 42-46 | choice of the list length, adaptive weights |
| held-out | 19 of the 100 | 42-51 | ablation of the improved search |
| development | the other 60 | 42-46 | every rule-based decision from step 5 on |
| fresh A | f001-f030 | 42-51 | test, generated after step 5 |
| fresh B | e001-e030 | 42-51 | test, generated before any result of step 7 was seen |

## Step 1. Granular candidate lists (instances 11-24)

Inter-route moves are restricted to customers among the k nearest of a customer, with
probability rho = 0.9 per move.

| Variant | Mean gap (%) | vs TS-ML | p | Better |
|---|---|---|---|---|
| TS-ML (G-none) | 6.22 | | | |
| 5 nearest | 3.65 | -2.57 | 0.0001 | 14/14 |
| 8 nearest | 3.62 | -2.60 | 0.0001 | 14/14 |
| 10 nearest | 3.93 | -2.29 | 0.0001 | 14/14 |
| 15 nearest | 4.01 | -2.21 | 0.0001 | 14/14 |
| 20 nearest | 4.09 | -2.13 | 0.0001 | 14/14 |
| 10 nearest, rho = 1 | 3.80 | -2.42 | 0.0001 | 14/14 |
| removal weighted by detour cost | 6.04 | -0.18 | 0.39 | 9/14 |

Exploratory variants that took guidance from a known good solution of each instance (lists
built from its routes, removal of misplaced customers, its fleet as opening or as a floor on
the number of routes, its depot partition) were also run. Under the references above, lists
built from the known routes are worse than the 10 nearest customers (+0.23 points, p = 0.049),
lists of 10 that put the known partners first are equal to them (+0.06, p = 0.81), and the known
fleet gains at most 0.42 points over the 8-nearest lists (p = 0.17). The gain of the lists is a
gain of locality, so these ideas were not pursued. Their records are not part of this
repository, because the guidance solutions were obtained outside this study.

Decision. The 8-nearest lists (k = 8, rho = 0.9) become part of the search. Because they were
chosen on 11-24, the length is confirmed on new instances (step 3).

## Step 2. Iteration budget (instances 11-24)

A faster evaluation of insertion positions (`src/tabu_search/fast_eval.py`) gives the same positions
and the same runs, 1.4 to 2.4 times faster. The saved time is spent on a budget of 3000
iterations, stopping after 1000 without improvement ("K8-x2").

| Comparison | Delta | p | Better |
|---|---|---|---|
| K8-x2 - 8 nearest | -0.29 | 0.0001 | 14/14 |
| K8-x2 with the known depot partition in its openings - K8-x2 | -0.25 | 0.025 | 11/14 |
| K8-x2 with online adaptive operator weights - K8-x2 | -0.31 | 0.049 | 9/14 |

Decision. The budget of K8-x2 is kept. A perfect depot partition gains 0.25 points, so a better
partition model cannot pass rule 1 and none was built. The adaptive weights fail rule 1 and stay
exploratory.

## Step 3. List length on new instances (tuning set, 21 instances)

Reference: best run of the four variants.

| Variant | Mean gap (%) |
|---|---|
| TS-ML | 5.38 |
| 10 nearest | 2.30 |
| 5 nearest | 2.16 |
| 8 nearest | 2.03 |

Rule: the lowest mean gap. It selects k = 8, the value chosen on 11-24. 8 nearest - TS-ML:
-3.34 points, p < 0.0001, 21/21.

## Step 4. Held-out set (19 instances, 10 seeds)

Reference: best run of the seven variants.

| Variant | Mean gap (%) | Wall time (s) |
|---|---|---|
| TS-ML | 8.66 | 34.0 |
| 8 nearest | 4.83 | 39.5 |
| K8-x2 | 4.14 | 48.8 |
| K8-x2, adaptive weights | 3.81 | 52.7 |
| K8-x2, no elastic moves | 6.28 | 47.2 |
| K8-x2, savings opening only (K8-x2-noML) | 2.05 | 59.6 |
| K8-x2-noML, no elastic moves | 3.48 | 59.9 |

| Comparison | Delta | p | Better |
|---|---|---|---|
| K8-x2 - 8 nearest | -0.69 | < 0.0001 | 19/19 |
| adaptive weights - K8-x2 | -0.33 | 0.10 | 12/19 |
| elastic moves (with the learned openings) | -2.14 | < 0.0001 | 19/19 |
| elastic moves (savings opening only) | -1.43 | 0.0002 | 17/19 |
| K8-x2-noML - K8-x2 | -2.09 | 0.0096 | 13/19 |

The learned depot partition makes the improved search worse. Its openings have the fewest,
largest routes, and the search seldom adds routes. Because this was seen on the held-out set,
it was tested once more under a rule fixed in advance (step 5).

## Step 5. Confirmation of the savings opening (development set, 60 instances)

Rule: K8-x2-noML replaces K8-x2 if its mean gap is lower with p < 0.05. Reference: best run of
the two.

Result: K8-x2 3.41%, K8-x2-noML 1.53%, -1.89 points, p = 6e-5, better on 38/60.

Decision. The learned depot partition leaves the method.

## Step 6. Online adaptive operator weights (tuning set)

Rule 1 against K8-x2-noML. Reference: best run of the two.

Result: 1.86% and 1.72%, -0.15 points, p = 0.16, 16/21. Not adopted.

Fresh set A (f001-f030) was then generated and used to measure the method of this step
against TS-ML, without a decision attached. Reference: best run of the three variants:
K8-x2-noML 2.02%, without elastic moves 3.30%, TS-ML 8.56% (K8-x2-noML - TS-ML: -6.54 points,
p < 0.0001, 30/30; elastic moves: -1.28, p = 0.0004, 22/30).

## Step 7. Corrected learned openings (development set)

Two corrections of the learned openings: openings built for every vehicle type (LT), and a
search from both the savings and the learned opening with half the budget each (LB). Rule 1
against K8-x2-noML. Reference: best run of the three.

| Variant | Mean gap (%) | vs K8-x2-noML | p | Better |
|---|---|---|---|---|
| K8-x2-noML | 1.75 | | | |
| LT | 2.10 | +0.36 | 0.15 | 25/60 |
| LB | 1.63 | -0.12 | 0.19 | 34/60 |

Neither is adopted. Fresh set B (e001-e030) was generated before these results were seen.

## Step 8. Set partitioning and bandit diversification (development set)

Set partitioning (SP): after the search, Gurobi selects the cheapest set of routes of the route
pool that covers every customer once (1 thread, at most 30 s, started from the Tabu solution).
Bandit (UCB): a UCB1 rule (c = 0.5) chooses which of the four ruin-and-recreate rules to apply at
each stagnation. Control (RND): a uniform random choice among the same four rules.

Before any development run, the reward of the bandit was changed once. In a single test run
on a held-out instance, the first reward (an improvement of the best solution before the next
stagnation) was never earned. The reward became: 1 if the current solution goes below its cost
just before the ruin before the next stagnation, else 0.

Rule 1 against K8-x2-noML. Reference: best run of the four.

| Variant | Mean gap (%) | Wall time (s) |
|---|---|---|
| K8-x2-noML | 2.93 | 73.1 |
| SP | 2.19 | 70.0 |
| UCB | 1.79 | 104.4 |
| RND | 2.55 | 73.8 |

| Comparison | Delta | p | Better |
|---|---|---|---|
| SP - K8-x2-noML | -0.74 | < 0.0001 | 60/60 |
| UCB - K8-x2-noML | -1.14 | < 0.0001 | 50/60 |
| RND - K8-x2-noML | -0.38 | 0.0002 | 42/60 |
| UCB - RND | -0.76 | < 0.0001 | 41/60 |

Both SP and UCB pass rule 1.

## Step 9. Combination (development set)

Rule fixed before the runs: UCB with SP becomes the final method if its mean gap is lower than
UCB alone with p < 0.05 (SP costs well under 1 s, so no threshold of 0.5 points). Reference:
best run of the five variants.

Result: UCB-SP 1.57%, UCB 2.42%, -0.85 points, p < 0.0001, 60/60. UCB-SP - K8-x2-noML: -2.00,
p < 0.0001, 56/60.

Decision. The final method is BEATS (= K8-x2-noML-UCB-SP): 8-nearest candidate lists, elastic
fleet moves, the savings opening (multi-start below 50 customers), the UCB1 diversification
and set partitioning over the route pool.

## Step 10. Tests without a decision

- Fresh set B, reference best run of the three: BEATS 1.83%, K8-x2-noML 3.72%, TS-ML 10.21%.
  BEATS - K8-x2-noML: -1.89 points, p < 0.0001, 27/30. BEATS - TS-ML: -8.38, p < 0.0001, 30/30.
- Instances 01-24, fresh set A and the held-out set with ten seeds: reported in the paper.

## Step 11. Comparison with a method from the literature

After BEATS was fixed, it was compared with HILS-RVRP (Penna et al., 2019), a hybrid iterated
local search with set partitioning that handles a fleet size and mix, several depots and open
routes. No code of the method was available, so it was reimplemented from its two papers
(`src/hils_rvrp/hils.py`, list of adaptations in the `ADAPTATIONS` constant of that file and in
the paper). Its parameters are those of the papers (30 restarts, `n + 5v` iterations without
improvement per restart, set partitioning with 30 s after each restart when `n >= 150`, at the end
otherwise), and none was tuned. Each run gets the mean wall time of the ten BEATS runs on the same
instance (`scripts/run_hils.py`). The method was run with seeds 42-51 on 01-24, on fresh sets A and B
and on the held-out set. Six short test runs (instances 01, 05, 10, 21, 23 and 24) checked the
implementation before the campaign. The comparison changed nothing in BEATS. HILS-RVRP stops on a wall-clock budget, so a run is
valid only if the machine was working during that time. In 106 of the 1030 runs of the first
campaign the machine had gone to sleep (processor time below 80% of the wall time). These runs
were redone with the machine kept awake (`caffeinate`), and only the redone runs are reported. Its runs count in the
best known values of 01-24 and in the references of the new instances, like every other run.

## Correction made during the study

The setting that switched off the learned openings ("noML") also switched off the multi-start
openings used below 50 customers. It was corrected (`init_strategy` "auto-nolearn" in
`scripts/run_ts_ml.py`), and the affected runs (instances 01-10 and one development instance with
48 customers) were redone. No decision changed. The numbers above come from the corrected runs.
