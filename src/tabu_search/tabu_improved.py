"""
Improved Tabu Search for MDFSMOVRP with better operators and intensification.

Key Improvements:
- Fixed state consistency issues (always recalculate solution.compute_objective())
- Smarter neighbor generation with feasibility pre-checks
- Better diversification that preserves good structures
- Intensification phase for best solutions
- Route minimization operators
- Adaptive parameter tuning

Author: Mahdi Khemakhem
Date: October 2025
"""

import itertools
import math
import os
import numpy as np
import random
import time
from collections import deque
from copy import deepcopy
from route import Route
from solution import Solution
from problem import Problem
from savings import SavingsAlgorithm as SA
import matplotlib.pyplot as plt


OPERATOR_PROFILES = {
    'balanced_v3': {
        'relocate': 0.18, 'swap': 0.13, '2-opt': 0.12, '3-opt': 0.10,
        'or-opt': 0.10, 'exchange': 0.08, '2-opt*': 0.08, 'geni': 0.07,
        'regret_relocate': 0.06, 'vehicle_change': 0.05, 'merge': 0.03,
    },
    'conservative': {
        'relocate': 0.22, 'swap': 0.14, '2-opt': 0.14, '3-opt': 0.05,
        'or-opt': 0.11, 'exchange': 0.09, '2-opt*': 0.09, 'geni': 0.07,
        'regret_relocate': 0.02, 'vehicle_change': 0.04, 'merge': 0.03,
    },
    'ls_focus': {
        'relocate': 0.16, 'swap': 0.10, '2-opt': 0.15, '3-opt': 0.14,
        'or-opt': 0.12, 'exchange': 0.06, '2-opt*': 0.08, 'geni': 0.06,
        'regret_relocate': 0.03, 'vehicle_change': 0.05, 'merge': 0.05,
    },
    'inter_route': {
        'relocate': 0.22, 'swap': 0.11, '2-opt': 0.07, '3-opt': 0.05,
        'or-opt': 0.07, 'exchange': 0.11, '2-opt*': 0.11, 'geni': 0.09,
        'regret_relocate': 0.04, 'vehicle_change': 0.05, 'merge': 0.08,
    },
    'minimal_regret': {
        'relocate': 0.20, 'swap': 0.13, '2-opt': 0.13, '3-opt': 0.10,
        'or-opt': 0.10, 'exchange': 0.08, '2-opt*': 0.08, 'geni': 0.08,
        'regret_relocate': 0.00, 'vehicle_change': 0.05, 'merge': 0.05,
    },
    'structural_v1': {
        'relocate': 0.15, 'swap': 0.11, '2-opt': 0.10, '3-opt': 0.07,
        'or-opt': 0.07, 'exchange': 0.06, 'large_exchange': 0.05,
        '2-opt*': 0.07, 'geni': 0.06, 'regret_relocate': 0.00,
        'depot_change': 0.10, 'route_elimination': 0.08,
        'vehicle_change': 0.04, 'merge': 0.04,
    },
}


def _default_partition_model_path():
    # Trained model shipped with the repository (scripts/train_partition.py writes it there).
    return os.path.normpath(
        os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "results", "learning",
                     "partition_model", "partition_model.joblib")
    )


def create_tabu_search(problem, params, run_id=0):
    """Build TabuSearchImproved from a tuning/benchmark parameter dictionary.

    This is the default configuration. The search settings are the same on
    every instance. Only the opening changes with size:

    - n < 50: ``full`` construction, three openings, learned partition off.
    - n >= 50, when ``models/partition_model.joblib`` exists:
      ``savings+learned``. A learned opening is kept only when its cost is
      within 5% of the savings opening, and the search then runs once.
      The learned model is not used on instances 00–10.

    Elastic vehicle moves are on unless the caller sets
    ``elastic_vehicle_moves`` false. Adaptive operators stay off unless the
    caller sets them. Explicit ``init_strategy`` and
    ``use_learned_partition`` always win over ``auto``.
    """
    from ml_instance_config import resolve_params_with_instance_config

    params = resolve_params_with_instance_config(problem, params)
    profile = params.get('operator_profile', 'balanced_v3')
    distributions = params.get('operator_distributions')
    if distributions is None:
        distributions = OPERATOR_PROFILES[profile]

    model_path = params.get('partition_model_path') or _default_partition_model_path()
    use_learned = bool(params.get('use_learned_partition', False))
    raw_init = params.get('init_strategy', 'auto')
    if raw_init is None or str(raw_init) == 'auto':
        if getattr(problem, 'num_customers', 0) >= 50 and os.path.exists(model_path):
            init_strategy = 'savings+learned'
            use_learned = True
        else:
            init_strategy = 'full'
    else:
        init_strategy = str(raw_init)
        if init_strategy == 'savings+learned':
            use_learned = True

    return TabuSearchImproved(
        problem=problem,
        max_iterations=int(params.get('max_iterations', 2000)),
        tabu_tenure=int(params['tabu_tenure']),
        aspiration_factor=float(params['aspiration_factor']),
        diversification_frequency=int(params['diversification_frequency']),
        num_neighbors=int(params['num_neighbors']),
        max_iter_no_improve=int(params['max_iter_no_improve']),
        ruin_fraction=float(params.get('ruin_fraction', 0.30)),
        operator_distributions=distributions,
        random_seed=int(params.get('random_seed', 42)) + run_id,
        use_learned_partition=use_learned,
        partition_model_path=model_path if use_learned else params.get('partition_model_path'),
        collect_route_pool=bool(params.get('collect_route_pool', False)),
        elastic_vehicle_moves=bool(params.get('elastic_vehicle_moves', True)),
        adaptive_operators=bool(params.get('adaptive_operators', False)),
        adaptive_reaction_factor=float(params.get('adaptive_reaction_factor', 0.2)),
        adaptive_segment_length=int(params.get('adaptive_segment_length', 50)),
        adaptive_min_weight=float(params.get('adaptive_min_weight', 0.02)),
        adaptive_warmup_iterations=int(params.get('adaptive_warmup_iterations', 50)),
        assignment_penalty_strong=float(params.get('assignment_penalty_strong', 0.5)),
        assignment_penalty_weak=float(params.get('assignment_penalty_weak', 0.1)),
        multi_start_n=params.get('multi_start_n'),
        init_strategy=init_strategy,
    )


class TabuSearchImproved:
    # ALNS-style reward tiers for adaptive operator selection
    REWARD_NEW_BEST = 10
    REWARD_IMPROVE = 5
    REWARD_ACCEPT = 1

    def __init__(self, problem, max_iterations=2000, tabu_tenure=20, 
                 aspiration_factor=0.01, diversification_frequency=50, 
                 num_neighbors=100, max_iter_no_improve=300, random_seed=42,
                 ruin_fraction=0.30, operator_distributions=None,
                 use_learned_partition=False, partition_model_path=None,
                 adaptive_operators=False, adaptive_reaction_factor=0.2,
                 adaptive_segment_length=50, adaptive_min_weight=0.02,
                 adaptive_warmup_iterations=50,
                 assignment_penalty_strong=0.5, assignment_penalty_weak=0.1,
                 multi_start_n=None, init_strategy='full',
                 collect_route_pool=False, elastic_vehicle_moves=True):
        """
        Initialize improved Tabu Search.
        
        Args:
            problem: Problem instance
            max_iterations: Maximum iterations
            tabu_tenure: Tabu list size
            aspiration_factor: Accept tabu if improves best by this factor
            diversification_frequency: Iterations before diversification
            num_neighbors: Number of neighbors per iteration
            max_iter_no_improve: Stopping criterion
            random_seed: Random seed for reproducibility
            ruin_fraction: Fraction of customers removed in location ruin-recreate
            operator_distributions: Neighbor operator weight fractions (sum to 1.0)
            use_learned_partition: Seed multi-start with ML depot assignment
            partition_model_path: Path to partition_model.joblib (optional)
            adaptive_operators: Online ALNS-style operator weight updates
            adaptive_reaction_factor: Reaction factor rho in weight update
            adaptive_segment_length: Iterations between weight updates
            adaptive_min_weight: Floor for each nonzero operator weight
            adaptive_warmup_iterations: Keep prior weights for this many iterations
            assignment_penalty_strong: Soft depot-mismatch penalty (strong trust)
            assignment_penalty_weak: Soft depot-mismatch penalty (weak trust)
            multi_start_n: Openings for the full construction. None means 3
                on every instance. Ignored by 'savings' and 'savings+learned',
                which search once.
            init_strategy: 'auto' (default via create_tabu_search), 'full'
                (savings+regret, learned partition off unless requested),
                'savings' (fast), or 'savings+learned' (savings plus 1–2
                learned starts, no regret enumeration)
            collect_route_pool: Keep the cheapest observed route for each
                customer subset for optional batch recombination
            elastic_vehicle_moves: Let relocate and inter-route 2-opt* resize
                affected vehicles in the same move. On by default. Set false
                to reject a move that exceeds the current vehicle capacity.
        """
        self.problem = problem
        self.max_iterations = max_iterations
        self.tabu_tenure = tabu_tenure
        self.aspiration_factor = aspiration_factor
        self.diversification_frequency = diversification_frequency
        self.num_neighbors = num_neighbors
        self.max_iter_no_improve = max_iter_no_improve
        self.ruin_fraction = ruin_fraction
        self.operator_distributions = dict(
            operator_distributions or OPERATOR_PROFILES['balanced_v3']
        )
        self._operator_prior = dict(self.operator_distributions)
        self.multi_start_n = None if multi_start_n is None else int(multi_start_n)
        self.init_strategy = init_strategy
        self.collect_route_pool = bool(collect_route_pool)
        self.route_pool = {}
        self.elastic_vehicle_moves = bool(elastic_vehicle_moves)

        # Learned partitioning (optional)
        self.use_learned_partition = use_learned_partition
        self.partition_model_path = partition_model_path
        self._partition_model = None
        self.assignment_penalty_strong = float(assignment_penalty_strong)
        self.assignment_penalty_weak = float(assignment_penalty_weak)

        # Adaptive operator selection (optional)
        self.adaptive_operators = adaptive_operators
        self.adaptive_reaction = float(adaptive_reaction_factor)
        self.adaptive_segment = int(adaptive_segment_length)
        self.adaptive_min_weight = float(adaptive_min_weight)
        self.adaptive_warmup_iterations = int(adaptive_warmup_iterations)
        self._op_score = {op: 0.0 for op in self.operator_distributions}
        self._op_uses = {op: 0 for op in self.operator_distributions}
        self._segment_iterations = 0
        self._total_iterations = 0
        
        # Set random seed
        self._random_seed = random_seed
        random.seed(random_seed)
        np.random.seed(random_seed)
        
        # Tabu list
        self.tabu_list = deque(maxlen=tabu_tenure)
        
        # Statistics
        self.stats = {
            'iterations': 0,
            'improvements': 0,
            'aspiration_used': 0,
            'diversification_count': 0,
            'intensification_count': 0,
            'best_costs': [],
            'current_costs': [],
            'computation_times': [],
            'operator_usage': {
                'relocate': 0,
                'swap': 0,
                '2-opt': 0,
                '3-opt': 0,
                'or-opt': 0,
                'exchange': 0,
                '2-opt*': 0,
                'geni': 0,
                'regret_relocate': 0,
                'depot_change': 0,
                'route_elimination': 0,
                'large_exchange': 0,
                'vehicle_change': 0,
                'merge': 0
            },
            'ruin_strategies': {
                'location': 0,
                'random': 0,
                'cluster': 0,
                'depot_zone': 0
            },
            'operator_weights_history': [],
        }
    
    def _customer_nodes(self):
        return [
            n for n in self.problem.graph.nodes
            if self.problem.graph.nodes[n]['type'] == 'customer'
        ]

    def _estimate_route_count_range(self):
        """Heuristic bounds on fleet size from demand and vehicle capacities."""
        total_demand = sum(
            self.problem.graph.nodes[n]['demand'] for n in self._customer_nodes()
        )
        n_customers = len(self._customer_nodes())
        capacities = [v['capacity'] for v in self.problem.vehicle_types.values()]
        max_cap = max(capacities)
        min_cap = min(capacities)
        k_min = max(1, math.ceil(total_demand / max_cap) - 1)
        k_max = min(n_customers, max(k_min, math.ceil(total_demand / min_cap) + 1))
        return k_min, k_max

    def _depot_customer_counts(self):
        counts = {d: 0 for d in self.problem.depots}
        for customer in self._customer_nodes():
            nearest = self._nearest_depot_for_customer(customer)
            counts[nearest] += 1
        return counts

    def _depot_assignment_shells(self, k):
        """Candidate depot-only route shells before vehicle-type assignment."""
        depots = self.problem.depots
        counts = self._depot_customer_counts()
        total = sum(counts.values())
        shells = []

        proportional = []
        for depot in depots:
            n_routes = max(1, round(k * counts[depot] / total))
            proportional.extend([depot] * n_routes)
        while len(proportional) > k:
            proportional.pop()
        while len(proportional) < k:
            proportional.append(max(depots, key=lambda d: counts[d]))
        shells.append(proportional)

        shells.append([depots[i % len(depots)] for i in range(k)])

        if k >= 2:
            busiest = max(depots, key=lambda d: counts[d])
            quietest = min(depots, key=lambda d: counts[d])
            shells.append([busiest] * (k - 1) + [quietest])

        if len(depots) >= 3:
            d0, d1, d2 = depots[0], depots[1], depots[2]
            if k == 4:
                shells.append([d0, d0, d1, d2])
                shells.append([d0, d0, d2, d1])
            if k == 5:
                shells.append([d0, d0, d0, d0, d1])
                shells.append([d0, d0, d0, d1, d2])

        unique = []
        seen = set()
        for shell in shells:
            key = tuple(shell)
            if key not in seen:
                seen.add(key)
                unique.append(shell)
        return unique

    def _top_vehicle_types(self, n=3):
        return sorted(
            self.problem.vehicle_types,
            key=lambda vt: self.problem.vehicle_types[vt]['capacity'],
            reverse=True,
        )[:n]

    def _init_vehicle_types(self, k):
        """Vehicle types to enumerate for k route shells (capacity + low fixed cost)."""
        all_types = list(self.problem.vehicle_types.keys())
        if len(all_types) ** k <= 2048:
            return all_types
        by_capacity = self._top_vehicle_types(3)
        by_fixed_cost = sorted(
            all_types,
            key=lambda vt: self.problem.vehicle_types[vt]['fixed_cost'],
        )[:3]
        return list(dict.fromkeys(by_capacity + by_fixed_cost))

    def _solution_partition_key(self, solution):
        return tuple(sorted((r.depot, tuple(r.route)) for r in solution.routes))

    def _regret_solution_score(self, solution):
        """Score regret candidates; penalize extra routes above the estimated minimum."""
        k_min, _ = self._estimate_route_count_range()
        extra_routes = max(0, len(solution.routes) - k_min)
        return solution.objective_value + extra_routes * 20.0

    def _mean_customer_depot_distance(self):
        """Characteristic distance scale for soft assignment penalties."""
        customers = self._customer_nodes()
        depots = self.problem.depots
        if not customers or not depots:
            return 1.0
        total = 0.0
        count = 0
        for customer in customers:
            for depot in depots:
                total += self.problem.euclidean_distance(customer, depot)
                count += 1
        return max(total / count, 1e-6) if count else 1.0

    def _regret_route_construction(self, route_specs, assignment=None, assignment_penalty=None):
        """Build a solution by regret insertion into fixed (depot, VT) route shells.

        When ``assignment`` is provided, insertions onto a non-preferred depot
        receive a soft cost penalty of ``assignment_penalty * mean_distance``.
        """
        customers = self._customer_nodes()
        routes = [Route(self.problem, depot, vt) for depot, vt in route_specs]
        pending = list(customers)
        penalty_scale = 0.0
        if assignment is not None and assignment_penalty:
            penalty_scale = float(assignment_penalty) * self._mean_customer_depot_distance()

        while pending:
            best_customer = None
            best_option = None
            best_regret = -1.0

            for customer in pending:
                preferred = assignment.get(customer) if assignment else None
                options = []
                for route_idx, route in enumerate(routes):
                    position = route.find_best_position(customer)
                    if position is None:
                        continue
                    cost = self._insertion_cost_increase(route, customer, position)
                    if preferred is not None and route.depot != preferred:
                        cost += penalty_scale
                    options.append((route_idx, position, cost))
                options.sort(key=lambda item: item[2])
                if not options:
                    continue
                regret = options[1][2] - options[0][2] if len(options) > 1 else float('inf')
                if regret > best_regret:
                    best_regret = regret
                    best_customer = customer
                    best_option = options[0]

            if best_customer is None:
                customer = pending.pop(0)
                fallback = self._create_single_customer_route(customer)
                if fallback:
                    routes.append(fallback)
                continue

            route_idx, position, _ = best_option
            routes[route_idx].insert_node(best_customer, position)
            pending.remove(best_customer)

        solution = Solution(self.problem)
        for route in routes:
            if route.route:
                solution.add_route(route)
        solution.compute_objective()
        return solution

    def _enumerate_regret_candidates(self, max_combos=1200, max_keep=5):
        """
        Multi-start regret construction over depot shells and vehicle types.
        Returns up to max_keep distinct feasible solutions sorted by cost.
        """
        n_customers = len(self._customer_nodes())
        k_min, k_max = self._estimate_route_count_range()
        candidates = []
        combos_tried = 0

        for k in range(k_min, k_max + 1):
            vehicle_types = self._init_vehicle_types(k)
            for shell in self._depot_assignment_shells(k):
                for vt_combo in itertools.product(vehicle_types, repeat=k):
                    specs = list(zip(shell, vt_combo))
                    candidate = self._regret_route_construction(specs)
                    combos_tried += 1
                    if (
                        candidate.is_feasible()
                        and len(candidate.get_customers_served()) == n_customers
                    ):
                        candidates.append(candidate)
                    if combos_tried >= max_combos:
                        break
                if combos_tried >= max_combos:
                    break
            if combos_tried >= max_combos:
                break

        candidates.sort(key=self._regret_solution_score)
        unique = []
        seen = set()
        for candidate in candidates:
            key = self._solution_partition_key(candidate)
            if key in seen:
                continue
            seen.add(key)
            unique.append(candidate)
            if len(unique) >= max_keep:
                break
        return unique

    def _best_regret_for_shell(self, shell, assignment=None, assignment_penalty=None):
        """Best regret solution for a fixed depot shell across all vehicle types."""
        n_customers = len(self._customer_nodes())
        k = len(shell)
        # With an assignment bias, prefer fewer VT combos — the depot shell is
        # already constrained, so capacity-dominant types are enough.
        if assignment is not None:
            vehicle_types = self._top_vehicle_types(min(3, len(self.problem.vehicle_types)))
        else:
            vehicle_types = self._init_vehicle_types(k)
        best = None
        for vt_combo in itertools.product(vehicle_types, repeat=k):
            specs = list(zip(shell, vt_combo))
            candidate = self._regret_route_construction(
                specs, assignment=assignment, assignment_penalty=assignment_penalty
            )
            if (
                candidate.is_feasible()
                and len(candidate.get_customers_served()) == n_customers
                and (best is None or candidate.objective_value < best.objective_value)
            ):
                best = candidate
        return best

    def _diverse_shell_regret_starts(self, max_shells=4):
        """One best regret solution per distinct depot shell (partition diversity)."""
        k_min, k_max = self._estimate_route_count_range()
        starts = []
        seen_shells = set()
        for k in range(k_min, k_max + 1):
            for shell in self._depot_assignment_shells(k):
                key = tuple(shell)
                if key in seen_shells:
                    continue
                seen_shells.add(key)
                best = self._best_regret_for_shell(shell)
                if best is not None:
                    starts.append(best)
                if len(starts) >= max_shells:
                    return starts
        return starts

    def _regret_based_initial_solution(self, max_combos=500):
        """Best single regret-construction candidate."""
        candidates = self._enumerate_regret_candidates(max_combos=max_combos, max_keep=1)
        return candidates[0] if candidates else None

    def _default_partition_model_path(self):
        return _default_partition_model_path()

    def _load_partition_model(self):
        """Lazy-load the learned partition model."""
        if self._partition_model is not None:
            return self._partition_model
        path = self.partition_model_path or self._default_partition_model_path()
        if not os.path.exists(path):
            print(f"Warning: partition model not found at {path}; skipping learned starts")
            return None
        from ml_partition import PartitionModel

        self._partition_model = PartitionModel.load(path)
        return self._partition_model

    def _fast_regret_for_shell(self, shell, assignment=None, assignment_penalty=None):
        """One regret construction for a shell using the largest vehicle type."""
        if not shell:
            return None
        top = self._top_vehicle_types(1)
        if not top:
            return None
        specs = [(depot, top[0]) for depot in shell]
        n_customers = len(self._customer_nodes())
        candidate = self._regret_route_construction(
            specs, assignment=assignment, assignment_penalty=assignment_penalty
        )
        if (
            candidate.is_feasible()
            and len(candidate.get_customers_served()) == n_customers
        ):
            return candidate
        return None

    def _learned_partition_starts(self, max_starts=2, fast=False):
        """
        Build initial solutions from ML-predicted depot assignments.

        Passes the per-customer assignment into regret construction with both
        strong and weak soft penalties so a wrong prediction cannot trap search.
        ``fast=True`` skips vehicle-type enumeration (needed on large k).
        """
        if not self.use_learned_partition:
            return []
        model = self._load_partition_model()
        if model is None:
            return []

        from ml_partition import learned_depot_shells

        n_customers = len(self._customer_nodes())
        assignment = model.predict_assignment(self.problem)
        if not assignment:
            return []

        k_min, k_max = self._estimate_route_count_range()
        starts = []
        seen = set()
        shells = learned_depot_shells(
            self.problem, model, n_variants=max(2, max_starts),
            k_min=k_min, k_max=k_max,
        )
        # Strong then weak: stop early once we have enough competitive starts
        penalties = [
            self.assignment_penalty_strong,
            self.assignment_penalty_weak,
        ]
        build = self._fast_regret_for_shell if fast else self._best_regret_for_shell
        for shell in shells:
            for penalty in penalties:
                candidate = build(
                    shell, assignment=assignment, assignment_penalty=penalty
                )
                if candidate is None:
                    continue
                if (
                    not candidate.is_feasible()
                    or len(candidate.get_customers_served()) != n_customers
                ):
                    continue
                key = self._solution_partition_key(candidate)
                if key in seen:
                    continue
                seen.add(key)
                starts.append(candidate)
                if len(starts) >= max_starts:
                    return starts
        return starts

    def _credit_operator(self, operator, tier):
        """Accumulate ALNS-style score for an accepted operator."""
        if not self.adaptive_operators or operator not in self._op_score:
            return
        self._op_score[operator] += float(tier)
        self._op_uses[operator] += 1

    def _update_operator_weights(self):
        """
        Segment-end share-based ALNS weight update:
            share_i = score_i / sum(scores)
            w <- (1 - rho) * w + rho * share
        then clamp to adaptive_min_weight and renormalize.
        """
        if not self.adaptive_operators:
            return
        # Warmup: keep the prior until enough iterations have elapsed
        if self._total_iterations < self.adaptive_warmup_iterations:
            for op in self._op_score:
                self._op_score[op] = 0.0
                self._op_uses[op] = 0
            self._segment_iterations = 0
            return

        total_score = sum(self._op_score.values())
        if total_score <= 0:
            # No signal this segment: keep current weights
            for op in self._op_score:
                self._op_score[op] = 0.0
                self._op_uses[op] = 0
            self._segment_iterations = 0
            return

        rho = self.adaptive_reaction
        updated = {}
        for op, weight in self.operator_distributions.items():
            if self._operator_prior.get(op, 0.0) <= 0 and weight <= 0:
                updated[op] = 0.0
                continue
            share = self._op_score.get(op, 0.0) / total_score
            updated[op] = (1.0 - rho) * weight + rho * share

        # Clamp nonzero operators to the floor, then renormalize
        floor = self.adaptive_min_weight
        for op, val in list(updated.items()):
            if self._operator_prior.get(op, 0.0) > 0 or val > 0:
                updated[op] = max(val, floor)

        total = sum(updated.values())
        if total <= 0:
            updated = dict(self._operator_prior)
            total = sum(updated.values()) or 1.0
        self.operator_distributions = {
            op: val / total for op, val in updated.items()
        }
        self.stats['operator_weights_history'].append(dict(self.operator_distributions))

        for op in self._op_score:
            self._op_score[op] = 0.0
            self._op_uses[op] = 0
        self._segment_iterations = 0

    def _shell_reshuffle_improve(self, solution, max_combos=150):
        """
        Rebuild solution by regret-inserting all customers into alternative
        (depot, VT) shells. Escapes partition traps when route count is correct.
        """
        n_customers = len(self._customer_nodes())
        customers = list(solution.get_customers_served())
        if len(customers) != n_customers:
            return solution

        k = len(solution.routes)
        best = self._copy_solution(solution)
        combos_tried = 0
        vehicle_types = self._init_vehicle_types(k)

        for shell in self._depot_assignment_shells(k):
            for vt_combo in itertools.product(vehicle_types, repeat=k):
                specs = list(zip(shell, vt_combo))
                candidate = Solution(self.problem)
                candidate.routes = [
                    Route(self.problem, depot, vt) for depot, vt in specs
                ]
                if not self._recreate_with_regret(candidate, customers):
                    continue
                candidate.compute_objective()
                if (
                    candidate.is_feasible()
                    and candidate.objective_value < best.objective_value
                ):
                    best = candidate
                combos_tried += 1
                if combos_tried >= max_combos:
                    return best
        return best

    def generate_initial_solution(self):
        """Generate initial solution: best of savings, regret, and optional learned starts."""
        print("Generating initial solution (savings + regret construction)...")
        savings_solution = SA(self.problem).solve()
        savings_solution.compute_objective()

        candidates = [savings_solution]
        regret_solution = self._regret_based_initial_solution()
        if regret_solution is not None:
            candidates.append(regret_solution)

        if self.use_learned_partition:
            for start in self._learned_partition_starts(max_starts=2):
                candidates.append(start)

        best = min(candidates, key=lambda sol: sol.objective_value)
        label = "Savings"
        if regret_solution is not None and best is regret_solution:
            label = "Regret"
        elif best is not savings_solution and best is not regret_solution:
            label = "Learned"
        print(
            f"  {label} init: cost={best.objective_value:.2f}, "
            f"routes={len(best.routes)}"
        )
        return best
    
    def evaluate_solution(self, solution):
        """Evaluate solution - returns total cost."""
        return solution.objective_value
    
    def generate_neighbors(self, solution, num_neighbors):
        """
        Generate feasible neighbor solutions using various operators.
        Improved with better operator distribution and feasibility checks.
        """
        neighbors = []
        
        # Generate neighbors with each operator.
        # Nonzero weights get at least one slot so adaptive operators cannot starve.
        for operator, fraction in self.operator_distributions.items():
            if fraction <= 0:
                count = 0
            else:
                count = max(1, int(num_neighbors * fraction))
            if count <= 0:
                continue
            if operator == 'relocate':
                neighbors.extend(self._relocate_move(solution, count))
            elif operator == 'swap':
                neighbors.extend(self._swap_move(solution, count))
            elif operator == '2-opt':
                neighbors.extend(self._two_opt_move(solution, count))
            elif operator == '3-opt':
                neighbors.extend(self._three_opt_move(solution, count))
            elif operator == 'or-opt':
                neighbors.extend(self._or_opt_move(solution, count))
            elif operator == 'exchange':
                neighbors.extend(self._exchange_move(solution, count))
            elif operator == 'large_exchange':
                neighbors.extend(self._large_exchange_move(solution, count))
            elif operator == '2-opt*':
                neighbors.extend(self._inter_route_two_opt_move(solution, count))
            elif operator == 'geni':
                neighbors.extend(self._geni_insert_move(solution, count))
            elif operator == 'regret_relocate':
                neighbors.extend(self._regret_relocate_move(solution, count))
            elif operator == 'depot_change':
                neighbors.extend(self._depot_change_move(solution, count))
            elif operator == 'route_elimination':
                neighbors.extend(self._route_elimination_move(solution, count))
            elif operator == 'vehicle_change':
                neighbors.extend(self._vehicle_change_move(solution, count))
            elif operator == 'merge':
                for _ in range(count):
                    merged = self._merge_routes(solution)
                    if merged:
                        neighbors.append(merged)
        
        # Remove duplicates based on move signature
        unique_neighbors = {}
        for sol, move in neighbors:
            if move not in unique_neighbors:
                unique_neighbors[move] = sol
        
        return [(unique_neighbors[move], move) for move in unique_neighbors]
    
    def _best_vehicle_type_for_demand(self, route, demand):
        """Cheapest vehicle type that can carry ``demand`` on this route."""
        feasible = [
            vehicle_type
            for vehicle_type, spec in self.problem.vehicle_types.items()
            if spec['capacity'] >= demand
        ]
        if not feasible:
            return None
        return min(
            feasible,
            key=lambda vehicle_type: (
                self.problem.vehicle_types[vehicle_type]['fixed_cost']
                + self.problem.vehicle_types[vehicle_type]['var_cost'] * route.distance
            ),
        )

    def _prepare_route_capacity(self, route, projected_demand):
        """Resize a route when elastic moves need more capacity."""
        capacity = self.problem.vehicle_types[route.vehicle_type]['capacity']
        if projected_demand <= capacity:
            return True
        if not self.elastic_vehicle_moves:
            return False
        vehicle_type = self._best_vehicle_type_for_demand(route, projected_demand)
        if vehicle_type is None:
            return False
        route.update_vehicle_type(vehicle_type)
        return True

    def _resize_affected_routes(self, solution, route_indices):
        """Choose the cheapest feasible vehicle after an elastic customer move."""
        if not self.elastic_vehicle_moves:
            return
        for route_idx in route_indices:
            if route_idx >= len(solution.routes):
                continue
            route = solution.routes[route_idx]
            vehicle_type = self._best_vehicle_type_for_demand(route, route.demand)
            if vehicle_type is not None and vehicle_type != route.vehicle_type:
                route.update_vehicle_type(vehicle_type)
        solution.compute_objective()

    def _relocate_move(self, solution, num_moves):
        """Relocate customer from one route to another."""
        moves = []
        if len(solution.routes) < 2:
            return moves
        
        attempts = 0
        max_attempts = num_moves * 3  # Try harder to find feasible moves
        
        while len(moves) < num_moves and attempts < max_attempts:
            attempts += 1
            
            # Select routes with customers
            non_empty_routes = [i for i, r in enumerate(solution.routes) if len(r.route) > 0]
            if len(non_empty_routes) < 2:
                break
            
            ri1, ri2 = random.sample(non_empty_routes, 2)
            route1 = solution.routes[ri1]
            
            # Select customer to relocate
            ci1 = random.randint(0, len(route1.route) - 1)
            customer = route1.route[ci1]
            demand = self.problem.graph.nodes[customer]['demand']
            
            # Pre-check: Can route2 accept this customer?
            route2 = solution.routes[ri2]
            projected_demand = route2.demand + demand
            if (
                projected_demand
                > max(spec['capacity'] for spec in self.problem.vehicle_types.values())
            ):
                continue
            
            # Create new solution
            new_solution = self._copy_solution(solution)
            
            # Remove from route1
            success, removed_customer = new_solution.routes[ri1].remove_node(ci1)
            if not success:
                continue
            if not self._prepare_route_capacity(
                new_solution.routes[ri2], projected_demand
            ):
                continue
            
            # Find best insertion position in route2
            best_pos = new_solution.routes[ri2].find_best_position(removed_customer)
            if best_pos is None:
                continue
            
            # Insert into route2
            if new_solution.routes[ri2].insert_node(removed_customer, best_pos):
                new_solution.compute_objective()  # CRITICAL: Recalculate
                self._resize_affected_routes(new_solution, (ri1, ri2))
                new_solution.remove_empty_routes()  # Clean up
                new_solution.compute_objective()
                if new_solution.is_feasible():
                    moves.append((new_solution, ('relocate', ri1, ri2, ci1, best_pos)))
        
        return moves
    
    def _swap_move(self, solution, num_moves):
        """Swap customers between two routes."""
        moves = []
        if len(solution.routes) < 2:
            return moves
        
        attempts = 0
        max_attempts = num_moves * 3
        
        while len(moves) < num_moves and attempts < max_attempts:
            attempts += 1
            
            non_empty_routes = [i for i, r in enumerate(solution.routes) if len(r.route) > 0]
            if len(non_empty_routes) < 2:
                break
            
            ri1, ri2 = random.sample(non_empty_routes, 2)
            route1 = solution.routes[ri1]
            route2 = solution.routes[ri2]
            
            ci1 = random.randint(0, len(route1.route) - 1)
            ci2 = random.randint(0, len(route2.route) - 1)
            
            customer1 = route1.route[ci1]
            customer2 = route2.route[ci2]
            
            demand1 = self.problem.graph.nodes[customer1]['demand']
            demand2 = self.problem.graph.nodes[customer2]['demand']
            
            # Pre-check feasibility
            new_demand1 = route1.demand - demand1 + demand2
            new_demand2 = route2.demand - demand2 + demand1
            
            if (new_demand1 > self.problem.vehicle_types[route1.vehicle_type]['capacity'] or
                new_demand2 > self.problem.vehicle_types[route2.vehicle_type]['capacity']):
                continue
            
            # Create new solution
            new_solution = self._copy_solution(solution)
            
            # Remove both customers
            success1, _ = new_solution.routes[ri1].remove_node(ci1)
            # Adjust index if ci2 > ci1 in same route (won't happen here, different routes)
            success2, _ = new_solution.routes[ri2].remove_node(ci2)
            
            if not success1 or not success2:
                continue
            
            # Insert in best positions
            pos1 = new_solution.routes[ri1].find_best_position(customer2)
            pos2 = new_solution.routes[ri2].find_best_position(customer1)
            
            if pos1 is None or pos2 is None:
                continue
            
            if (new_solution.routes[ri1].insert_node(customer2, pos1) and
                new_solution.routes[ri2].insert_node(customer1, pos2)):
                new_solution.compute_objective()
                if new_solution.is_feasible():
                    moves.append((new_solution, ('swap', ri1, ri2, ci1, ci2)))
        
        return moves
    
    def _two_opt_move(self, solution, num_moves):
        """2-opt intra-route improvement."""
        moves = []
        
        for _ in range(num_moves):
            if not solution.routes:
                break
            
            ri = random.randint(0, len(solution.routes) - 1)
            route = solution.routes[ri]
            
            if len(route.route) < 4:
                continue
            
            i = random.randint(0, len(route.route) - 3)
            j = random.randint(i + 2, len(route.route) - 1)
            
            # Create new solution
            new_solution = self._copy_solution(solution)
            new_route = new_solution.routes[ri]
            
            # Reverse segment [i+1, j]
            new_route.route = (new_route.route[:i+1] + 
                              list(reversed(new_route.route[i+1:j+1])) + 
                              new_route.route[j+1:])
            
            # Recalculate route metrics
            new_route.distance = self._calculate_route_distance(new_route)
            new_route.variable_cost = (self.problem.vehicle_types[new_route.vehicle_type]['var_cost'] * 
                                      new_route.distance)
            new_route.cost = new_route.fixed_cost + new_route.variable_cost
            
            new_solution.compute_objective()
            
            if new_solution.is_feasible():
                moves.append((new_solution, ('2-opt', ri, i, j)))
        
        return moves

    def _three_opt_move(self, solution, num_moves):
        """3-opt intra-route improvement (Lahyani et al. local search)."""
        moves = []

        for _ in range(num_moves):
            eligible = [i for i, r in enumerate(solution.routes) if len(r.route) >= 3]
            if not eligible:
                break

            ri = random.choice(eligible)
            route = solution.routes[ri]
            n = len(route.route)

            i = random.randint(0, n - 3)
            j = random.randint(i + 1, n - 2)
            k = random.randint(j + 1, n - 1)

            s1 = route.route[:i + 1]
            s2 = route.route[i + 1:j + 1]
            s3 = route.route[j + 1:k + 1]
            s4 = route.route[k + 1:]

            reconnections = [
                s1 + s2 + s3 + s4,
                s1 + s2 + list(reversed(s3)) + s4,
                s1 + list(reversed(s2)) + s3 + s4,
                s1 + list(reversed(s2)) + list(reversed(s3)) + s4,
                s1 + s3 + s2 + s4,
                s1 + s3 + list(reversed(s2)) + s4,
                s1 + list(reversed(s3)) + s2 + s4,
                s1 + list(reversed(s3)) + list(reversed(s2)) + s4,
            ]

            candidates = [seq for seq in reconnections if seq != route.route]
            if not candidates:
                continue

            new_seq = random.choice(candidates)
            new_solution = self._copy_solution(solution)
            new_route = new_solution.routes[ri]
            new_route.route = new_seq
            self._recalculate_route_metrics(new_route)
            new_solution.compute_objective()

            if new_solution.is_feasible():
                moves.append((new_solution, ('3-opt', ri, i, j, k)))

        return moves

    def _or_opt_move(self, solution, num_moves):
        """Or-opt (LLH1): relocate a chain of 1-2 adjacent customers within the same route."""
        moves = []

        for _ in range(num_moves):
            eligible = [i for i, r in enumerate(solution.routes) if len(r.route) >= 3]
            if not eligible:
                break

            ri = random.choice(eligible)
            route = solution.routes[ri]
            chain_len = random.randint(1, min(2, len(route.route) - 1))
            max_start = len(route.route) - chain_len
            start = random.randint(0, max_start)

            new_solution = self._copy_solution(solution)
            new_route = new_solution.routes[ri]
            chain = new_route.route[start:start + chain_len]
            remaining = new_route.route[:start] + new_route.route[start + chain_len:]

            insert_positions = [p for p in range(len(remaining) + 1)
                                if remaining[:p] + chain + remaining[p:] != route.route]
            if not insert_positions:
                continue

            insert_pos = random.choice(insert_positions)
            new_route.route = remaining[:insert_pos] + chain + remaining[insert_pos:]
            self._recalculate_route_metrics(new_route)
            new_solution.compute_objective()

            if new_solution.is_feasible():
                moves.append((new_solution, ('or-opt', ri, start, chain_len, insert_pos)))

        return moves

    def _inter_route_two_opt_move(self, solution, num_moves):
        """Inter-route 2-opt* (LLH8): swap tails of two routes."""
        moves = []
        if len(solution.routes) < 2:
            return moves

        attempts = 0
        max_attempts = num_moves * 3

        while len(moves) < num_moves and attempts < max_attempts:
            attempts += 1

            non_empty = [i for i, r in enumerate(solution.routes) if len(r.route) >= 2]
            if len(non_empty) < 2:
                break

            ri1, ri2 = random.sample(non_empty, 2)
            route1 = solution.routes[ri1]
            route2 = solution.routes[ri2]

            cut1 = random.randint(0, len(route1.route) - 2)
            cut2 = random.randint(0, len(route2.route) - 2)

            prefix1 = route1.route[:cut1 + 1]
            tail1 = route1.route[cut1 + 1:]
            prefix2 = route2.route[:cut2 + 1]
            tail2 = route2.route[cut2 + 1:]

            new_route1_seq = prefix1 + tail2
            new_route2_seq = prefix2 + tail1

            demand1 = sum(self.problem.graph.nodes[c]['demand'] for c in new_route1_seq)
            demand2 = sum(self.problem.graph.nodes[c]['demand'] for c in new_route2_seq)

            max_capacity = max(
                spec['capacity'] for spec in self.problem.vehicle_types.values()
            )
            if demand1 > max_capacity or demand2 > max_capacity:
                continue

            new_solution = self._copy_solution(solution)
            new_route1 = new_solution.routes[ri1]
            new_route2 = new_solution.routes[ri2]
            if (
                not self._prepare_route_capacity(new_route1, demand1)
                or not self._prepare_route_capacity(new_route2, demand2)
            ):
                continue

            new_route1.route = new_route1_seq
            new_route2.route = new_route2_seq
            self._recalculate_route_metrics(new_route1)
            self._recalculate_route_metrics(new_route2)
            new_solution.compute_objective()
            self._resize_affected_routes(new_solution, (ri1, ri2))

            if new_solution.is_feasible():
                moves.append((new_solution, ('2-opt*', ri1, ri2, cut1, cut2)))

        return moves

    def _geni_insert_move(self, solution, num_moves):
        """GENI insertion (LLH9): relocate using geometric nearest-neighbor positions."""
        moves = []
        if len(solution.routes) < 2:
            return moves

        attempts = 0
        max_attempts = num_moves * 3

        while len(moves) < num_moves and attempts < max_attempts:
            attempts += 1

            non_empty = [i for i, r in enumerate(solution.routes) if len(r.route) > 0]
            if len(non_empty) < 2:
                break

            ri1, ri2 = random.sample(non_empty, 2)
            route1 = solution.routes[ri1]
            ci1 = random.randint(0, len(route1.route) - 1)
            customer = route1.route[ci1]
            demand = self.problem.graph.nodes[customer]['demand']

            route2 = solution.routes[ri2]
            if route2.demand + demand > self.problem.vehicle_types[route2.vehicle_type]['capacity']:
                continue

            geni_positions = route2.find_geni_positions(customer)
            if not geni_positions:
                continue

            insert_pos = geni_positions[0]
            new_solution = self._copy_solution(solution)
            success, removed = new_solution.routes[ri1].remove_node(ci1)
            if not success:
                continue

            if new_solution.routes[ri2].insert_node(removed, insert_pos):
                new_solution.remove_empty_routes()
                new_solution.compute_objective()
                if new_solution.is_feasible():
                    moves.append((new_solution, ('geni', ri1, ri2, ci1, insert_pos)))

        return moves
    
    def _exchange_move(self, solution, num_moves):
        """
        Exchange sequence of customers between routes (generalized swap).
        More powerful than simple swap.
        """
        moves = []
        if len(solution.routes) < 2:
            return moves
        
        for _ in range(num_moves):
            non_empty_routes = [i for i, r in enumerate(solution.routes) if len(r.route) >= 2]
            if len(non_empty_routes) < 2:
                break
            
            ri1, ri2 = random.sample(non_empty_routes, 2)
            route1 = solution.routes[ri1]
            route2 = solution.routes[ri2]
            
            # Select sequences (length 1-2)
            len1 = random.randint(1, min(2, len(route1.route)))
            len2 = random.randint(1, min(2, len(route2.route)))
            
            start1 = random.randint(0, len(route1.route) - len1)
            start2 = random.randint(0, len(route2.route) - len2)
            
            seq1 = route1.route[start1:start1+len1]
            seq2 = route2.route[start2:start2+len2]
            
            demand_seq1 = sum(self.problem.graph.nodes[c]['demand'] for c in seq1)
            demand_seq2 = sum(self.problem.graph.nodes[c]['demand'] for c in seq2)
            
            # Check feasibility
            new_demand1 = route1.demand - demand_seq1 + demand_seq2
            new_demand2 = route2.demand - demand_seq2 + demand_seq1
            
            if (new_demand1 > self.problem.vehicle_types[route1.vehicle_type]['capacity'] or
                new_demand2 > self.problem.vehicle_types[route2.vehicle_type]['capacity']):
                continue
            
            # Create new solution
            new_solution = self._copy_solution(solution)
            
            # Exchange sequences
            new_route1 = new_solution.routes[ri1]
            new_route2 = new_solution.routes[ri2]
            
            new_route1.route = route1.route[:start1] + seq2 + route1.route[start1+len1:]
            new_route2.route = route2.route[:start2] + seq1 + route2.route[start2+len2:]
            
            # Recalculate metrics
            new_route1.distance = self._calculate_route_distance(new_route1)
            new_route1.demand = sum(self.problem.graph.nodes[c]['demand'] for c in new_route1.route)
            new_route1.variable_cost = (self.problem.vehicle_types[new_route1.vehicle_type]['var_cost'] * 
                                       new_route1.distance)
            new_route1.cost = new_route1.fixed_cost + new_route1.variable_cost
            
            new_route2.distance = self._calculate_route_distance(new_route2)
            new_route2.demand = sum(self.problem.graph.nodes[c]['demand'] for c in new_route2.route)
            new_route2.variable_cost = (self.problem.vehicle_types[new_route2.vehicle_type]['var_cost'] * 
                                       new_route2.distance)
            new_route2.cost = new_route2.fixed_cost + new_route2.variable_cost
            
            new_solution.compute_objective()
            
            if new_solution.is_feasible():
                moves.append((new_solution, ('exchange', ri1, ri2, start1, len1, start2, len2)))
        
        return moves

    def _large_exchange_move(self, solution, num_moves):
        """Cross-route segment exchange with chain length 3-6."""
        moves = []
        if len(solution.routes) < 2:
            return moves

        for _ in range(num_moves):
            eligible = [i for i, r in enumerate(solution.routes) if len(r.route) >= 3]
            if len(eligible) < 2:
                break

            ri1, ri2 = random.sample(eligible, 2)
            route1 = solution.routes[ri1]
            route2 = solution.routes[ri2]

            len1 = random.randint(3, min(6, len(route1.route)))
            len2 = random.randint(3, min(6, len(route2.route)))

            start1 = random.randint(0, len(route1.route) - len1)
            start2 = random.randint(0, len(route2.route) - len2)

            seq1 = route1.route[start1:start1 + len1]
            seq2 = route2.route[start2:start2 + len2]

            demand_seq1 = sum(self.problem.graph.nodes[c]['demand'] for c in seq1)
            demand_seq2 = sum(self.problem.graph.nodes[c]['demand'] for c in seq2)

            new_demand1 = route1.demand - demand_seq1 + demand_seq2
            new_demand2 = route2.demand - demand_seq2 + demand_seq1

            if (new_demand1 > self.problem.vehicle_types[route1.vehicle_type]['capacity'] or
                    new_demand2 > self.problem.vehicle_types[route2.vehicle_type]['capacity']):
                continue

            new_solution = self._copy_solution(solution)
            new_route1 = new_solution.routes[ri1]
            new_route2 = new_solution.routes[ri2]

            new_route1.route = route1.route[:start1] + seq2 + route1.route[start1 + len1:]
            new_route2.route = route2.route[:start2] + seq1 + route2.route[start2 + len2:]

            self._recalculate_route_metrics(new_route1)
            self._recalculate_route_metrics(new_route2)
            new_solution.compute_objective()

            if new_solution.is_feasible():
                moves.append((new_solution, ('large_exchange', ri1, ri2, start1, len1, start2, len2)))

        return moves
    
    def _vehicle_change_move(self, solution, num_moves):
        """Change vehicle type for a route."""
        moves = []
        
        for _ in range(num_moves):
            if not solution.routes:
                break
            
            ri = random.randint(0, len(solution.routes) - 1)
            route = solution.routes[ri]
            current_vt = route.vehicle_type
            
            # Find alternative vehicle types
            alternative_vts = [vt for vt in self.problem.vehicle_types.keys() 
                             if vt != current_vt and 
                             self.problem.vehicle_types[vt]['capacity'] >= route.demand]
            
            if not alternative_vts:
                continue
            
            new_vt = random.choice(alternative_vts)
            
            # Create new solution
            new_solution = self._copy_solution(solution)
            new_solution.routes[ri].update_vehicle_type(new_vt)
            new_solution.compute_objective()
            
            if new_solution.is_feasible():
                moves.append((new_solution, ('vehicle_change', ri, new_vt)))
        
        return moves

    def _best_merge_pair(self, route1, route2):
        """
        Fleet-mix and depot-aware merge: search all depot x VT combos
        with best-position insertion.
        """
        merged_demand = route1.demand + route2.demand
        suitable_vts = [
            vt for vt, v in self.problem.vehicle_types.items()
            if v['capacity'] >= merged_demand
        ]
        if not suitable_vts:
            return None

        best_merged = None
        best_cost = float('inf')

        for depot in self.problem.depots:
            for vehicle_type in suitable_vts:
                for customer_order in [route1.route + route2.route, route2.route + route1.route]:
                    merged_route = Route(self.problem, depot, vehicle_type)
                    feasible = True
                    for customer in customer_order:
                        pos = merged_route.find_best_position(customer)
                        if pos is None or not merged_route.insert_node(customer, pos):
                            feasible = False
                            break
                    if (feasible and merged_route.distance <= self.problem.max_length and
                            merged_route.cost < best_cost):
                        best_cost = merged_route.cost
                        best_merged = merged_route

        return best_merged

    def _build_merged_solution(self, solution, ri1, ri2, merged_route):
        """Build solution with routes ri1 and ri2 replaced by merged_route."""
        new_solution = Solution(self.problem)
        for idx, r in enumerate(solution.routes):
            if idx == ri1:
                new_solution.add_route(merged_route)
            elif idx != ri2:
                new_solution.add_route(r.copy())
        new_solution.compute_objective()
        return new_solution

    def _merge_routes(self, solution):
        """Merge two routes using fleet-mix and depot-aware search."""
        if len(solution.routes) < 2:
            return None

        ri1, ri2 = random.sample(range(len(solution.routes)), 2)
        best_merged = self._best_merge_pair(solution.routes[ri1], solution.routes[ri2])
        if best_merged is None:
            return None

        new_solution = self._build_merged_solution(solution, ri1, ri2, best_merged)
        if new_solution.is_feasible():
            return (new_solution, ('merge', ri1, ri2, best_merged.vehicle_type, best_merged.depot))
        return None

    def _depot_change_move(self, solution, num_moves):
        """Reassign a route to a different depot."""
        moves = []
        non_empty = [i for i, r in enumerate(solution.routes) if r.route]
        if not non_empty:
            return moves

        attempts = 0
        max_attempts = num_moves * 3

        while len(moves) < num_moves and attempts < max_attempts:
            attempts += 1
            ri = random.choice(non_empty)
            route = solution.routes[ri]
            alt_depots = [d for d in self.problem.depots if d != route.depot]
            if not alt_depots:
                continue

            new_depot = random.choice(alt_depots)
            new_solution = self._copy_solution(solution)
            new_route = new_solution.routes[ri]
            old_depot = new_route.depot
            new_route.update_depot(new_depot)
            self._recalculate_route_metrics(new_route)

            if new_route.distance > self.problem.max_length:
                continue

            new_solution.compute_objective()
            if new_solution.is_feasible():
                moves.append((new_solution, ('depot_change', ri, old_depot, new_depot)))

        return moves

    def _route_elimination_move(self, solution, num_moves):
        """Merge the smallest route into its best host to reduce route count."""
        moves = []
        if len(solution.routes) < 2:
            return moves

        for _ in range(num_moves):
            ri_small = min(
                range(len(solution.routes)),
                key=lambda i: (len(solution.routes[i].route), solution.routes[i].cost)
            )
            small_route = solution.routes[ri_small]
            if not small_route.route:
                continue

            best_result = None
            best_move = None
            best_cost = solution.objective_value

            for ri_target in range(len(solution.routes)):
                if ri_target == ri_small:
                    continue
                merged = self._best_merge_pair(small_route, solution.routes[ri_target])
                if merged is None:
                    continue
                candidate = self._build_merged_solution(solution, ri_small, ri_target, merged)
                if candidate.is_feasible() and candidate.objective_value < best_cost:
                    best_cost = candidate.objective_value
                    best_result = candidate
                    best_move = ('route_elimination', ri_small, ri_target)

            if best_result is not None:
                moves.append((best_result, best_move))

        return moves
    
    def _calculate_route_distance(self, route):
        """Calculate total distance for a route."""
        if not route.route:
            return 0.0
        
        distance = self.problem.graph[route.depot][route.route[0]]['weight']
        for i in range(len(route.route) - 1):
            distance += self.problem.graph[route.route[i]][route.route[i+1]]['weight']
        
        return distance

    def _recalculate_route_metrics(self, route):
        """Recalculate demand, distance, and cost for a route after manual edits."""
        route.demand = sum(self.problem.graph.nodes[c]['demand'] for c in route.route)
        route.distance = self._calculate_route_distance(route)
        route.variable_cost = (
            self.problem.vehicle_types[route.vehicle_type]['var_cost'] * route.distance
        )
        route.cost = route.fixed_cost + route.variable_cost

    def _create_single_customer_route(self, customer):
        """Create a feasible single-customer route (nearest depot / cheapest vehicle)."""
        best_route = None
        best_cost = float('inf')

        for depot in self.problem.depots:
            for vtype, vehicle in self.problem.vehicle_types.items():
                if self.problem.graph.nodes[customer]['demand'] > vehicle['capacity']:
                    continue
                dist = self.problem.graph[depot][customer]['weight']
                if dist > self.problem.max_length:
                    continue
                cost = vehicle['fixed_cost'] + vehicle['var_cost'] * dist
                if cost < best_cost:
                    best_cost = cost
                    candidate = Route(self.problem, depot, vtype)
                    candidate.insert_node(customer, 0)
                    best_route = candidate

        return best_route

    def _insertion_cost_increase(self, route, customer, position):
        """Marginal distance increase for inserting customer at position on route."""
        if not route.route:
            return self.problem.graph[route.depot][customer]['weight']
        if position == 0:
            return (
                self.problem.graph[route.depot][customer]['weight'] +
                self.problem.graph[customer][route.route[0]]['weight'] -
                self.problem.graph[route.depot][route.route[0]]['weight']
            )
        if position == len(route.route):
            return self.problem.graph[route.route[-1]][customer]['weight']
        prev_node = route.route[position - 1]
        next_node = route.route[position]
        return (
            self.problem.graph[prev_node][customer]['weight'] +
            self.problem.graph[customer][next_node]['weight'] -
            self.problem.graph[prev_node][next_node]['weight']
        )

    def _nearest_depot_for_customer(self, customer):
        """Depot with minimum Euclidean distance to customer."""
        return min(
            self.problem.depots,
            key=lambda d: self.problem.euclidean_distance(d, customer)
        )

    def _insertion_options_for_customer(self, solution, customer, preferred_depot=None):
        """All feasible best-per-route insertion options, sorted by cost increase."""
        options = []
        for ri, route in enumerate(solution.routes):
            pos = route.find_best_position(customer)
            if pos is None:
                continue
            cost = self._insertion_cost_increase(route, customer, pos)
            if preferred_depot is not None and route.depot != preferred_depot:
                cost += 1e-3
            options.append((ri, pos, cost))
        options.sort(key=lambda item: item[2])
        return options

    def _find_best_insertion_across_routes(self, solution, customer):
        """Find the route/position with minimum cost increase for a customer."""
        options = self._insertion_options_for_customer(solution, customer)
        if not options:
            return None, None
        best_route_idx, best_position, _ = options[0]
        return best_route_idx, best_position

    def _regret_value_for_customer(self, solution, customer, preferred_depot=None):
        """Regret = second-best insertion cost minus best insertion cost."""
        options = self._insertion_options_for_customer(solution, customer, preferred_depot)
        if not options:
            return -1.0
        if len(options) == 1:
            return float('inf')
        return options[1][2] - options[0][2]

    def _recreate_with_regret(self, ruined, removed_customers, depot_bias=False):
        """Reinsert customers in regret order (Lahyani et al. repair heuristic)."""
        pending = list(removed_customers)
        while pending:
            best_customer = None
            best_regret = -1.0
            best_option = None

            for customer in pending:
                preferred = self._nearest_depot_for_customer(customer) if depot_bias else None
                regret = self._regret_value_for_customer(ruined, customer, preferred)
                if regret > best_regret:
                    options = self._insertion_options_for_customer(ruined, customer, preferred)
                    if not options:
                        continue
                    best_regret = regret
                    best_customer = customer
                    best_option = options[0]

            if best_customer is None or best_option is None:
                customer = pending.pop(0)
                new_route = self._create_single_customer_route(customer)
                if new_route is None:
                    return False
                ruined.add_route(new_route)
                continue

            route_idx, position, _ = best_option
            ruined.routes[route_idx].insert_node(best_customer, position)
            pending.remove(best_customer)

        ruined.remove_empty_routes()
        ruined.compute_objective()
        return True

    def _remove_customers_from_solution(self, solution, to_remove):
        """Remove a set of customers; return ruined copy and removed list."""
        ruined = self._copy_solution(solution)
        removed_customers = []

        for route in ruined.routes:
            idx = 0
            while idx < len(route.route):
                if route.route[idx] in to_remove:
                    _, customer = route.remove_node(idx)
                    removed_customers.append(customer)
                else:
                    idx += 1

        ruined.remove_empty_routes()
        return ruined, removed_customers

    def _regret_relocate_move(self, solution, num_moves):
        """
        Mini ruin-recreate: remove q random customers (q in [1, 3]),
        then reinsert using regret insertion.
        """
        moves = []
        customers = list(solution.get_customers_served())
        if len(customers) < 2:
            return moves

        for _ in range(num_moves):
            max_q = min(3, len(customers) - 1)
            q = random.randint(1, max(1, max_q))
            to_remove = set(random.sample(customers, q))

            ruined, removed = self._remove_customers_from_solution(solution, to_remove)
            if not removed:
                continue

            if not self._recreate_with_regret(ruined, removed):
                continue

            if ruined.is_feasible():
                moves.append((ruined, ('regret_relocate', tuple(sorted(to_remove)))))

        return moves

    def _location_ruin_recreate(self, solution):
        """
        Location-based radial ruin-recreate (LLH2).

        Remove customers closest to a random seed, then reinsert with regret.
        """
        customers = list(solution.get_customers_served())
        if len(customers) < 2:
            return self._copy_solution(solution)

        seed = random.choice(customers)
        num_remove = max(1, math.ceil(self.ruin_fraction * len(customers)))
        ranked = sorted(
            customers,
            key=lambda c: self.problem.euclidean_distance(seed, c)
        )
        to_remove = set(ranked[:num_remove])

        ruined, removed_customers = self._remove_customers_from_solution(solution, to_remove)
        if not self._recreate_with_regret(ruined, removed_customers):
            return solution
        return ruined

    def _random_ruin_recreate(self, solution):
        """
        Random removal ruin-recreate (Lahyani et al.).

        Remove q random customers with q in [1, 5], then regret reinsert.
        """
        customers = list(solution.get_customers_served())
        if len(customers) < 2:
            return self._copy_solution(solution)

        max_q = min(5, len(customers) - 1)
        q = random.randint(1, max(1, max_q))
        to_remove = set(random.sample(customers, q))

        ruined, removed_customers = self._remove_customers_from_solution(solution, to_remove)
        if not self._recreate_with_regret(ruined, removed_customers):
            return solution
        return ruined

    def _cluster_ruin_recreate(self, solution):
        """
        Cluster removal ruin-recreate (Lahyani et al.).

        Remove seed customer plus its 2 nearest neighbors (3 total), then regret reinsert.
        """
        customers = list(solution.get_customers_served())
        if len(customers) < 2:
            return self._copy_solution(solution)

        seed = random.choice(customers)
        ranked = sorted(
            customers,
            key=lambda c: self.problem.euclidean_distance(seed, c)
        )
        cluster_size = min(3, len(customers))
        to_remove = set(ranked[:cluster_size])

        ruined, removed_customers = self._remove_customers_from_solution(solution, to_remove)
        if not self._recreate_with_regret(ruined, removed_customers):
            return solution
        return ruined

    def _depot_zone_ruin_recreate(self, solution):
        """
        Ruin customers from one nearest-depot zone, then regret reinsert
        with bias toward the customer's home depot.
        """
        customers = list(solution.get_customers_served())
        if len(customers) < 2:
            return self._copy_solution(solution)

        zones = {d: [] for d in self.problem.depots}
        for c in customers:
            zones[self._nearest_depot_for_customer(c)].append(c)

        non_empty = [d for d in self.problem.depots if zones[d]]
        zone_depot = random.choice(non_empty)
        zone_customers = zones[zone_depot]

        max_q = max(1, min(len(zone_customers), math.ceil(self.ruin_fraction * len(customers))))
        q = random.randint(1, max_q)
        to_remove = set(random.sample(zone_customers, q))

        ruined, removed_customers = self._remove_customers_from_solution(solution, to_remove)
        if not self._recreate_with_regret(ruined, removed_customers, depot_bias=True):
            return solution
        return ruined
    
    def _copy_solution(self, solution):
        """Create a deep copy of solution."""
        new_solution = Solution(self.problem)
        for route in solution.routes:
            new_solution.add_route(route.copy())
        return new_solution

    def _record_route_pool(self, solution):
        """Keep the cheapest observed route for each covered-customer subset."""
        if not self.collect_route_pool:
            return
        for route in solution.routes:
            if not route.route:
                continue
            key = tuple(sorted(route.route))
            record = self.route_pool.get(key)
            if record is None or route.cost < record['cost']:
                self.route_pool[key] = {
                    'depot': route.depot,
                    'vehicle_type': route.vehicle_type,
                    'customers': list(route.route),
                    'cost': float(route.cost),
                }
    
    def is_tabu(self, move):
        """Check if move is in tabu list."""
        return move in self.tabu_list
    
    def add_to_tabu(self, move):
        """Add move to tabu list."""
        self.tabu_list.append(move)
    
    def _vt_sweep(self, solution):
        """Deterministically pick the best feasible vehicle type per route."""
        improved = self._copy_solution(solution)
        changed = True
        while changed:
            changed = False
            for ri, route in enumerate(improved.routes):
                if not route.route:
                    continue
                best_vt = route.vehicle_type
                best_cost = route.cost
                for vt in self.problem.vehicle_types:
                    if vt == route.vehicle_type:
                        continue
                    if self.problem.vehicle_types[vt]['capacity'] < route.demand:
                        continue
                    trial = route.copy()
                    trial.update_vehicle_type(vt)
                    if (trial.distance <= self.problem.max_length and
                            trial.cost < best_cost):
                        best_cost = trial.cost
                        best_vt = vt
                if best_vt != route.vehicle_type:
                    improved.routes[ri].update_vehicle_type(best_vt)
                    changed = True
        improved.compute_objective()
        return improved

    def _route_wipe_reinsert(self, solution):
        """Eliminate smallest route by regret-reinserting its customers elsewhere."""
        if len(solution.routes) < 2:
            return solution

        route_idx = min(
            range(len(solution.routes)),
            key=lambda i: (len(solution.routes[i].route), solution.routes[i].cost),
        )
        removed = list(solution.routes[route_idx].route)
        if not removed:
            return solution

        candidate = self._copy_solution(solution)
        del candidate.routes[route_idx]
        candidate.compute_objective()
        if not self._recreate_with_regret(candidate, removed):
            return solution
        candidate.compute_objective()
        return candidate if candidate.objective_value < solution.objective_value else solution

    def intensify(self, solution):
        """
        Intensification: route wipe, VT sweep, then aggressive local search.
        """
        self.stats['intensification_count'] += 1
        print(f"  → Applying intensification...")

        improved_solution = self._route_wipe_reinsert(solution)
        improved_solution = self._vt_sweep(improved_solution)
        improved = True
        iterations = 0
        max_iterations = 50
        
        while improved and iterations < max_iterations:
            improved = False
            iterations += 1
            
            # Generate many neighbors with all operators
            neighbors = self.generate_neighbors(improved_solution, self.num_neighbors * 2)
            
            for neighbor, move in neighbors:
                if neighbor.objective_value < improved_solution.objective_value:
                    improved_solution = neighbor
                    improved = True
                    break
        
        return improved_solution
    
    def diversify(self, solution):
        """
        Diversification via rotating ruin-recreate strategies:
        location, random, cluster, depot zone.
        """
        self.stats['diversification_count'] += 1
        strategy_idx = (self.stats['diversification_count'] - 1) % 4
        strategies = [
            ('location', self._location_ruin_recreate),
            ('random', self._random_ruin_recreate),
            ('cluster', self._cluster_ruin_recreate),
            ('depot_zone', self._depot_zone_ruin_recreate),
        ]
        name, ruin_fn = strategies[strategy_idx]
        self.stats['ruin_strategies'][name] += 1
        print(f"  → Applying diversification ({name} ruin-recreate)...")
        return ruin_fn(solution)
    
    def _reset_search_state(self):
        """Clear per-run tabu state (used between multi-start runs)."""
        random.seed(self._random_seed)
        np.random.seed(self._random_seed)
        self.tabu_list.clear()
        self.stats['iterations'] = 0
        self.stats['improvements'] = 0
        self.stats['aspiration_used'] = 0
        self.stats['diversification_count'] = 0
        self.stats['intensification_count'] = 0
        self.stats['best_costs'] = []
        self.stats['current_costs'] = []
        self.stats['computation_times'] = []
        for op in self.stats['operator_usage']:
            self.stats['operator_usage'][op] = 0
        for strategy in self.stats['ruin_strategies']:
            self.stats['ruin_strategies'][strategy] = 0
        # Reset adaptive weights to profile prior so multi-start runs are independent
        self.operator_distributions = dict(self._operator_prior)
        for op in self._op_score:
            self._op_score[op] = 0.0
            self._op_uses[op] = 0
        self._segment_iterations = 0
        self._total_iterations = 0
        self.stats['operator_weights_history'] = []

    def solve(self):
        """Main Tabu Search algorithm.

        The full construction searches from three openings. A caller can set
        ``multi_start_n`` to another count. Savings and savings+learned do
        not use that count: each searches once from its chosen opening.
        """
        n_starts = 3 if self.multi_start_n is None else int(self.multi_start_n)
        # An explicit fast init must win over the three-opening default.
        # Otherwise savings+learned (the large-instance default) never runs.
        if self.init_strategy in ('savings', 'savings+learned'):
            return self._solve_from_savings_pool(
                include_learned=(self.init_strategy == 'savings+learned')
            )
        if n_starts > 1:
            return self._solve_multi_start(n_starts=n_starts)
        return self._solve_from_initial(self.generate_initial_solution())

    def _solve_from_savings_pool(self, include_learned=False):
        """Single-start search from savings, optionally competing with learned seeds."""
        label = "savings+learned" if include_learned else "savings only"
        print(f"Generating initial solution ({label})...")
        savings_solution = SA(self.problem).solve()
        savings_solution.compute_objective()
        candidates = [savings_solution]
        if include_learned:
            if not self.use_learned_partition:
                print("  Warning: savings+learned requested but use_learned_partition=False")
            else:
                best_start = savings_solution.objective_value
                for start in self._learned_partition_starts(max_starts=2, fast=True):
                    if start.objective_value <= best_start * 1.05:
                        candidates.append(start)
                        print(
                            f"  Learned start kept: cost={start.objective_value:.2f}, "
                            f"routes={len(start.routes)}"
                        )
                    else:
                        print(
                            f"  Learned start discarded "
                            f"(cost={start.objective_value:.2f} > 1.05×{best_start:.2f})"
                        )
        best = min(candidates, key=lambda sol: sol.objective_value)
        tag = "Savings"
        if best is not savings_solution:
            tag = "Learned"
        print(
            f"  {tag} init: cost={best.objective_value:.2f}, "
            f"routes={len(best.routes)}"
        )
        return self._solve_from_initial(best)

    def _solve_multi_start(self, n_starts=3):
        """Run tabu from several diverse initial solutions; return the best result."""
        savings_solution = SA(self.problem).solve()
        savings_solution.compute_objective()
        regret_candidates = self._enumerate_regret_candidates(
            max_combos=1200, max_keep=max(n_starts, 5)
        )
        shell_starts = self._diverse_shell_regret_starts(max_shells=4)
        learned_starts = self._learned_partition_starts(max_starts=2)

        starts = learned_starts + [savings_solution] + regret_candidates + shell_starts
        starts.sort(key=self._regret_solution_score)
        unique_starts = []
        seen = set()
        for start in starts:
            key = self._solution_partition_key(start)
            if key in seen:
                continue
            seen.add(key)
            unique_starts.append(start)

        # Keep the cheapest-cost starts plus one shell-diverse start.
        # Include a learned start only when it is cost-competitive with the pool
        # (within 5% of the best start) so a bad partition cannot displace better seeds.
        by_cost = sorted(unique_starts, key=lambda sol: sol.objective_value)
        by_shell = shell_starts[:1] if shell_starts else []
        competitive_learned = []
        if learned_starts and by_cost:
            best_cost = by_cost[0].objective_value
            for start in learned_starts:
                if start.objective_value <= best_cost * 1.05:
                    competitive_learned.append(start)
                    break
        merged = []
        seen = set()
        for start in competitive_learned + by_cost[:n_starts] + by_shell:
            key = self._solution_partition_key(start)
            if key in seen:
                continue
            seen.add(key)
            merged.append(start)
        unique_starts = merged[: max(n_starts + 1, n_starts)]

        global_best = None
        for run_idx, start in enumerate(unique_starts):
            print(
                f"Multi-start {run_idx + 1}/{len(unique_starts)}: "
                f"initial cost={start.objective_value:.2f}, routes={len(start.routes)}"
            )
            self._reset_search_state()
            result = self._solve_from_initial(start)
            if global_best is None or result.objective_value < global_best.objective_value:
                global_best = result
        return global_best

    def _solve_from_initial(self, initial_solution):
        """Main Tabu Search loop from a fixed initial solution."""
        start_time = time.time()

        current_solution = self._copy_solution(initial_solution)
        best_solution = self._copy_solution(current_solution)
        best_cost = self.evaluate_solution(best_solution)
        current_cost = best_cost
        self._record_route_pool(current_solution)

        print(f"Initial solution: Cost = {best_cost:.2f}, Routes = {len(best_solution.routes)}")
        
        iter_no_improve = 0
        
        # Main loop
        for iteration in range(self.max_iterations):
            iter_start = time.time()
            self.stats['iterations'] = iteration + 1
            
            # Diversification
            if iter_no_improve > 0 and iter_no_improve % self.diversification_frequency == 0:
                current_solution = self.diversify(current_solution)
                current_cost = self.evaluate_solution(current_solution)
            
            # Generate neighbors
            neighbors = self.generate_neighbors(current_solution, self.num_neighbors)
            
            if not neighbors:
                print(f"Iteration {iteration}: No neighbors generated")
                break
            
            # Select best neighbor
            best_neighbor = None
            best_neighbor_cost = float('inf')
            best_neighbor_move = None
            
            for neighbor, move in neighbors:
                neighbor_cost = self.evaluate_solution(neighbor)
                
                is_tabu_move = self.is_tabu(move)
                
                # Aspiration criteria
                if is_tabu_move and neighbor_cost < best_cost * (1 - self.aspiration_factor):
                    self.stats['aspiration_used'] += 1
                    is_tabu_move = False
                
                if not is_tabu_move and neighbor_cost < best_neighbor_cost:
                    best_neighbor = neighbor
                    best_neighbor_cost = neighbor_cost
                    best_neighbor_move = move
            
            # If no non-tabu move, accept least-worse tabu move
            if best_neighbor is None:
                for neighbor, move in neighbors:
                    neighbor_cost = self.evaluate_solution(neighbor)
                    if neighbor_cost < best_neighbor_cost:
                        best_neighbor = neighbor
                        best_neighbor_cost = neighbor_cost
                        best_neighbor_move = move
            
            if best_neighbor is None:
                break
            
            # Capture previous current cost before accepting (for adaptive credit)
            prev_current_cost = current_cost

            # Update current solution
            current_solution = best_neighbor
            current_cost = best_neighbor_cost
            self._record_route_pool(current_solution)
            
            # Update best solution and credit adaptive operator
            operator = best_neighbor_move[0]
            if current_cost < best_cost:
                best_solution = self._copy_solution(current_solution)
                best_cost = current_cost
                iter_no_improve = 0
                self.stats['improvements'] += 1
                print(f"Iteration {iteration}: New best = {best_cost:.2f} (Routes: {len(best_solution.routes)})")
                self._credit_operator(operator, self.REWARD_NEW_BEST)
                
                # Intensify on significant improvement
                if iteration > 50 and self.stats['improvements'] % 5 == 0:
                    intensified = self.intensify(best_solution)
                    if intensified.objective_value < best_cost:
                        best_solution = intensified
                        best_cost = best_solution.objective_value
                        self._record_route_pool(best_solution)
                        print(f"    Intensification improved to {best_cost:.2f}")
            else:
                iter_no_improve += 1
                if current_cost < prev_current_cost:
                    self._credit_operator(operator, self.REWARD_IMPROVE)
                else:
                    self._credit_operator(operator, self.REWARD_ACCEPT)
            
            # Add to tabu list
            self.add_to_tabu(best_neighbor_move)
            
            # Track operator usage
            if operator in self.stats['operator_usage']:
                self.stats['operator_usage'][operator] += 1

            # Adaptive weight segment update
            if self.adaptive_operators:
                self._segment_iterations += 1
                self._total_iterations += 1
                if self._segment_iterations >= self.adaptive_segment:
                    self._update_operator_weights()
            
            # Track statistics
            self.stats['best_costs'].append(best_cost)
            self.stats['current_costs'].append(current_cost)
            self.stats['computation_times'].append(time.time() - iter_start)
            
            # Early stopping
            if iter_no_improve >= self.max_iter_no_improve:
                print(f"Iteration {iteration}: No improvement for {self.max_iter_no_improve} iterations - stopping")
                break
        
        total_time = time.time() - start_time
        
        # Final intensification
        print("Applying final intensification...")
        final_intensified = self.intensify(best_solution)
        self._record_route_pool(final_intensified)
        if final_intensified.objective_value < best_cost:
            best_solution = final_intensified
            best_cost = best_solution.objective_value
            print(f"Final intensification improved to {best_cost:.2f}")

        if len(self._customer_nodes()) >= 25:
            print("Applying shell reshuffle pass...")
            reshuffled = self._shell_reshuffle_improve(best_solution)
            self._record_route_pool(reshuffled)
            if reshuffled.objective_value < best_cost:
                reshuffled = self.intensify(reshuffled)
                self._record_route_pool(reshuffled)
                if reshuffled.objective_value < best_cost:
                    best_solution = reshuffled
                    best_cost = best_solution.objective_value
                    print(f"Shell reshuffle improved to {best_cost:.2f}")

        print(f"\n{'='*80}")
        print(f"Tabu Search completed in {total_time:.2f}s")
        print(f"Best cost: {best_cost:.2f}")
        print(f"Number of routes: {len(best_solution.routes)}")
        print(f"Improvements: {self.stats['improvements']}")
        print(f"Diversifications: {self.stats['diversification_count']}")
        print(f"Intensifications: {self.stats['intensification_count']}")
        print(f"Aspiration used: {self.stats['aspiration_used']}")
        print(f"\nOperator usage:")
        for op, count in self.stats['operator_usage'].items():
            print(f"  {op}: {count}")
        print(f"{'='*80}\n")
        
        # Build convergence history for external use
        self.convergence_history = {
            'iteration': list(range(len(self.stats['best_costs']))),
            'best_cost': self.stats['best_costs'].copy(),
            'current_cost': self.stats['current_costs'].copy()
        }
        
        return best_solution
    
    def plot_convergence(self, save_path=None):
        """Plot convergence curve."""
        plt.figure(figsize=(12, 6))
        
        iterations = range(1, len(self.stats['best_costs']) + 1)
        plt.plot(iterations, self.stats['best_costs'], 'b-', label='Best Cost', linewidth=2)
        plt.plot(iterations, self.stats['current_costs'], 'r-', label='Current Cost', alpha=0.5)
        
        plt.xlabel('Iteration')
        plt.ylabel('Cost')
        plt.title('Tabu Search Convergence (Improved)')
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            print(f"Convergence plot saved to: {save_path}")
        else:
            plt.show()
        
        plt.close()
