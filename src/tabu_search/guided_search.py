"""Guided variants of the Tabu Search, used for the oracle tests of the learning study.

The final study showed that a better depot partition has a low ceiling: even the
best known partition improves the final gap of TS-ML by about 0.3 points. Before
a new learning target is built, each candidate target is tested with an oracle
(the best known solution in place of a prediction) and with noisy oracles. A
target is worth learning only if its oracle clearly beats TS-ML and the
non-learned rule that a learner would have to beat.

GuidedTabuSearch is a subclass of TabuSearchImproved. tabu_improved.py is not
modified, so the runs of the final study stay reproducible. A Guidance object
is attached after create_tabu_search. Three guidance points exist:

    A  candidate lists    relocate, swap, exchange and 2-opt* pick the second
                          route from the candidate list of a customer instead of
                          at random (with probability rho, else as before)
    B  removal scores     the four ruin-and-recreate rules pick their seed or
                          their removed customers with weights instead of
                          uniformly. The sizes of the removals are unchanged.
    C  route shell        one extra opening built by regret insertion into the
                          (depot, vehicle type) shell of a reference solution

The overridden move and ruin methods are copies of those of TabuSearchImproved.
Only the selection lines differ, and with no guidance they behave as before.
"""

from __future__ import annotations

import math
import random

import numpy as np

import tabu_improved as _TI
from tabu_improved import TabuSearchImproved


# ---------------------------------------------------------------------------
# Guidance data
# ---------------------------------------------------------------------------

def co_route_sets(routes):
    """customer -> set of the other customers of its route."""
    out = {}
    for r in routes:
        cs = [int(c) for c in r["customers"]]
        s = set(cs)
        for c in cs:
            out[c] = s - {c}
    return out


def perturb_routes(routes, fraction, seed):
    """Move round(fraction * n) customers of a solution to a random other route.

    Used for the noisy oracles. Only the customer -> route grouping matters for
    the guidance, so capacities are not checked.
    """
    if fraction <= 0:
        return [dict(r, customers=list(r["customers"])) for r in routes]
    rng = random.Random(seed)
    out = [dict(r, customers=list(r["customers"])) for r in routes]
    customers = sorted(int(c) for r in out for c in r["customers"])
    moved = rng.sample(customers, int(round(fraction * len(customers))))
    for c in moved:
        src = next(r for r in out if c in r["customers"])
        others = [r for r in out if r is not src]
        if not others:
            continue
        src["customers"].remove(c)
        dst = rng.choice(others)
        dst["customers"].insert(rng.randint(0, len(dst["customers"])), c)
    return out


class Guidance:
    """What a guided run uses in place of a learned prediction.

    candidates  customer -> ordered list of partner customers (A), or None
    rho         probability that a move uses the candidate list
    removal     "oracle" (misplacement with respect to reference co-routes),
                "worst" (detour cost of the customer), or None (B)
    reference   co-route sets of the reference solution, for removal "oracle"
    shell       list of (depot, vehicle_type) of the reference routes (C), or None
    """

    def __init__(self, candidates=None, rho=0.9, removal=None, reference=None, shell=None,
                 force_shell=False, route_floor=None, learned_types=False, both_openings=False,
                 sp_recombine=False, sp_time=30.0, div_bandit=None, ucb_c=0.5):
        self.candidates = candidates
        # Option (b) of the strategy, Section 10.8
        self.learned_types = bool(learned_types)    # LT: learned openings for every vehicle type
        self.both_openings = bool(both_openings)    # LB: search from savings and learned, half budget each
        # Strategy Section 10.9
        self.sp_recombine = bool(sp_recombine)      # set partitioning over the route pool after the search
        self.sp_time = float(sp_time)
        self.div_bandit = div_bandit                # None (cyclic, as TS-ML), "ucb" or "random"
        self.ucb_c = float(ucb_c)
        self.bandit = {"n": [0, 0, 0, 0], "s": [0.0, 0.0, 0.0, 0.0], "t": 0, "pending": None}
        self.force_shell = bool(force_shell)
        self.route_floor = route_floor
        self.rho = float(rho)
        self.removal = removal
        self.reference = reference
        self.shell = shell
        self.stats = {"guided_picks": 0, "unguided_picks": 0, "no_partner": 0,
                      "weighted_removals": 0, "shell_opening_cost": None, "floor_rejected": 0,
                      "learned_type_openings": None, "both_openings_results": None,
                      "sp": None, "bandit_choices": [0, 0, 0, 0], "bandit_successes": [0, 0, 0, 0]}


def knn_candidates(problem, customers, k):
    """k nearest customers of each customer, ties broken by customer id."""
    out = {}
    for c in customers:
        ranked = sorted((x for x in customers if x != c),
                        key=lambda x: (problem.euclidean_distance(c, x), x))
        out[c] = ranked[:k]
    return out


def oracle_candidates(co_routes, problem):
    """Customers of the same reference route, nearest first."""
    return {c: sorted(s, key=lambda x: (problem.euclidean_distance(c, x), x))
            for c, s in co_routes.items()}


def oracle_fill_candidates(co_routes, problem, customers, k):
    """Lists of length k: the reference partners among the nearest customers first, then the
    nearest other customers. Same length as knn_candidates, so only the choice of the partners
    differs (the ceiling of a learned ranking of the near customers)."""
    knn = knn_candidates(problem, customers, len(customers))
    out = {}
    for c in customers:
        part = co_routes.get(c, set())
        ranked = [x for x in knn[c] if x in part][:k]
        out[c] = ranked + [x for x in knn[c] if x not in part][:k - len(ranked)]
    return out


# ---------------------------------------------------------------------------
# Guided search
# ---------------------------------------------------------------------------

class GuidedTabuSearch(TabuSearchImproved):
    """TabuSearchImproved with an optional Guidance (see the module docstring)."""

    guidance = None

    @classmethod
    def attach(cls, ts, guidance):
        ts.__class__ = cls
        ts.guidance = guidance
        if guidance is not None and getattr(guidance, "sp_recombine", False):
            ts.collect_route_pool = True
        return ts

    # --- helpers -----------------------------------------------------------

    def _use_candidates(self):
        g = self.guidance
        return g is not None and g.candidates is not None and random.random() < g.rho

    @staticmethod
    def _positions(solution):
        return {c: (ri, pos) for ri, r in enumerate(solution.routes) for pos, c in enumerate(r.route)}

    def _partner(self, solution, customer, ri1, eligible):
        """(route, position) of the first candidate of ``customer`` in another eligible route.

        The candidate list is scanned from a random start so that the moves of
        one customer do not always use the same partner.
        """
        cands = self.guidance.candidates.get(customer, [])
        if not cands:
            return None
        where = self._positions(solution)
        ok = set(eligible)
        start = random.randint(0, len(cands) - 1)
        for t in range(len(cands)):
            j = cands[(start + t) % len(cands)]
            loc = where.get(j)
            if loc is not None and loc[0] != ri1 and loc[0] in ok:
                return loc
        return None

    def _guided_pair(self, solution, eligible):
        """ri1, ci1, ri2, pos2 from a candidate list, or None to fall back to random."""
        ri1 = random.choice(eligible)
        route1 = solution.routes[ri1]
        ci1 = random.randint(0, len(route1.route) - 1)
        loc = self._partner(solution, route1.route[ci1], ri1, eligible)
        if loc is None:
            self.guidance.stats["no_partner"] += 1
            return None
        self.guidance.stats["guided_picks"] += 1
        return ri1, ci1, loc[0], loc[1]

    # --- A: moves (copies of the parent methods, selection lines changed) ---

    def _relocate_move(self, solution, num_moves):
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
            pick = self._guided_pair(solution, non_empty_routes) if self._use_candidates() else None
            if pick is not None:
                ri1, ci1, ri2, _ = pick
                route1 = solution.routes[ri1]
            else:
                if self.guidance is not None:
                    self.guidance.stats["unguided_picks"] += 1
                ri1, ri2 = random.sample(non_empty_routes, 2)
                route1 = solution.routes[ri1]
                ci1 = random.randint(0, len(route1.route) - 1)
            customer = route1.route[ci1]
            demand = self.problem.graph.nodes[customer]['demand']
            route2 = solution.routes[ri2]
            projected_demand = route2.demand + demand
            if projected_demand > max(spec['capacity'] for spec in self.problem.vehicle_types.values()):
                continue
            new_solution = self._copy_solution(solution)
            success, removed_customer = new_solution.routes[ri1].remove_node(ci1)
            if not success:
                continue
            if not self._prepare_route_capacity(new_solution.routes[ri2], projected_demand):
                continue
            best_pos = new_solution.routes[ri2].find_best_position(removed_customer)
            if best_pos is None:
                continue
            if new_solution.routes[ri2].insert_node(removed_customer, best_pos):
                new_solution.compute_objective()
                self._resize_affected_routes(new_solution, (ri1, ri2))
                new_solution.remove_empty_routes()
                new_solution.compute_objective()
                if new_solution.is_feasible():
                    moves.append((new_solution, ('relocate', ri1, ri2, ci1, best_pos)))
        return moves

    def _swap_move(self, solution, num_moves):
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
            pick = self._guided_pair(solution, non_empty_routes) if self._use_candidates() else None
            if pick is not None:
                ri1, ci1, ri2, ci2 = pick
                route1 = solution.routes[ri1]
                route2 = solution.routes[ri2]
            else:
                if self.guidance is not None:
                    self.guidance.stats["unguided_picks"] += 1
                ri1, ri2 = random.sample(non_empty_routes, 2)
                route1 = solution.routes[ri1]
                route2 = solution.routes[ri2]
                ci1 = random.randint(0, len(route1.route) - 1)
                ci2 = random.randint(0, len(route2.route) - 1)
            customer1 = route1.route[ci1]
            customer2 = route2.route[ci2]
            demand1 = self.problem.graph.nodes[customer1]['demand']
            demand2 = self.problem.graph.nodes[customer2]['demand']
            new_demand1 = route1.demand - demand1 + demand2
            new_demand2 = route2.demand - demand2 + demand1
            if (new_demand1 > self.problem.vehicle_types[route1.vehicle_type]['capacity'] or
                    new_demand2 > self.problem.vehicle_types[route2.vehicle_type]['capacity']):
                continue
            new_solution = self._copy_solution(solution)
            success1, _ = new_solution.routes[ri1].remove_node(ci1)
            success2, _ = new_solution.routes[ri2].remove_node(ci2)
            if not success1 or not success2:
                continue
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

    def _exchange_move(self, solution, num_moves):
        moves = []
        if len(solution.routes) < 2:
            return moves
        for _ in range(num_moves):
            non_empty_routes = [i for i, r in enumerate(solution.routes) if len(r.route) >= 2]
            if len(non_empty_routes) < 2:
                break
            pick = self._guided_pair(solution, non_empty_routes) if self._use_candidates() else None
            if pick is not None:
                # The two chains start at the customer and at its partner.
                ri1, ci1, ri2, ci2 = pick
                route1 = solution.routes[ri1]
                route2 = solution.routes[ri2]
                len1 = random.randint(1, min(2, len(route1.route)))
                len2 = random.randint(1, min(2, len(route2.route)))
                start1 = min(ci1, len(route1.route) - len1)
                start2 = min(ci2, len(route2.route) - len2)
            else:
                if self.guidance is not None:
                    self.guidance.stats["unguided_picks"] += 1
                ri1, ri2 = random.sample(non_empty_routes, 2)
                route1 = solution.routes[ri1]
                route2 = solution.routes[ri2]
                len1 = random.randint(1, min(2, len(route1.route)))
                len2 = random.randint(1, min(2, len(route2.route)))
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
            for nr in (new_route1, new_route2):
                nr.distance = self._calculate_route_distance(nr)
                nr.demand = sum(self.problem.graph.nodes[c]['demand'] for c in nr.route)
                nr.variable_cost = self.problem.vehicle_types[nr.vehicle_type]['var_cost'] * nr.distance
                nr.cost = nr.fixed_cost + nr.variable_cost
            new_solution.compute_objective()
            if new_solution.is_feasible():
                moves.append((new_solution, ('exchange', ri1, ri2, start1, len1, start2, len2)))
        return moves

    def _inter_route_two_opt_move(self, solution, num_moves):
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
            pick = self._guided_pair(solution, non_empty) if self._use_candidates() else None
            cut1 = cut2 = None
            if pick is not None:
                # New arc (customer -> partner): route1 is cut after the customer
                # and continues with the partner and the rest of route2.
                ri1, ci1, ri2, ci2 = pick
                route1 = solution.routes[ri1]
                route2 = solution.routes[ri2]
                if ci1 <= len(route1.route) - 2 and 1 <= ci2 <= len(route2.route) - 1:
                    cut1, cut2 = ci1, ci2 - 1
                else:
                    self.guidance.stats["no_partner"] += 1
            if cut1 is None:
                if self.guidance is not None:
                    self.guidance.stats["unguided_picks"] += 1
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
            max_capacity = max(spec['capacity'] for spec in self.problem.vehicle_types.values())
            if demand1 > max_capacity or demand2 > max_capacity:
                continue
            new_solution = self._copy_solution(solution)
            new_route1 = new_solution.routes[ri1]
            new_route2 = new_solution.routes[ri2]
            if (not self._prepare_route_capacity(new_route1, demand1)
                    or not self._prepare_route_capacity(new_route2, demand2)):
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

    # --- B: removal weights -------------------------------------------------

    def _removal_weights(self, solution, customers):
        """Weight of each customer for removal, or None for uniform choices."""
        g = self.guidance
        if g is None or g.removal is None:
            return None
        g.stats["weighted_removals"] += 1
        eps = 0.05
        if g.removal == "oracle":
            current = {}
            for r in solution.routes:
                s = set(r.route)
                for c in r.route:
                    current[c] = s - {c}
            w = []
            for c in customers:
                a, b = current.get(c, set()), g.reference.get(c, set())
                union = a | b
                w.append(eps + (len(union - (a & b)) / len(union) if union else 0.0))
            return w
        if g.removal == "worst":
            dist = self.problem.euclidean_distance
            detour = {}
            for r in solution.routes:
                seq = [r.depot] + list(r.route)
                for p in range(1, len(seq)):
                    prev, c = seq[p - 1], seq[p]
                    nxt = seq[p + 1] if p + 1 < len(seq) else None
                    d = dist(prev, c) + (dist(c, nxt) - dist(prev, nxt) if nxt is not None else 0.0)
                    detour[c] = max(d, 0.0)
            top = max(detour.values()) if detour else 1.0
            return [eps + detour.get(c, 0.0) / (top or 1.0) for c in customers]
        raise ValueError(g.removal)

    @staticmethod
    def _weighted_sample(items, weights, q):
        """q distinct items, drawn without replacement with probability proportional to weight."""
        items, weights = list(items), list(weights)
        out = []
        for _ in range(min(q, len(items))):
            k = random.choices(range(len(items)), weights=weights, k=1)[0]
            out.append(items.pop(k))
            weights.pop(k)
        return out

    def _location_ruin_recreate(self, solution):
        customers = list(solution.get_customers_served())
        if len(customers) < 2:
            return self._copy_solution(solution)
        w = self._removal_weights(solution, customers)
        seed = random.choice(customers) if w is None else self._weighted_sample(customers, w, 1)[0]
        num_remove = max(1, math.ceil(self.ruin_fraction * len(customers)))
        ranked = sorted(customers, key=lambda c: self.problem.euclidean_distance(seed, c))
        to_remove = set(ranked[:num_remove])
        ruined, removed_customers = self._remove_customers_from_solution(solution, to_remove)
        if not self._recreate_with_regret(ruined, removed_customers):
            return solution
        return ruined

    def _random_ruin_recreate(self, solution):
        customers = list(solution.get_customers_served())
        if len(customers) < 2:
            return self._copy_solution(solution)
        max_q = min(5, len(customers) - 1)
        q = random.randint(1, max(1, max_q))
        w = self._removal_weights(solution, customers)
        to_remove = set(random.sample(customers, q) if w is None else self._weighted_sample(customers, w, q))
        ruined, removed_customers = self._remove_customers_from_solution(solution, to_remove)
        if not self._recreate_with_regret(ruined, removed_customers):
            return solution
        return ruined

    def _cluster_ruin_recreate(self, solution):
        customers = list(solution.get_customers_served())
        if len(customers) < 2:
            return self._copy_solution(solution)
        w = self._removal_weights(solution, customers)
        seed = random.choice(customers) if w is None else self._weighted_sample(customers, w, 1)[0]
        ranked = sorted(customers, key=lambda c: self.problem.euclidean_distance(seed, c))
        cluster_size = min(3, len(customers))
        to_remove = set(ranked[:cluster_size])
        ruined, removed_customers = self._remove_customers_from_solution(solution, to_remove)
        if not self._recreate_with_regret(ruined, removed_customers):
            return solution
        return ruined

    def _depot_zone_ruin_recreate(self, solution):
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
        w = self._removal_weights(solution, zone_customers)
        to_remove = set(random.sample(zone_customers, q) if w is None
                        else self._weighted_sample(zone_customers, w, q))
        ruined, removed_customers = self._remove_customers_from_solution(solution, to_remove)
        if not self._recreate_with_regret(ruined, removed_customers, depot_bias=True):
            return solution
        return ruined

    # --- C: shell opening ---------------------------------------------------

    # --- Section 10.9: set partitioning over the route pool -------------------

    def solve(self):
        best = super().solve()
        g = self.guidance
        if g is None or not g.sp_recombine:
            return best
        return self._sp_recombine(best)

    def _sp_recombine(self, best):
        """Cheapest exact cover of the customers by routes of the pool (Gurobi, 1 thread)."""
        import time as _time
        import gurobipy as gp
        from route import Route
        from solution import Solution
        t0 = _time.time()
        self._record_route_pool(best)            # the incumbent is always a feasible start
        pool = list(self.route_pool.values())
        customers = self._customer_nodes()
        info = {"pool_routes": len(pool), "tabu_cost": float(best.objective_value)}
        env = gp.Env(empty=True)
        env.setParam("OutputFlag", 0)
        env.start()
        m = gp.Model(env=env)
        m.Params.Threads = 1
        m.Params.TimeLimit = self.guidance.sp_time
        m.Params.MIPGap = 0.0
        x = m.addVars(len(pool), vtype=gp.GRB.BINARY, obj=[r["cost"] for r in pool])
        cover = {c: [] for c in customers}
        for k, r in enumerate(pool):
            for c in r["customers"]:
                cover[c].append(k)
        for c in customers:
            m.addConstr(gp.quicksum(x[k] for k in cover[c]) == 1)
        best_keys = {tuple(sorted(r.route)) for r in best.routes if r.route}
        for k, r in enumerate(pool):
            x[k].Start = 1.0 if tuple(sorted(r["customers"])) in best_keys else 0.0
        m.optimize()
        info.update(status=int(m.Status), sp_cost=float(m.ObjVal) if m.SolCount else None,
                    bound=float(m.ObjBound) if m.SolCount else None, seconds=round(_time.time() - t0, 3))
        result = best
        if m.SolCount and m.ObjVal < best.objective_value - 1e-6:
            sol = Solution(self.problem)
            for k, r in enumerate(pool):
                if x[k].X > 0.5:
                    route = Route(self.problem, r["depot"], r["vehicle_type"])
                    for pos, c in enumerate(r["customers"]):
                        route.insert_node(c, pos)
                    sol.add_route(route)
            sol.compute_objective()
            if sol.is_feasible() and len(sol.get_customers_served()) == len(customers):
                improved = self.intensify(sol)
                result = improved if improved.objective_value < sol.objective_value else sol
                info["after_intensify"] = float(result.objective_value)
            else:
                info["rebuild_failed"] = True
        m.dispose()
        env.dispose()
        info["total_seconds"] = round(_time.time() - t0, 3)
        self.guidance.stats["sp"] = info
        return result

    # --- Section 10.9: bandit choice of the diversification ------------------

    def diversify(self, solution):
        g = self.guidance
        if g is None or g.div_bandit is None:
            return super().diversify(solution)
        b = g.bandit
        # Reward of the previous choice: 1 if, in the iterations since that ruin, the current
        # solution went below its cost just before the ruin (revised after the smoke test,
        # where "best improved" was never observed; Section 10.9).
        cur = self.stats["current_costs"]
        if b["pending"] is not None:
            arm, start, c0 = b["pending"]
            window = cur[start:]
            success = 1.0 if (c0 is not None and window and min(window) < c0 - 1e-9) else 0.0
            b["s"][arm] += success
            g.stats["bandit_successes"][arm] += int(success)
        b["t"] += 1
        if g.div_bandit == "random":
            arm = random.randrange(4)
        elif 0 in b["n"]:
            arm = b["n"].index(0)
        else:
            arm = max(range(4), key=lambda a: b["s"][a] / b["n"][a]
                      + g.ucb_c * math.sqrt(math.log(b["t"]) / b["n"][a]))
        b["n"][arm] += 1
        g.stats["bandit_choices"][arm] += 1
        b["pending"] = (arm, len(cur), float(solution.objective_value))
        self.stats['diversification_count'] += 1
        strategies = [
            ('location', self._location_ruin_recreate),
            ('random', self._random_ruin_recreate),
            ('cluster', self._cluster_ruin_recreate),
            ('depot_zone', self._depot_zone_ruin_recreate),
        ]
        name, ruin_fn = strategies[arm]
        self.stats['ruin_strategies'][name] += 1
        return ruin_fn(solution)

    def generate_neighbors(self, solution, num_neighbors):
        """With a route floor, neighbours with fewer non-empty routes than the floor are dropped."""
        neighbors = super().generate_neighbors(solution, num_neighbors)
        g = self.guidance
        if g is None or g.route_floor is None:
            return neighbors
        kept = [(sol, mv) for sol, mv in neighbors
                if sum(1 for r in sol.routes if r.route) >= g.route_floor]
        g.stats["floor_rejected"] += len(neighbors) - len(kept)
        return kept if kept else neighbors

    def _solve_from_savings_pool(self, include_learned=False):
        """With force_shell, the search starts from the shell opening alone.

        With both_openings (LB), the search runs from the savings opening and from the cheapest
        learned opening, each with half of the iteration budget, and keeps the better result.
        """
        g = self.guidance
        if g is not None and g.both_openings and include_learned and self.use_learned_partition:
            savings = _TI.SA(self.problem).solve()   # module attribute, so run_ts_ml.py can record it
            savings.compute_objective()
            learned = self._learned_partition_starts(max_starts=2, fast=True)
            starts = [savings] + ([min(learned, key=lambda s: s.objective_value)] if learned else [])
            full = (self.max_iterations, self.max_iter_no_improve)
            if len(starts) == 2:
                self.max_iterations, self.max_iter_no_improve = full[0] // 2, full[1] // 2
            best, results = None, []
            try:
                for k, start in enumerate(starts):
                    if k:
                        self._reset_search_state()
                    res = self._solve_from_initial(start)
                    results.append(float(res.objective_value))
                    if best is None or res.objective_value < best.objective_value:
                        best = res
            finally:
                self.max_iterations, self.max_iter_no_improve = full
            g.stats["both_openings_results"] = results
            return best
        if g is None or not g.force_shell or not g.shell:
            return super()._solve_from_savings_pool(include_learned=include_learned)
        start = self._regret_route_construction(list(g.shell))
        if not (start.is_feasible() and len(start.get_customers_served()) == len(self._customer_nodes())):
            return super()._solve_from_savings_pool(include_learned=include_learned)
        start.compute_objective()
        g.stats["shell_opening_cost"] = float(start.objective_value)
        return self._solve_from_initial(start)

    def _learned_type_starts(self, max_starts=2):
        """LT: one learned opening per vehicle type.

        Each depot d of the predicted partition gets ceil(demand of d / Q_t) routes of type t;
        one regret construction per type and per penalty (strong, weak). The cheapest feasible
        openings that cover every customer are returned.
        """
        model = self._load_partition_model()
        if model is None:
            return []
        assignment = model.predict_assignment(self.problem)
        if not assignment:
            return []
        demand = {}
        for c, d in assignment.items():
            demand[d] = demand.get(d, 0.0) + float(self.problem.graph.nodes[c]["demand"])
        n_customers = len(self._customer_nodes())
        cands, seen, log = [], set(), []
        for vt, spec in sorted(self.problem.vehicle_types.items(), key=lambda kv: kv[1]["capacity"]):
            shell = []
            for d in sorted(demand):
                shell += [(d, vt)] * max(1, math.ceil(demand[d] / spec["capacity"] - 1e-9))
            for penalty in (self.assignment_penalty_strong, self.assignment_penalty_weak):
                cand = self._regret_route_construction(shell, assignment=assignment, assignment_penalty=penalty)
                ok = cand is not None and cand.is_feasible() and len(cand.get_customers_served()) == n_customers
                if ok:
                    cand.compute_objective()
                log.append({"type": int(vt), "routes": len(shell), "feasible": bool(ok),
                            "cost": float(cand.objective_value) if ok else None})
                if not ok:
                    continue
                key = self._solution_partition_key(cand)
                if key in seen:
                    continue
                seen.add(key)
                cands.append(cand)
        self.guidance.stats["learned_type_openings"] = log
        return sorted(cands, key=lambda s: s.objective_value)[:max_starts]

    def _learned_partition_starts(self, max_starts=2, fast=False):
        g = self.guidance
        if g is not None and g.learned_types and self.use_learned_partition:
            return self._learned_type_starts(max_starts=max_starts)
        starts = super()._learned_partition_starts(max_starts=max_starts, fast=fast)
        g = self.guidance
        if g is not None and g.shell:
            cand = self._regret_route_construction(list(g.shell))
            if cand.is_feasible() and len(cand.get_customers_served()) == len(self._customer_nodes()):
                g.stats["shell_opening_cost"] = float(cand.objective_value)
                starts = list(starts) + [cand]
        return starts
