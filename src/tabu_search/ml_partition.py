"""
Learned customer→depot partitioning for MDFSMOVRP.

Scores each (customer, depot) pair with a binary classifier, then builds a
capacity-aware assignment used to seed Tabu multi-start shells.
"""

from __future__ import annotations

import math
import os
from collections import defaultdict

import numpy as np

FEATURE_NAMES = [
    "dist_to_depot",
    "depot_rank",
    "dist_nearest_depot",
    "dist_second_nearest_depot",
    "demand",
    "demand_over_mean_cap",
    "norm_x",
    "norm_y",
    "dist_to_centroid",
    "local_demand_density",
    "lattice_fraction",
    "nn_index",
    "log_n_customers",
]


def _customers(problem):
    return [
        n for n in problem.graph.nodes
        if problem.graph.nodes[n]["type"] == "customer"
    ]


def _depots(problem):
    return list(problem.depots)


def _coords(problem, node):
    data = problem.graph.nodes[node]
    return float(data["x"]), float(data["y"])


def _mean_capacity(problem):
    caps = [v["capacity"] for v in problem.vehicle_types.values()]
    return float(np.mean(caps)) if caps else 1.0


def _max_capacity(problem):
    caps = [v["capacity"] for v in problem.vehicle_types.values()]
    return float(max(caps)) if caps else 1.0


def _local_demand_density(problem, customers, k=3):
    """Sum of demand of k nearest customers (including self)."""
    density = {}
    for c in customers:
        dists = []
        for other in customers:
            d = problem.euclidean_distance(c, other) if c != other else 0.0
            dists.append((d, problem.graph.nodes[other]["demand"]))
        dists.sort(key=lambda item: item[0])
        density[c] = sum(dem for _, dem in dists[:k])
    return density


def extract_pair_features(problem):
    """
    Build one feature row per (customer, depot) pair.

    Returns:
        X: (n_pairs, n_features) float array
        pairs: list of (customer, depot) tuples aligned with rows of X
        feature_names: list of feature column names
    """
    customers = _customers(problem)
    depots = _depots(problem)
    if not customers or not depots:
        return np.zeros((0, len(FEATURE_NAMES))), [], list(FEATURE_NAMES)

    xs = [problem.graph.nodes[c]["x"] for c in customers]
    ys = [problem.graph.nodes[c]["y"] for c in customers]
    min_x, max_x = min(xs), max(xs)
    min_y, max_y = min(ys), max(ys)
    span_x = max(max_x - min_x, 1e-9)
    span_y = max(max_y - min_y, 1e-9)
    cx = float(np.mean(xs))
    cy = float(np.mean(ys))
    mean_cap = _mean_capacity(problem)
    density = _local_demand_density(problem, customers, k=min(3, len(customers)))
    # Instance-level geometry (broadcast onto every pair so the classifier can
    # condition on layout type without a separate model).
    lat_frac = lattice_fraction(problem)
    nn_idx = nn_index(problem)
    log_n = math.log1p(len(customers))

    rows = []
    pairs = []
    for customer in customers:
        demand = float(problem.graph.nodes[customer]["demand"])
        x, y = _coords(problem, customer)
        depot_dists = [
            (depot, problem.euclidean_distance(customer, depot)) for depot in depots
        ]
        depot_dists_sorted = sorted(depot_dists, key=lambda item: item[1])
        nearest = depot_dists_sorted[0][1]
        second = (
            depot_dists_sorted[1][1]
            if len(depot_dists_sorted) > 1
            else depot_dists_sorted[0][1]
        )
        rank_by_depot = {
            depot: rank for rank, (depot, _) in enumerate(depot_dists_sorted)
        }
        dist_centroid = ((x - cx) ** 2 + (y - cy) ** 2) ** 0.5

        for depot, dist in depot_dists:
            rows.append([
                dist,
                float(rank_by_depot[depot]),
                nearest,
                second,
                demand,
                demand / mean_cap,
                (x - min_x) / span_x,
                (y - min_y) / span_y,
                dist_centroid,
                float(density[customer]),
                lat_frac,
                nn_idx,
                log_n,
            ])
            pairs.append((customer, depot))

    return np.asarray(rows, dtype=float), pairs, list(FEATURE_NAMES)


def assignment_from_routes(routes):
    """Customer→depot map from M5-style or harvested route dicts."""
    true_depot = {}
    for route in routes:
        depot = route["depot"]
        customers = route.get("customers")
        if customers is None:
            customers = route.get("route") or []
        for customer in customers:
            true_depot[int(customer)] = depot
    return true_depot


def labels_from_m5_routes(m5_routes, pairs):
    """Binary labels: 1 if customer is served from that depot in the M5 optimum."""
    true_depot = assignment_from_routes(m5_routes)
    return np.asarray(
        [1 if true_depot.get(c) == d else 0 for c, d in pairs],
        dtype=int,
    )


def labels_from_assignment(assignment, pairs):
    """Binary labels from a customer→depot dict."""
    return np.asarray(
        [1 if assignment.get(c) == d else 0 for c, d in pairs],
        dtype=int,
    )


def lattice_fraction(problem, grid=10.0, tol=1e-6):
    """Fraction of customer coordinates lying on a ``grid``-spaced lattice."""
    customers = _customers(problem)
    if not customers:
        return 0.0
    xs = np.array([_coords(problem, c)[0] for c in customers])
    ys = np.array([_coords(problem, c)[1] for c in customers])

    def _on_grid(vals):
        rem = np.minimum(vals % grid, grid - (vals % grid))
        return float(np.mean(rem < tol))

    return 0.5 * (_on_grid(xs) + _on_grid(ys))


def nn_index(problem):
    """Clark–Evans-style nearest-neighbour index (observed / CSR expected)."""
    customers = _customers(problem)
    if len(customers) < 2:
        return 1.0
    coords = np.array([_coords(problem, c) for c in customers], dtype=float)
    n = len(coords)
    diffs = coords[:, None, :] - coords[None, :, :]
    dist = np.sqrt(np.sum(diffs * diffs, axis=2))
    np.fill_diagonal(dist, np.inf)
    mean_nn = float(np.mean(np.min(dist, axis=1)))
    xmin, ymin = coords.min(axis=0)
    xmax, ymax = coords.max(axis=0)
    area = max((xmax - xmin) * (ymax - ymin), 1e-6)
    density = n / area
    expected = 0.5 / math.sqrt(density)
    return mean_nn / expected if expected > 0 else 1.0


def _capacity_aware_assignment(problem, pairs, scores):
    """
    Greedy argmax assignment with capacity repair.

    Overloaded depots bump their most marginal customers (lowest score margin
    to the next-best depot) to alternative depots until demand fits.
    """
    customers = _customers(problem)
    depots = _depots(problem)
    max_cap = _max_capacity(problem)

    score_map = {(c, d): float(s) for (c, d), s in zip(pairs, scores)}
    assignment = {}
    for customer in customers:
        best_depot = max(depots, key=lambda d: score_map[(customer, d)])
        assignment[customer] = best_depot

    def depot_demand(depot):
        return sum(
            problem.graph.nodes[c]["demand"]
            for c, d in assignment.items()
            if d == depot
        )

    # Soft capacity target: allow up to ~2 max-capacity vehicles per depot
    # before forcing reassignment (multi-route depots are common).
    soft_limit = 2.5 * max_cap

    changed = True
    guard = 0
    while changed and guard < len(customers) * len(depots):
        changed = False
        guard += 1
        for depot in depots:
            while depot_demand(depot) > soft_limit:
                candidates = [c for c, d in assignment.items() if d == depot]
                if len(candidates) <= 1:
                    break

                def margin(c):
                    others = [d for d in depots if d != depot]
                    if not others:
                        return float("inf")
                    best_other = max(others, key=lambda d: score_map[(c, d)])
                    return score_map[(c, depot)] - score_map[(c, best_other)]

                victim = min(candidates, key=margin)
                others = [d for d in depots if d != depot]
                if not others:
                    break
                reassignment = max(others, key=lambda d: score_map[(victim, d)])
                assignment[victim] = reassignment
                changed = True

    return assignment


def assignment_to_shell(assignment, problem=None, k=None):
    """
    Convert customer→depot assignment into a depot route shell.

    Slots per depot come from ceil(depot_demand / max_capacity). Extra slots
    (when ``k`` exceeds that total) are spread by residual demand pressure.
    """
    if not assignment:
        return []

    counts = defaultdict(int)
    demand_by_depot = defaultdict(float)
    for customer, depot in assignment.items():
        counts[depot] += 1
        if problem is not None:
            demand_by_depot[depot] += float(problem.graph.nodes[customer]["demand"])
        else:
            demand_by_depot[depot] += 1.0

    used = sorted(counts.keys(), key=lambda d: (-counts[d], d))
    if not used:
        return []

    max_cap = _max_capacity(problem) if problem is not None else 1.0
    slots = {}
    for depot in used:
        demand = demand_by_depot[depot]
        slots[depot] = max(1, int(math.ceil(demand / max_cap))) if max_cap > 0 else 1

    base_k = sum(slots.values())
    target_k = base_k if k is None else max(k, len(used))

    # Grow by residual demand pressure (demand per assigned route)
    while sum(slots.values()) < target_k:
        busiest = max(
            used,
            key=lambda d: (
                demand_by_depot[d] / max(slots[d], 1),
                counts[d],
                -d,
            ),
        )
        slots[busiest] += 1

    # Shrink if target is below base (keep at least one slot per used depot)
    while sum(slots.values()) > target_k and sum(slots.values()) > len(used):
        fattest = max(
            used,
            key=lambda d: (slots[d], -demand_by_depot[d] / max(slots[d], 1)),
        )
        if slots[fattest] <= 1:
            break
        slots[fattest] -= 1

    shell = []
    for depot in sorted(used, key=lambda d: (-slots[d], -counts[d], d)):
        shell.extend([depot] * slots[depot])
    return shell[:target_k]


def learned_depot_shells(problem, model, n_variants=3, k_min=None, k_max=None):
    """
    Produce depot shells from a predicted assignment plus k+/-1 variants.

    When ``k_min``/``k_max`` are provided (from the solver's route-count
    estimate), the base shell is reconciled into that range.

    Returns list of depot shells (lists of depot IDs).
    """
    assignment = model.predict_assignment(problem)
    if not assignment:
        return []

    base_shell = assignment_to_shell(assignment, problem=problem)
    if not base_shell:
        return []

    k = len(base_shell)
    if k_min is not None and k_max is not None:
        # Prefer a k inside the estimated range closest to the demand-derived k
        if k < k_min:
            k = k_min
        elif k > k_max:
            k = k_max
        base_shell = assignment_to_shell(assignment, problem=problem, k=k)

    shells = [base_shell]
    for delta in (-1, 1):
        if len(shells) >= n_variants:
            break
        kk = k + delta
        if kk < 1:
            continue
        if k_min is not None and kk < k_min:
            continue
        if k_max is not None and kk > k_max:
            continue
        variant = assignment_to_shell(assignment, problem=problem, k=kk)
        if variant and variant not in shells:
            shells.append(variant)

    unique = []
    seen = set()
    for shell in shells:
        key = tuple(shell)
        if key not in seen:
            seen.add(key)
            unique.append(shell)
    return unique[:n_variants]


class PartitionModel:
    """Thin wrapper around a fitted sklearn classifier + metadata."""

    def __init__(self, classifier, feature_names=None):
        self.classifier = classifier
        self.feature_names = feature_names or list(FEATURE_NAMES)

    def save(self, path):
        import joblib

        os.makedirs(os.path.dirname(os.path.abspath(path)) or ".", exist_ok=True)
        joblib.dump(
            {
                "classifier": self.classifier,
                "feature_names": self.feature_names,
            },
            path,
        )

    @classmethod
    def load(cls, path):
        import joblib

        payload = joblib.load(path)
        if isinstance(payload, dict):
            return cls(payload["classifier"], payload.get("feature_names"))
        return cls(payload)

    def predict_scores(self, problem):
        X, pairs, _ = extract_pair_features(problem)
        if len(pairs) == 0:
            return pairs, np.array([])
        if hasattr(self.classifier, "predict_proba"):
            proba = self.classifier.predict_proba(X)
            # Positive class probability
            if proba.shape[1] == 2:
                scores = proba[:, 1]
            else:
                scores = proba[:, -1]
        else:
            scores = self.classifier.decision_function(X)
        return pairs, scores

    def predict_assignment(self, problem):
        pairs, scores = self.predict_scores(problem)
        if len(pairs) == 0:
            return {}
        return _capacity_aware_assignment(problem, pairs, scores)
