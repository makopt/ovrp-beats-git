"""Alternative depot partitions for the sensitivity study of the learned openings.

Each variant exposes the two methods the solver calls on a partition model,
``predict_scores(problem)`` and ``predict_assignment(problem)``, so it can
replace the trained classifier without any change to the solver. Scores go
through the same capacity-aware assignment as the classifier scores.

    nearest        score 1 for the nearest depot of each customer, 0 otherwise
    oracle         score 1 for the depot of the customer in the best known solution
    oracle+noise   the oracle partition with a fraction of the customers moved,
                   each to a depot drawn at random among its other depots
"""

from __future__ import annotations

import random

import numpy as np

import common as C


def _customers(problem):
    return [n for n in problem.graph.nodes if problem.graph.nodes[n]["type"] == "customer"]


class ScoreVariant:
    """Partition given by a fixed customer -> depot map."""

    def __init__(self, target):
        self.target = {int(c): int(d) for c, d in target.items()}

    def predict_scores(self, problem):
        pairs, scores = [], []
        for c in _customers(problem):
            for d in problem.depots:
                pairs.append((c, d))
                scores.append(1.0 if self.target.get(c) == d else 0.0)
        return pairs, np.asarray(scores)

    def predict_assignment(self, problem):
        from ml_partition import _capacity_aware_assignment
        pairs, scores = self.predict_scores(problem)
        return _capacity_aware_assignment(problem, pairs, scores)


def nearest_assignment(problem):
    return {c: min(problem.depots, key=lambda d: problem.euclidean_distance(c, d))
            for c in _customers(problem)}


def noisy_assignment(problem, base, fraction, seed):
    """Move round(fraction * n) customers of ``base`` to a random other depot."""
    rng = random.Random(seed)
    customers = sorted(base)
    moved = rng.sample(customers, int(round(fraction * len(customers))))
    out = dict(base)
    for c in moved:
        others = [d for d in problem.depots if d != base[c]]
        if others:
            out[c] = rng.choice(others)
    return out


def best_known_assignments():
    """Customer -> depot map of the best known solution of each large instance.

    Candidates are the Model 4 incumbents and every run of the four
    configurations of the TS-ML study (results/exact, results/runs/ts_ml_study).
    """
    import glob
    import os
    best = {}
    for inst in C.LARGE:
        cands = []
        path = os.path.join(C.EXACT_DIR, "model4", f"{inst}.json")
        if os.path.exists(path):
            rec = C.read_json(path)
            if rec.get("objective") is not None and rec.get("routes"):
                cands.append((rec["objective"], "model4", rec["routes"]))
        for f in glob.glob(os.path.join(C.TABU_DIR, "*", inst, "seed_*.json")):
            rec = C.read_json(f)
            cands.append((rec["cost"], rec["configuration"], rec["routes"]))
        cost, src, routes = min(cands, key=lambda t: t[0])
        best[inst] = {"cost": cost, "source": src,
                      "assignment": {int(c): int(r["depot"]) for r in routes for c in r["customers"]}}
    return best


def accuracy(assignment, reference):
    keys = list(reference)
    return sum(1 for c in keys if assignment.get(c) == reference[c]) / len(keys)
