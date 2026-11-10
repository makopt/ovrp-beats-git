#!/usr/bin/env python3
"""Train the customer->depot partition classifier on exact solutions of 01-10.

Labels: for each training instance, the cheapest feasible solution found by
Model 4 or Model 5 (results/exact/<model>/<instance>.json). No labels are taken from
heuristic solutions, so instances 11-24 stay unseen.

Outputs:
    results/learning/partition_model/partition_model.joblib
    results/learning/partition_model/metrics.json      label sources, leave-one-instance-out CV,
                                      feature importances, training size
Run after run_exact.py has finished the training instances.
"""

from __future__ import annotations

import argparse
import os
import sys

import numpy as np

import common as C

sys.path.insert(0, C.TABU_CODE_DIR)
from problem import Problem                                            # noqa: E402
from ml_partition import (                                             # noqa: E402
    PartitionModel, extract_pair_features, labels_from_m5_routes,
    lattice_fraction, nn_index,
)


# The four helpers below are unchanged from train_partition_model.py of the
# original code base (fit, assignment accuracy, leave-one-instance-out CV, full fit).

def _fit_classifier(X, y):
    """Prefer GradientBoosting; fall back to LogisticRegression."""
    try:
        from sklearn.ensemble import GradientBoostingClassifier

        clf = GradientBoostingClassifier(
            n_estimators=100,
            max_depth=3,
            learning_rate=0.1,
            random_state=42,
        )
        clf.fit(X, y)
        return clf, "GradientBoostingClassifier"
    except Exception as exc:
        print(f"GBM fit failed ({exc}); falling back to LogisticRegression")
        from sklearn.linear_model import LogisticRegression

        clf = LogisticRegression(max_iter=1000, random_state=42)
        clf.fit(X, y)
        return clf, "LogisticRegression"


def assignment_accuracy(model, problem, m5_routes):
    """Fraction of customers assigned to the same depot as in the M5 optimum."""
    true_depot = {}
    for route in m5_routes:
        for customer in route["customers"]:
            true_depot[customer] = route["depot"]
    pred = model.predict_assignment(problem)
    if not true_depot:
        return 0.0
    correct = sum(1 for c, d in true_depot.items() if pred.get(c) == d)
    return correct / len(true_depot)


def leave_one_instance_out_cv(dataset):
    """Leave-one-instance-out CV: pair accuracy + assignment accuracy."""
    results = []
    for holdout_idx, holdout in enumerate(dataset):
        train_X = np.vstack([d["X"] for i, d in enumerate(dataset) if i != holdout_idx])
        train_y = np.concatenate([d["y"] for i, d in enumerate(dataset) if i != holdout_idx])
        clf, clf_name = _fit_classifier(train_X, train_y)
        model = PartitionModel(clf, holdout["feature_names"])

        # Pair-level accuracy on holdout
        pred_pairs = clf.predict(holdout["X"])
        pair_acc = float(np.mean(pred_pairs == holdout["y"]))
        assign_acc = assignment_accuracy(model, holdout["problem"], holdout["m5_routes"])

        results.append({
            "holdout": holdout["name"],
            "classifier": clf_name,
            "pair_accuracy": pair_acc,
            "assignment_accuracy": assign_acc,
            "n_pairs": int(len(holdout["y"])),
            "n_customers": int(holdout["problem"].num_customers),
        })
        print(
            f"  LOO {holdout['name']}: pair_acc={pair_acc:.3f}, "
            f"assign_acc={assign_acc:.3f}"
        )
    return results


def train_full_model(dataset):
    X = np.vstack([d["X"] for d in dataset])
    y = np.concatenate([d["y"] for d in dataset])
    clf, clf_name = _fit_classifier(X, y)
    model = PartitionModel(clf, dataset[0]["feature_names"])
    return model, clf_name, int(len(y))


def best_exact_solution(inst):
    """Cheapest feasible exact solution over the available models."""
    best = None
    for model in ("model4", "model5"):
        path = os.path.join(C.EXACT_DIR, model, f"{inst}.json")
        if not os.path.exists(path):
            continue
        rec = C.read_json(path)
        if rec.get("objective") is None or not rec.get("routes"):
            continue
        if best is None or rec["objective"] < best["objective"] - 1e-6:
            best = rec
    return best


def main():
    cfg = C.load_config()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--instances", default=cfg["partition_model"]["training_instances"])
    args = ap.parse_args()
    names = C.parse_list(args.instances, C.INSTANCES)

    dataset, sources = [], {}
    for inst in names:
        rec = best_exact_solution(inst)
        if rec is None:
            raise SystemExit(f"No exact solution for {inst}: run run_exact.py first.")
        problem = Problem(f"{inst}.json", C.name_map().get(inst, "unknown.txt"))
        problem.load_instance(C.instance_path(inst))
        X, pairs, feature_names = extract_pair_features(problem)
        routes = [{"depot": r["depot"], "customers": r["customers"]} for r in rec["routes"]]
        dataset.append({
            "name": inst, "problem": problem, "X": X,
            "y": labels_from_m5_routes(routes, pairs), "pairs": pairs,
            "feature_names": feature_names, "m5_routes": routes,
            "lattice_fraction": lattice_fraction(problem), "nn_index": nn_index(problem),
        })
        sources[inst] = {"model": rec["model"], "status": rec["status"],
                         "objective": rec["objective"], "gap_pct": rec.get("gap_pct")}
        print(f"  {inst}: labels from {rec['model']} ({rec['status']}, {rec['objective']:.3f})")

    print("\nLeave-one-instance-out CV:")
    loo = leave_one_instance_out_cv(dataset)
    model, clf_name, n_pairs = train_full_model(dataset)
    os.makedirs(C.MODEL_DIR, exist_ok=True)
    model_path = os.path.join(C.MODEL_DIR, "partition_model.joblib")
    model.save(model_path)

    importances = getattr(model.classifier, "feature_importances_", None)
    metrics = {
        "created_utc": C.utc_now(),
        "classifier": clf_name,
        "training_instances": names,
        "label_sources": sources,
        "self_imitation_labels": False,
        "n_training_pairs": n_pairs,
        "feature_names": model.feature_names,
        "feature_importances": (
            {f: round(float(v), 6) for f, v in zip(model.feature_names, importances)}
            if importances is not None else None
        ),
        "loo_cv": loo,
        "mean_loo_pair_accuracy": float(np.mean([r["pair_accuracy"] for r in loo])),
        "mean_loo_assignment_accuracy": float(np.mean([r["assignment_accuracy"] for r in loo])),
        "geometry": {d["name"]: {"lattice_fraction": d["lattice_fraction"], "nn_index": d["nn_index"]}
                     for d in dataset},
    }
    C.write_json_atomic(os.path.join(C.MODEL_DIR, "metrics.json"), metrics)
    print(f"\nSaved {model_path}")
    print(f"Mean LOO assignment accuracy: {metrics['mean_loo_assignment_accuracy']:.3f}")


if __name__ == "__main__":
    main()
