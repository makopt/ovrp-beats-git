#!/usr/bin/env python3
"""Offline evaluation of the customer-to-depot partition model.

No search is run. Everything is computed from the instances, the exact
solutions of 01-10 (training labels) and the best known solutions of 11-24.

    1. Leave-one-instance-out (LOO) on 01-10 for gradient boosting (the shipped
       settings), logistic regression, random forest and the nearest-depot rule:
       customer assignment accuracy after the capacity-aware assignment of
       ml_partition.py, accuracy of the plain argmax, and pair-level ROC AUC.
    2. Feature-group ablation of gradient boosting (LOO, one group removed).
    3. Permutation importance of each feature (LOO folds, ROC AUC).
    4. Learning curve: LOO accuracy when the model is trained on k of the nine
       other instances (20 random subsets per k).
    5. Transfer to 11-24: accuracy of each partition with respect to the best
       known solution, and agreement of the final TS-ML solutions with the
       predicted partition.

Output: results/learning/partition_analysis/partition_analysis.json
"""

from __future__ import annotations

import glob
import os
import random
import sys

import numpy as np

import common as C
import partition_variants as PV

sys.path.insert(0, C.TABU_CODE_DIR)
import train_partition as TP                                            # noqa: E402
from ml_partition import (FEATURE_NAMES, PartitionModel, _capacity_aware_assignment,  # noqa: E402
                          extract_pair_features, labels_from_m5_routes)
from problem import Problem                                             # noqa: E402

OUT_DIR = C.PARTITION_ANALYSIS_DIR
GROUPS = {
    "Distance": ["dist_to_depot", "depot_rank", "dist_nearest_depot", "dist_second_nearest_depot"],
    "Demand": ["demand", "demand_over_mean_cap", "local_demand_density"],
    "Position": ["norm_x", "norm_y", "dist_to_centroid"],
    "Instance": ["lattice_fraction", "nn_index", "log_n_customers"],
}


def make(name):
    if name == "gradient_boosting":
        from sklearn.ensemble import GradientBoostingClassifier
        return GradientBoostingClassifier(n_estimators=100, max_depth=3, learning_rate=0.1,
                                          random_state=42)
    if name == "logistic_regression":
        from sklearn.linear_model import LogisticRegression
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler
        return make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, random_state=42))
    if name == "random_forest":
        from sklearn.ensemble import RandomForestClassifier
        return RandomForestClassifier(n_estimators=300, min_samples_leaf=2, random_state=42)
    raise ValueError(name)


def load_problem(inst):
    p = Problem(f"{inst}.json", C.name_map().get(inst, "unknown.txt"))
    p.load_instance(C.instance_path(inst))
    return p


def dataset_small():
    data = []
    for inst in C.SMALL:
        rec = TP.best_exact_solution(inst)
        p = load_problem(inst)
        X, pairs, _ = extract_pair_features(p)
        routes = [{"depot": r["depot"], "customers": r["customers"]} for r in rec["routes"]]
        truth = {int(c): int(r["depot"]) for r in routes for c in r["customers"]}
        data.append({"name": inst, "problem": p, "X": X, "pairs": pairs,
                     "y": labels_from_m5_routes(routes, pairs), "truth": truth})
    return data


def scores_of(clf, X):
    return clf.predict_proba(X)[:, 1]


def assignment_scores(problem, pairs, scores, truth):
    """Accuracy of the capacity-aware assignment and of the plain argmax."""
    cap = _capacity_aware_assignment(problem, pairs, scores)
    best = {}
    for (c, d), s in zip(pairs, scores):
        if c not in best or s > best[c][1]:
            best[c] = (d, s)
    argmax = {c: d for c, (d, _) in best.items()}
    return PV.accuracy(cap, truth), PV.accuracy(argmax, truth)


def auc(y, s):
    from sklearn.metrics import roc_auc_score
    return float(roc_auc_score(y, s)) if len(set(y)) > 1 else None


def loo(data, name, cols=None):
    cols = list(range(len(FEATURE_NAMES))) if cols is None else cols
    rows = []
    for k, hold in enumerate(data):
        X = np.vstack([d["X"][:, cols] for i, d in enumerate(data) if i != k])
        y = np.concatenate([d["y"] for i, d in enumerate(data) if i != k])
        clf = make(name).fit(X, y)
        s = scores_of(clf, hold["X"][:, cols])
        acc, acc_arg = assignment_scores(hold["problem"], hold["pairs"], s, hold["truth"])
        rows.append({"holdout": hold["name"], "accuracy": acc, "argmax_accuracy": acc_arg,
                     "auc": auc(hold["y"], s)})
    return rows


def nearest_rows(data):
    rows = []
    for d in data:
        near = PV.nearest_assignment(d["problem"])
        rows.append({"holdout": d["name"], "accuracy": PV.accuracy(near, d["truth"]),
                     "argmax_accuracy": PV.accuracy(near, d["truth"]),
                     "auc": auc(d["y"], -d["X"][:, FEATURE_NAMES.index("depot_rank")])})
    return rows


def summary(rows):
    out = {}
    for key in ("accuracy", "argmax_accuracy", "auc"):
        vals = [r[key] for r in rows if r[key] is not None]
        out[key] = float(np.mean(vals)) if vals else None
    return out


def permutation_importance(data, n_repeats=10):
    from sklearn.metrics import roc_auc_score
    rng = np.random.default_rng(42)
    drops = {f: [] for f in FEATURE_NAMES}
    for k, hold in enumerate(data):
        X = np.vstack([d["X"] for i, d in enumerate(data) if i != k])
        y = np.concatenate([d["y"] for i, d in enumerate(data) if i != k])
        clf = make("gradient_boosting").fit(X, y)
        base = roc_auc_score(hold["y"], scores_of(clf, hold["X"]))
        for j, f in enumerate(FEATURE_NAMES):
            vals = []
            for _ in range(n_repeats):
                Xp = hold["X"].copy()
                # Permute among the customers of the held-out instance; instance-level
                # features are constant there, so their importance is zero by design.
                Xp[:, j] = rng.permutation(Xp[:, j])
                vals.append(base - roc_auc_score(hold["y"], scores_of(clf, Xp)))
            drops[f].append(float(np.mean(vals)))
    return {f: {"mean": float(np.mean(v)), "std": float(np.std(v))} for f, v in drops.items()}


def learning_curve(data, repeats=20):
    rnd = random.Random(42)
    curve = {}
    for k in range(1, len(data)):
        accs = []
        for hi, hold in enumerate(data):
            others = [i for i in range(len(data)) if i != hi]
            for _ in range(repeats):
                sub = rnd.sample(others, k)
                X = np.vstack([data[i]["X"] for i in sub])
                y = np.concatenate([data[i]["y"] for i in sub])
                if len(set(y)) < 2:
                    continue
                clf = make("gradient_boosting").fit(X, y)
                acc, _ = assignment_scores(hold["problem"], hold["pairs"],
                                           scores_of(clf, hold["X"]), hold["truth"])
                accs.append(acc)
        curve[k] = {"mean": float(np.mean(accs)), "std": float(np.std(accs)), "n": len(accs)}
    return curve


def transfer(data):
    X = np.vstack([d["X"] for d in data])
    y = np.concatenate([d["y"] for d in data])
    models = {name: make(name).fit(X, y)
              for name in ("gradient_boosting", "logistic_regression", "random_forest")}
    shipped = PartitionModel.load(os.path.join(C.MODEL_DIR, "partition_model.joblib"))
    best = PV.best_known_assignments()
    out = {}
    for inst in C.LARGE:
        p = load_problem(inst)
        truth = best[inst]["assignment"]
        Xl, pairs, _ = extract_pair_features(p)
        row = {"n": p.num_customers, "m": len(p.depots), "best_known_source": best[inst]["source"],
               "shipped": PV.accuracy(shipped.predict_assignment(p), truth),
               "nearest": PV.accuracy(PV.nearest_assignment(p), truth)}
        for name, clf in models.items():
            row[name] = assignment_scores(p, pairs, scores_of(clf, Xl), truth)[0]
        # How far the search moves from the predicted partition, and how close
        # its final solutions are to the best known partition.
        pred = shipped.predict_assignment(p)
        agree_pred, agree_best = [], []
        for f in sorted(glob.glob(os.path.join(C.TABU_DIR, "TS-ML", inst, "seed_*.json"))):
            rec = C.read_json(f)
            fin = {int(c): int(r["depot"]) for r in rec["routes"] for c in r["customers"]}
            agree_pred.append(PV.accuracy(fin, pred))
            agree_best.append(PV.accuracy(fin, truth))
        row["final_vs_predicted"] = float(np.mean(agree_pred))
        row["final_vs_best_known"] = float(np.mean(agree_best))
        out[inst] = row
    return out


def main():
    data = dataset_small()
    res = {"loo": {}, "loo_summary": {}}
    for name in ("gradient_boosting", "logistic_regression", "random_forest"):
        res["loo"][name] = loo(data, name)
        res["loo_summary"][name] = summary(res["loo"][name])
    res["loo"]["nearest_depot"] = nearest_rows(data)
    res["loo_summary"]["nearest_depot"] = summary(res["loo"]["nearest_depot"])
    print("LOO:", {k: round(v["accuracy"], 3) for k, v in res["loo_summary"].items()})

    res["group_ablation"] = {}
    for g, feats in GROUPS.items():
        cols = [i for i, f in enumerate(FEATURE_NAMES) if f not in feats]
        res["group_ablation"][f"without {g}"] = summary(loo(data, "gradient_boosting", cols))
    for g, feats in GROUPS.items():
        cols = [FEATURE_NAMES.index(f) for f in feats]
        res["group_ablation"][f"only {g}"] = summary(loo(data, "gradient_boosting", cols))
    print("groups:", {k: round(v["accuracy"], 3) for k, v in res["group_ablation"].items()})

    res["permutation_importance"] = permutation_importance(data)
    res["impurity_importance"] = C.read_json(os.path.join(C.MODEL_DIR, "metrics.json"))["feature_importances"]
    res["learning_curve"] = learning_curve(data)
    print("learning curve:", {k: round(v["mean"], 3) for k, v in res["learning_curve"].items()})
    res["transfer"] = transfer(data)
    for inst, r in res["transfer"].items():
        print(inst, {k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()})
    res["feature_groups"] = GROUPS
    os.makedirs(OUT_DIR, exist_ok=True)
    C.write_json_atomic(os.path.join(OUT_DIR, "partition_analysis.json"), res)
    print("written", os.path.relpath(os.path.join(OUT_DIR, "partition_analysis.json"), C.REPO_ROOT))


if __name__ == "__main__":
    main()
