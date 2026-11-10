#!/usr/bin/env python3
"""Sensitivity of the Tabu Search to the depot partition of the learned openings.

Runs the variants of config/sensitivity.json on instances 11-24 with the
seeds of the final study, through run_ts_ml.run_job, so the solver, its
parameters and the recorded data are those of the final study. A variant
changes only one of the following:
    partition   the classifier of the learned openings (another model file),
                the nearest-depot rule, or the best known partition with a
                fraction of the customers moved at random (partition_variants.py)
    penalties   the two soft depot-mismatch penalties of the learned openings
    elastic     elastic moves on or off
Results are written to results/runs/sensitivity/<variant>/<instance>/seed_<s>.json
with, in addition, the accuracy of the partition used with respect to the best
known solution. The TS-ML study in results/runs/ts_ml_study is only read.

Usage (from any directory):
    python3 scripts/run_sensitivity.py --train-only      # fit the alternative classifiers
    python3 scripts/run_sensitivity.py                   # all variants
    python3 scripts/run_sensitivity.py --variants S-nearest --dry-run
"""

from __future__ import annotations

import os

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
             "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_var] = "1"
os.environ.setdefault("MPLBACKEND", "Agg")

import argparse            # noqa: E402
import sys                 # noqa: E402
import time                # noqa: E402
from concurrent.futures import ProcessPoolExecutor, as_completed   # noqa: E402

import common as C         # noqa: E402
import partition_variants as PV   # noqa: E402
import run_ts_ml as RT     # noqa: E402

SENS_DIR = C.SENSITIVITY_RUNS_DIR
SENS_TABU_DIR = C.SENSITIVITY_RUNS_DIR
SENS_MODEL_DIR = C.SENSITIVITY_MODELS_DIR
SENS_CONFIG_PATH = os.path.join(C.CONFIG_DIR, "sensitivity.json")


def classifier(name):
    """The alternative classifiers, fitted on the same pairs as the shipped model."""
    if name == "logistic_regression":
        from sklearn.linear_model import LogisticRegression
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler
        return make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, random_state=42))
    if name == "random_forest":
        from sklearn.ensemble import RandomForestClassifier
        return RandomForestClassifier(n_estimators=300, min_samples_leaf=2, random_state=42)
    raise ValueError(name)


def train_models(names):
    """Fit each classifier on the exact solutions of 01-10 (as train_partition.py)."""
    import numpy as np
    sys.path.insert(0, C.TABU_CODE_DIR)
    import train_partition as TP
    from ml_partition import PartitionModel, extract_pair_features, labels_from_m5_routes
    from problem import Problem

    Xs, ys = [], []
    for inst in C.SMALL:
        rec = TP.best_exact_solution(inst)
        problem = Problem(f"{inst}.json", C.name_map().get(inst, "unknown.txt"))
        problem.load_instance(C.instance_path(inst))
        X, pairs, _ = extract_pair_features(problem)
        routes = [{"depot": r["depot"], "customers": r["customers"]} for r in rec["routes"]]
        Xs.append(X)
        ys.append(labels_from_m5_routes(routes, pairs))
    X, y = np.vstack(Xs), np.concatenate(ys)
    os.makedirs(SENS_MODEL_DIR, exist_ok=True)
    for name in names:
        path = os.path.join(SENS_MODEL_DIR, f"{name}.joblib")
        clf = classifier(name)
        clf.fit(X, y)
        PartitionModel(clf).save(path)
        print(f"  trained {name} on {len(y)} pairs -> {os.path.relpath(path, C.REPO_ROOT)}")


class LazyVariant:
    """Builds the target partition of a variant on first use, for one problem."""

    def __init__(self, spec, oracle, seed):
        self.spec, self.oracle, self.seed, self._inner = spec, oracle, seed, None

    def _get(self, problem):
        if self._inner is None:
            src = self.spec["source"]
            if src == "nearest":
                target = PV.nearest_assignment(problem)
            elif src == "oracle":
                target = PV.noisy_assignment(problem, self.oracle,
                                             float(self.spec.get("noise", 0.0)), self.seed)
            else:
                raise ValueError(src)
            self._inner = PV.ScoreVariant(target)
        return self._inner

    def predict_scores(self, problem):
        return self._get(problem).predict_scores(problem)

    def predict_assignment(self, problem):
        return self._get(problem).predict_assignment(problem)


def run_variant_job(job):
    """One run: patch the partition model if needed, then run_ts_ml.run_job."""
    sys.path.insert(0, C.TABU_CODE_DIR)
    import ml_partition
    from problem import Problem

    spec = job["partition"]
    oracle = {int(c): d for c, d in job["oracle"].items()}
    variant = None
    # A worker process runs several jobs, so the original loader is restored
    # after every run.
    original_load = ml_partition.PartitionModel.__dict__["load"]
    try:
        if spec["source"] in ("nearest", "oracle"):
            variant = LazyVariant(spec, oracle, job["seed"])
            ml_partition.PartitionModel.load = classmethod(lambda cls, path: variant)
        result = RT.run_job(job)
    finally:
        ml_partition.PartitionModel.load = original_load

    # Accuracy of the partition used, with respect to the best known solution.
    problem = Problem(f"{job['instance']}.json", C.name_map().get(job["instance"], "unknown.txt"))
    problem.load_instance(C.instance_path(job["instance"]))
    model = variant if variant is not None else ml_partition.PartitionModel.load(job["model_path"])
    used = model.predict_assignment(problem)
    rec = C.read_json(job["out"])
    rec["variant"] = {"partition": spec, "penalties": job["penalties"],
                      "partition_accuracy_vs_best_known": round(PV.accuracy(used, oracle), 6),
                      "best_known_cost": job["best_known_cost"]}
    C.write_json_atomic(job["out"], rec)
    return result


def main():
    scfg = C.read_json(SENS_CONFIG_PATH)
    cfg = C.load_config()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--variants", default="all")
    ap.add_argument("--instances", default="large")
    ap.add_argument("--seeds", default=",".join(map(str, cfg["tabu"]["seeds"])))
    ap.add_argument("--workers", type=int, default=int(cfg["tabu"]["workers"]))
    ap.add_argument("--train-only", action="store_true")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    variants = scfg["variants"]
    names = C.parse_list(args.variants, list(variants))
    needed = sorted({variants[n]["partition"]["classifier"] for n in names
                     if variants[n]["partition"]["source"] == "model"
                     and variants[n]["partition"].get("classifier")})
    missing = [m for m in needed if not os.path.exists(os.path.join(SENS_MODEL_DIR, f"{m}.joblib"))]
    if missing or args.train_only:
        train_models(needed if args.train_only else missing)
    if args.train_only:
        return

    base_params = C.read_json(C.TABU_PARAMS_PATH)
    shipped = os.path.join(C.MODEL_DIR, "partition_model.joblib")
    best = PV.best_known_assignments()
    insts = C.parse_list(args.instances, C.INSTANCES)
    seeds = [int(s) for s in args.seeds.split(",")]

    jobs = []
    for name in names:
        v = variants[name]
        part = v["partition"]
        model_path = (os.path.join(SENS_MODEL_DIR, f"{part['classifier']}.joblib")
                      if part["source"] == "model" and part.get("classifier") else shipped)
        params = dict(base_params)
        pen = v.get("penalties", {})
        params.update({k: float(x) for k, x in pen.items()})
        settings = {"label": v["label"], "instances": "large",
                    "elastic_vehicle_moves": bool(v.get("elastic_vehicle_moves", True)),
                    "init_strategy": "auto"}
        for inst in insts:
            for seed in seeds:
                out = os.path.join(SENS_TABU_DIR, name, inst, f"seed_{seed}.json")
                if os.path.exists(out) and not args.force:
                    continue
                jobs.append({"config": name, "instance": inst, "seed": seed, "out": out,
                             "settings": settings, "base_params": params, "model_path": model_path,
                             "partition": part, "penalties": pen,
                             "oracle": {str(c): d for c, d in best[inst]["assignment"].items()},
                             "best_known_cost": best[inst]["cost"],
                             "expected": RT.PREVIOUS_MEAN_S.get(inst, 60.0)})
    jobs.sort(key=lambda j: -j["expected"])
    work = sum(j["expected"] for j in jobs)
    print(f"{len(jobs)} runs, about {work/3600:.1f} CPU-h -> {work/3600/max(args.workers,1):.1f} h "
          f"with {args.workers} workers")
    if args.dry_run or not jobs:
        return

    os.makedirs(SENS_TABU_DIR, exist_ok=True)
    C.write_json_atomic(os.path.join(SENS_DIR, "best_known_partitions.json"),
                        {i: {"cost": b["cost"], "source": b["source"]} for i, b in best.items()})
    t0, done = time.time(), 0
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(run_variant_job, j): j for j in jobs}
        for fut in as_completed(futures):
            j = futures[fut]
            done += 1
            try:
                r = fut.result()
                msg = f"cost={r['cost']:.3f} wall={r['wall']:.1f}s"
            except Exception as exc:
                msg = f"FAILED: {exc!r}"
            print(f"[{done}/{len(jobs)} {(time.time()-t0)/60:.1f} min] {j['config']} "
                  f"{j['instance']} seed {j['seed']}: {msg}", flush=True)


if __name__ == "__main__":
    main()
