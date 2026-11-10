#!/usr/bin/env python3
"""Run Tabu Search variants (BEATS included) on the new instances.

The variants are those of config/variants.json. Each run goes through
run_benchmark.run_variant_job, so the solver, its parameters and the record format are those of
the runs on the benchmark. The faster evaluation of insertion positions (src/tabu_search/fast_eval.py)
is always used. It returns the same positions as the original evaluation.

Sets (instances/<set>/): tuning, held_out, development, fresh_a, fresh_b.
Output: results/runs/new_instances/<variant>/<instance>/seed_<s>.json

Examples (from any directory):
    python3 scripts/run_new_instances.py --set fresh_b --variants BEATS --seeds 42,43,44,45,46,47,48,49,50,51
    python3 scripts/run_new_instances.py --set tuning --variants G-none,A-knn-8 --dry-run
"""

from __future__ import annotations

import os
import sys

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
             "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_var] = "1"
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import argparse            # noqa: E402
import time                # noqa: E402
from concurrent.futures import ProcessPoolExecutor, as_completed   # noqa: E402

import common as C         # noqa: E402
import run_benchmark as RB  # noqa: E402

OUT_DIR = C.NEW_RUNS_DIR


def instance_sets():
    return C.instance_sets()


def main():
    ocfg = C.read_json(C.VARIANTS_PATH)
    cfg = C.load_config()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--set", default="fresh_b", choices=C.NEW_SETS)
    ap.add_argument("--variants", default="BEATS")
    ap.add_argument("--seeds", default="42,43,44,45,46")
    ap.add_argument("--workers", type=int, default=int(cfg["tabu"]["workers"]))
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    variants = ocfg["variants"]
    names = args.variants.split(",")
    for v in names:
        sp = variants[v]
        if sp.get("candidates") not in (None, "knn") or sp.get("removal") or sp.get("shell") or sp.get("route_floor"):
            sys.exit(f"{v} needs a reference solution")
    insts = instance_sets()[args.set]
    seeds = [int(s) for s in args.seeds.split(",")]
    base_params = C.read_json(C.TABU_PARAMS_PATH)
    settings = {"label": None, "instances": "new", "elastic_vehicle_moves": True, "init_strategy": "auto"}
    jobs = []
    for name in names:
        for inst in insts:
            for seed in seeds:
                out = os.path.join(OUT_DIR, name, inst, f"seed_{seed}.json")
                if os.path.exists(out):
                    continue
                jobs.append({"config": name, "fast": True, "instance": inst, "seed": seed, "out": out,
                             "settings": dict(settings, label=variants[name]["label"], **variants[name].get("settings", {})),
                             "base_params": dict(base_params, **variants[name].get("params", {})),
                             "model_path": os.path.join(C.MODEL_DIR, "partition_model.joblib"),
                             "guidance": variants[name], "rho": float(variants[name].get("rho", ocfg["rho"])),
                             "knn_k": int(variants[name].get("knn_k", ocfg["knn_k"])),
                             "reference": [],
                             "expected": C.n_customers(inst) ** 2})
    jobs.sort(key=lambda j: -j["expected"])
    print(f"{args.set}: {len(insts)} instances, {len(jobs)} runs", flush=True)
    if args.dry_run or not jobs:
        print(insts)
        return
    t0, done = time.time(), 0
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(RB.run_variant_job, j): j for j in jobs}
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
