#!/usr/bin/env python3
"""Run BEATS and the other Tabu Search variants of config/variants.json on instances 01-24.

Every run goes through run_ts_ml.run_job, so the solver, its parameters and the record format
are those of TS-ML. The options of the variant (candidate lists, bandit, set partitioning,
learned openings, ...) are attached by src/tabu_search/guided_search.py after the search is
created. Output: results/runs/benchmark/<variant>/<instance>/seed_<s>.json, with a
"variant_info" block that records the options of the variant and their counters (bandit choices
and rewards, set-partitioning statistics).

Some options of guided_search.py take a known solution of the instance as guidance. They were
explored during the study and are not part of the paper. If such an option is used, the
cheapest solution of Model 4 and of results/runs/ts_ml_study is taken as that solution.

Examples (from any directory):
    python3 scripts/run_benchmark.py --variants BEATS --instances 21-nC100-nD4 --seeds 42
    python3 scripts/run_benchmark.py --variants BEATS,BEATS-noSP --instances all
    python3 scripts/run_benchmark.py --dry-run
"""

from __future__ import annotations

import os
import sys

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
             "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_var] = "1"
os.environ.setdefault("MPLBACKEND", "Agg")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import argparse            # noqa: E402
import glob                # noqa: E402
import subprocess          # noqa: E402
import sys                 # noqa: E402
import time                # noqa: E402
import zlib                # noqa: E402
from concurrent.futures import ProcessPoolExecutor, as_completed   # noqa: E402

import common as C         # noqa: E402
import run_ts_ml as RT     # noqa: E402

OUT_DIR = C.BENCHMARK_RUNS_DIR


def reference_solutions():
    """Cheapest known solution of each large instance, with its routes."""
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
        if not cands:          # no exact or Tabu solution yet (fresh copy of the repository)
            continue
        cost, src, routes = min(cands, key=lambda t: t[0])
        best[inst] = {"cost": cost, "source": src,
                      "routes": [{"depot": int(r["depot"]), "vehicle_type": int(r["vehicle_type"]),
                                  "customers": [int(c) for c in r["customers"]]} for r in routes]}
    return best


def build_guidance(spec, problem, inst, reference, seed, rho, knn_k):
    import guided_search as G
    customers = sorted(n for n in problem.graph.nodes if problem.graph.nodes[n]["type"] == "customer")
    noise = float(spec.get("noise", 0.0))
    # The noisy reference depends on the instance and the seed, not on the variant,
    # so that A and B variants with the same noise use the same perturbed routes.
    ref = G.perturb_routes(reference, noise, seed * 1000 + zlib.crc32(inst.encode()) % 1000)
    co = G.co_route_sets(ref)
    cands = None
    if spec.get("candidates") == "knn":
        cands = G.knn_candidates(problem, customers, knn_k)
    elif spec.get("candidates") == "oracle":
        cands = G.oracle_candidates(co, problem)
    elif spec.get("candidates") == "oracle_fill":
        cands = G.oracle_fill_candidates(co, problem, customers, knn_k)
    shell = [(r["depot"], r["vehicle_type"]) for r in reference] if spec.get("shell") == "oracle" else None
    floor = len(reference) if spec.get("route_floor") == "oracle" else None
    return G.Guidance(candidates=cands, rho=rho, removal=spec.get("removal"),
                      reference=co if spec.get("removal") == "oracle" else None, shell=shell,
                      force_shell=bool(spec.get("force_shell")), route_floor=floor,
                      learned_types=bool(spec.get("learned_types")), both_openings=bool(spec.get("both_openings")),
                      sp_recombine=bool(spec.get("sp_recombine")), sp_time=float(spec.get("sp_time", 30.0)),
                      div_bandit=spec.get("div_bandit"), ucb_c=float(spec.get("ucb_c", 0.5)))


def run_variant_job(job):
    """One run: wrap create_tabu_search to attach the options of the variant, then run_ts_ml.run_job."""
    sys.path.insert(0, C.TABU_CODE_DIR)
    import guided_search as G
    import tabu_improved as TI
    if job.get("fast"):
        import fast_eval
        fast_eval.install()

    holder = {}
    original_create = TI.create_tabu_search

    def create_guided(problem, params, run_id=0):
        ts = original_create(problem, params, run_id=run_id)
        if job["guidance"].get("adaptive"):
            ts.adaptive_operators = True      # online ALNS-style weights, default settings of the code
        g = build_guidance(job["guidance"], problem, job["instance"], job["reference"], job["seed"],
                           job["rho"], job["knn_k"])
        holder["guidance"] = g
        return G.GuidedTabuSearch.attach(ts, g)

    # Partition oracle: the learned openings use the depot of each customer in the reference
    # solution in place of the classifier (as the sensitivity study, partition_variants.py).
    import ml_partition
    original_load = ml_partition.PartitionModel.__dict__["load"]
    if job["guidance"].get("partition") == "oracle":
        import partition_variants as PV
        target = {int(c): int(r["depot"]) for r in job["reference"] for c in r["customers"]}
        variant = PV.ScoreVariant(target)
        ml_partition.PartitionModel.load = classmethod(lambda cls, path: variant)

    # A worker process runs several jobs, so the factory is restored after every run.
    TI.create_tabu_search = create_guided
    try:
        result = RT.run_job(job)
    finally:
        TI.create_tabu_search = original_create
        ml_partition.PartitionModel.load = original_load

    g = holder["guidance"]
    rec = C.read_json(job["out"])
    rec["variant_info"] = {"variant": job["guidance"], "rho": job["rho"], "knn_k": job["knn_k"],
                     "guidance_stats": g.stats,
                     "mean_candidates": (round(sum(len(v) for v in g.candidates.values())
                                               / len(g.candidates), 3) if g.candidates else None)}
    C.write_json_atomic(job["out"], rec)
    return result


def main():
    ocfg = C.read_json(C.VARIANTS_PATH)
    cfg = C.load_config()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--variants", default="all")
    ap.add_argument("--instances", default="all", help="comma list, all, small (01-10) or large (11-24)")
    ap.add_argument("--seeds", default=",".join(map(str, cfg["tabu"]["seeds"])))
    ap.add_argument("--workers", type=int, default=int(cfg["tabu"]["workers"]))
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--slow", action="store_true", help="do not install src/tabu_search/fast_eval.py (same results, more time)")
    ap.add_argument("--tag", default="", help="suffix of the output folder of each variant")
    args = ap.parse_args()

    variants = ocfg["variants"]
    names = C.parse_list(args.variants, list(variants))
    insts = C.parse_list(args.instances, C.INSTANCES)
    def needs_reference(sp):
        return (sp.get("candidates") not in (None, "knn") or sp.get("removal") or sp.get("shell")
                or sp.get("route_floor") or sp.get("partition"))
    if any(i not in C.LARGE for i in insts) and any(needs_reference(variants[n]) for n in names):
        sys.exit("Variants guided by a known solution are defined on instances 11-24 only.")
    seeds = [int(s) for s in args.seeds.split(",")]
    base_params = C.read_json(C.TABU_PARAMS_PATH)
    shipped = os.path.join(C.MODEL_DIR, "partition_model.joblib")
    ref = reference_solutions() if any(needs_reference(variants[n]) for n in names) else {}
    settings = {"label": None, "instances": "large", "elastic_vehicle_moves": True, "init_strategy": "auto"}

    jobs = []
    for name in names:
        for inst in insts:
            for seed in seeds:
                out = os.path.join(OUT_DIR, name + args.tag, inst, f"seed_{seed}.json")
                if os.path.exists(out) and not args.force:
                    continue
                jobs.append({"config": name + args.tag, "fast": not args.slow, "instance": inst, "seed": seed, "out": out,
                             "settings": dict(settings, label=variants[name]["label"], **variants[name].get("settings", {})),
                             "base_params": dict(base_params, **variants[name].get("params", {})), "model_path": shipped,
                             "guidance": variants[name], "rho": float(variants[name].get("rho", ocfg["rho"])),
                             "knn_k": int(variants[name].get("knn_k", ocfg["knn_k"])),
                             "reference": ref.get(inst, {}).get("routes", []),
                             "expected": RT.PREVIOUS_MEAN_S.get(inst, 60.0)})
    jobs.sort(key=lambda j: -j["expected"])
    work = sum(j["expected"] for j in jobs)
    print(f"{len(jobs)} runs, about {work/3600:.1f} CPU-h -> {work/3600/max(args.workers,1):.1f} h "
          f"with {args.workers} workers")
    for inst in insts:
        if inst in ref:
            print(f"  reference {inst}: {ref[inst]['cost']:.3f} ({ref[inst]['source']})")
    if args.dry_run or not jobs:
        return

    os.makedirs(OUT_DIR, exist_ok=True)
    if ref:
        C.write_json_atomic(os.path.join(OUT_DIR, "reference_solutions.json"), ref)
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
