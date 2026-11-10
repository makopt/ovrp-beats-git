#!/usr/bin/env python3
"""Run the Tabu Search configurations of the final study.

One job = (configuration, instance, seed). Jobs run in parallel, one
single-threaded process each, longest first. Every finished run is written to
    results/runs/ts_ml_study/<configuration>/<instance>/seed_<seed>.json
with the final solution, CPU and wall time, the openings tried, per-opening
convergence by iteration and by elapsed time, and search statistics.
The solver itself is not modified; its internal steps are only observed.

Usage (from any directory):
    python3 scripts/run_ts_ml.py                          # everything in config/experiments.json
    python3 scripts/run_ts_ml.py --configs TS-ML --instances 11-nC50-nD4 --seeds 42,43
    python3 scripts/run_ts_ml.py --dry-run
Finished runs are skipped; use --force to redo them.
"""

from __future__ import annotations

import os

# One thread per worker: set before numpy/scikit-learn are imported anywhere.
for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
             "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_var] = "1"
os.environ.setdefault("MPLBACKEND", "Agg")

import argparse            # noqa: E402
import contextlib          # noqa: E402
import io                  # noqa: E402
import json                # noqa: E402
import sys                 # noqa: E402
import time                # noqa: E402
from concurrent.futures import ProcessPoolExecutor, as_completed   # noqa: E402

import common as C         # noqa: E402

# Mean run time (s) per instance in the previous 10-run campaign; used only to
# schedule the longest jobs first and to print an estimate.
PREVIOUS_MEAN_S = {
    "01-nC10-nD2": 3.1, "02-nC10-nD2": 2.8, "03-nC15-nD2": 5.2, "04-nC15-nD2": 5.3,
    "05-nC20-nD3": 6.5, "06-nC20-nD3": 8.7, "07-nC25-nD3": 14.5, "08-nC25-nD3": 14.0,
    "09-nC30-nD3": 16.3, "10-nC30-nD3": 19.3, "11-nC50-nD4": 5.3, "12-nC50-nD4": 5.2,
    "13-nC55-nD4": 5.9, "14-nC75-nD5": 9.9, "15-nC80-nD2": 24.3, "16-nC85-nD3": 9.7,
    "17-nC85-nD3": 14.0, "18-nC100-nD2": 16.7, "19-nC100-nD2": 16.2, "20-nC100-nD3": 17.3,
    "21-nC100-nD4": 16.0, "22-nC160-nD4": 64.9, "23-nC240-nD6": 159.4, "24-nC360-nD9": 413.1,
}
LEARNED_MIN_CUSTOMERS = 50     # create_tabu_search uses the learned opening from 50 customers


def _r(x, d=4):
    return None if x is None else round(float(x), d)


def _route_records(solution):
    return [{
        "depot": int(r.depot), "vehicle_type": int(r.vehicle_type),
        "customers": [int(c) for c in r.route], "demand": _r(r.demand, 6),
        "distance": _r(r.distance, 6), "cost": _r(r.cost, 6),
    } for r in solution.routes]


def run_job(job):
    """Solve one (configuration, instance, seed) and write its JSON record."""
    sys.path.insert(0, C.TABU_CODE_DIR)
    import tabu_improved as TI
    from problem import Problem

    cfg_name, inst, seed, out_path, settings, base_params, model_path = (
        job["config"], job["instance"], job["seed"], job["out"], job["settings"],
        job["base_params"], job["model_path"])

    problem = Problem(f"{inst}.json", C.name_map().get(inst, "unknown.txt"))
    problem.load_instance(C.instance_path(inst))
    uses_learned = settings["init_strategy"] == "auto" and problem.num_customers >= LEARNED_MIN_CUSTOMERS
    if uses_learned and not os.path.exists(model_path):
        raise RuntimeError(f"Partition model missing at {model_path}: run train_partition.py first.")

    params = dict(base_params)
    params.update(
        elastic_vehicle_moves=bool(settings["elastic_vehicle_moves"]),
        adaptive_operators=False, use_instance_config=False,
        partition_model_path=model_path, random_seed=42,
    )
    if settings["init_strategy"] == "auto":
        params.pop("init_strategy", None)
        params.pop("use_learned_partition", None)
    elif settings["init_strategy"] == "auto-nolearn":
        # As "auto" without the learned partition (strategy Section 10.9, correction of
        # 7 November 2026): the multi-start "full" opening below 50 customers, the savings
        # opening from 50 customers on.
        params.update(init_strategy="full" if problem.num_customers < LEARNED_MIN_CUSTOMERS else "savings",
                      use_learned_partition=False)
    else:
        params.update(init_strategy=settings["init_strategy"], use_learned_partition=False)

    record = {"savings_openings": [], "learned_openings": [], "openings": []}
    t_wall0 = time.perf_counter()
    t_cpu0 = time.process_time()

    class RecordingSavings(TI.SA):  # same algorithm; only its cost is recorded
        def solve(self):
            t = time.perf_counter() - t_wall0
            sol = super().solve()
            sol.compute_objective()
            record["savings_openings"].append({"cost": _r(sol.objective_value, 6),
                                               "routes": len(sol.routes), "at_s": _r(t, 4)})
            return sol

    original_sa = TI.SA
    TI.SA = RecordingSavings
    try:
        ts = TI.create_tabu_search(problem, params, run_id=seed - 42)

        learned_fn = ts._learned_partition_starts

        def learned_wrapper(*a, **k):
            t = time.perf_counter() - t_wall0
            starts = learned_fn(*a, **k)
            record["learned_openings"].extend({
                "cost": _r(s.objective_value, 6), "routes": len(s.routes),
                "at_s": _r(t, 4), "built_in_s": _r(time.perf_counter() - t_wall0 - t, 4),
            } for s in starts)
            return starts

        solve_fn = ts._solve_from_initial

        def solve_wrapper(initial):
            start = time.perf_counter() - t_wall0
            init_cost, init_routes = float(initial.objective_value), len(initial.routes)
            result = solve_fn(initial)
            end = time.perf_counter() - t_wall0
            st = ts.stats
            elapsed, acc = [], start
            for dt in st["computation_times"]:
                acc += dt
                elapsed.append(_r(acc, 4))
            record["openings"].append({
                "initial_cost": _r(init_cost, 6), "initial_routes": init_routes,
                "start_s": _r(start, 4), "end_s": _r(end, 4),
                "final_cost": _r(result.objective_value, 6), "final_routes": len(result.routes),
                "iterations": int(st["iterations"]),
                "convergence": {
                    "iteration": list(range(1, len(st["best_costs"]) + 1)),
                    "elapsed_s": elapsed,
                    "best_cost": [_r(c) for c in st["best_costs"]],
                    "current_cost": [_r(c) for c in st["current_costs"]],
                },
                "improvements": int(st["improvements"]),
                "aspiration_used": int(st["aspiration_used"]),
                "diversifications": int(st["diversification_count"]),
                "intensifications": int(st["intensification_count"]),
                "operator_usage": dict(st["operator_usage"]),
                "ruin_strategies": dict(st["ruin_strategies"]),
            })
            return result

        ts._learned_partition_starts = learned_wrapper
        ts._solve_from_initial = solve_wrapper
        with contextlib.redirect_stdout(io.StringIO()):
            solution = ts.solve()
    finally:
        TI.SA = original_sa

    wall = time.perf_counter() - t_wall0
    cpu = time.process_time() - t_cpu0
    cost = float(solution.objective_value)

    # Run-level best-so-far over time: iterations of every opening, plus the end
    # of each opening (final intensification / shell reshuffle happen there).
    events = []
    for op in record["openings"]:
        conv = op["convergence"]
        events += list(zip(conv["elapsed_s"], conv["best_cost"]))
        events.append((op["end_s"], op["final_cost"]))
    events.sort()
    time_to_best, best_so_far = None, float("inf")
    for t, c in events:
        if c is not None and c < best_so_far:
            best_so_far = c
        if time_to_best is None and best_so_far <= cost + 1e-6:
            time_to_best = t

    vt_count = {}
    for r in solution.routes:
        vt_count[str(r.vehicle_type)] = vt_count.get(str(r.vehicle_type), 0) + 1

    payload = {
        "configuration": cfg_name, "instance": inst, "seed": seed,
        "n_customers": problem.num_customers,
        "settings": settings,
        "init_strategy_used": ts.init_strategy,
        "elastic_vehicle_moves": bool(ts.elastic_vehicle_moves),
        "learned_partition_used": bool(ts.use_learned_partition),
        "partition_model": os.path.relpath(model_path, C.REPO_ROOT) if uses_learned else None,
        "cost": round(cost, 6),
        "feasible": bool(solution.is_feasible()),
        "n_routes": len(solution.routes),
        "vehicle_type_count": vt_count,
        "wall_time_s": round(wall, 4),
        "cpu_time_s": round(cpu, 4),
        "time_to_best_s": _r(time_to_best, 4),
        "total_iterations": sum(op["iterations"] for op in record["openings"]),
        "savings_openings": record["savings_openings"],
        "learned_openings": record["learned_openings"],
        "openings": record["openings"],
        "routes": _route_records(solution),
        "finished_utc": C.utc_now(),
    }
    C.write_json_atomic(out_path, payload)
    return {"config": cfg_name, "instance": inst, "seed": seed, "cost": cost, "wall": wall}


def main():
    cfg = C.load_config()
    tc = cfg["tabu"]
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--configs", default="all")
    ap.add_argument("--instances", default=None, help="Restrict instances (default: per configuration)")
    ap.add_argument("--seeds", default=",".join(map(str, tc["seeds"])))
    ap.add_argument("--workers", type=int, default=int(tc["workers"]))
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    configs = C.parse_list(args.configs, list(tc["configurations"]))
    seeds = [int(s) for s in args.seeds.split(",")]
    base_params = C.read_json(C.TABU_PARAMS_PATH)
    model_path = os.path.join(C.MODEL_DIR, "partition_model.joblib")

    jobs = []
    for name in configs:
        settings = tc["configurations"][name]
        allowed = C.parse_list(settings["instances"], C.INSTANCES)
        chosen = allowed if args.instances is None else [
            i for i in C.parse_list(args.instances, C.INSTANCES) if i in allowed]
        for inst in chosen:
            for seed in seeds:
                out = os.path.join(C.TABU_DIR, name, inst, f"seed_{seed}.json")
                if os.path.exists(out) and not args.force:
                    continue
                jobs.append({"config": name, "instance": inst, "seed": seed, "out": out,
                             "settings": settings, "base_params": base_params,
                             "model_path": model_path,
                             "expected": PREVIOUS_MEAN_S.get(inst, 60.0)})
    jobs.sort(key=lambda j: -j["expected"])

    work = sum(j["expected"] for j in jobs)
    print(f"{len(jobs)} runs; previous-campaign run time {work/3600:.2f} CPU-h "
          f"-> about {work/3600/max(args.workers,1):.2f} h with {args.workers} workers "
          f"(add 15-30% for this machine and parallel load)")
    if args.dry_run or not jobs:
        return

    C.capture_environment("tabu")
    C.write_json_atomic(os.path.join(C.TABU_DIR, "base_parameters.json"), base_params)
    t0, done = time.time(), 0
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(run_job, j): j for j in jobs}
        for fut in as_completed(futures):
            j = futures[fut]
            done += 1
            try:
                r = fut.result()
                msg = f"cost={r['cost']:.3f} wall={r['wall']:.1f}s"
            except Exception as exc:          # keep going; the missing file marks the failure
                msg = f"FAILED: {exc!r}"
            el = time.time() - t0
            print(f"[{done}/{len(jobs)} {el/60:.1f} min] {j['config']} {j['instance']} "
                  f"seed {j['seed']}: {msg}", flush=True)


if __name__ == "__main__":
    main()
