#!/usr/bin/env python3
"""Run HILS-RVRP (Penna et al. 2019, reimplemented in src/hils_rvrp) at the time budget of BEATS.

The budget of an instance is the mean wall time of the ten BEATS runs on it, read from the run
records, so that both methods get the same time on the same machine, in the same language and
with one thread. The BEATS records must therefore be present (bash scripts/unpack_results.sh).

Output: results/runs/hils_rvrp/<instance>/seed_<s>.json

Examples (from any directory):
    python3 scripts/run_hils.py --sets benchmark --seeds 42 --dry-run
    python3 scripts/run_hils.py --sets benchmark,fresh_b,fresh_a,held_out --workers 8
    python3 scripts/run_hils.py --instance 21-nC100-nD4 --seeds 42 --budget 60
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import statistics as st
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C          # noqa: E402

sys.path.insert(0, C.HILS_CODE_DIR)
OUT = C.HILS_RUNS_DIR
# Folder of the BEATS runs on each set (the configuration was named K8-x2-noML-UCB-SP before it
# was named BEATS; both names have the same settings in config/variants.json).
BEATS_FOLDER = {"benchmark": os.path.join(C.BENCHMARK_RUNS_DIR, "K8-x2-noML-UCB-SP"),
                "fresh_b": os.path.join(C.NEW_RUNS_DIR, "K8-x2-noML-UCB-SP"),
                "fresh_a": os.path.join(C.NEW_RUNS_DIR, "BEATS"),
                "held_out": os.path.join(C.NEW_RUNS_DIR, "BEATS")}


def work(job):
    import hils as H
    t0, c0 = time.time(), time.process_time()
    d = json.load(open(job["path"]))
    out = H.hils(H.Instance(d), job["seed"], job["budget"])
    sol = out.pop("solution")
    rec = {"configuration": "HILS", "instance": job["instance"], "seed": job["seed"],
           "n_customers": d["num_customers"], "budget_s": job["budget"],
           "cost": out["cost"], "feasible": True, "n_routes": len(sol.nonempty()),
           "routes": sol.export(), "wall_time_s": round(time.time() - t0, 4),
           "cpu_time_s": round(time.process_time() - c0, 4), **out,
           "adaptations": H.ADAPTATIONS,
           "finished_utc": time.strftime("%Y-%m-%dT%H:%M:%S+00:00", time.gmtime())}
    C.write_json_atomic(job["out"], rec)
    return job["instance"], job["seed"], rec["cost"], rec["wall_time_s"]


def beats_budget(set_name, inst):
    walls = [json.load(open(f))["wall_time_s"] for f in glob.glob(os.path.join(BEATS_FOLDER[set_name], inst, "seed_*.json"))]
    if len(walls) != 10:
        sys.exit(f"{inst}: {len(walls)} BEATS runs found in {BEATS_FOLDER[set_name]}, 10 expected "
                 f"(unpack the records with scripts/unpack_results.sh, or give --budget)")
    return round(st.mean(walls), 1)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sets", default="benchmark,fresh_b,fresh_a,held_out")
    ap.add_argument("--instance", default=None, help="a single instance instead of --sets")
    ap.add_argument("--budget", type=float, default=None, help="time budget in s (default: mean BEATS wall time)")
    ap.add_argument("--seeds", default="42,43,44,45,46,47,48,49,50,51")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--force", action="store_true", help="redo runs whose record exists")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    sets = C.instance_sets()
    seeds = [int(s) for s in args.seeds.split(",")]
    targets = []
    if args.instance:
        key = "benchmark" if args.instance in C.INSTANCES else next(k for k, v in sets.items() if args.instance in v)
        targets.append((key, args.instance))
    else:
        for key in args.sets.split(","):
            insts = list(C.INSTANCES) if key == "benchmark" else sets[key]
            targets += [(key, i) for i in insts]
    jobs = []
    for key, inst in targets:
        budget = args.budget if args.budget is not None else beats_budget(key, inst)
        for s in seeds:
            out = os.path.join(OUT, inst, f"seed_{s}.json")
            if args.force or not os.path.exists(out):
                jobs.append({"instance": inst, "seed": s, "budget": budget, "path": C.instance_path(inst), "out": out})
    jobs.sort(key=lambda j: -j["budget"])
    work_s = sum(j["budget"] for j in jobs)
    print(f"{len(jobs)} runs, about {work_s / 3600:.1f} CPU-h -> {work_s / 3600 / max(1, args.workers):.1f} h "
          f"with {args.workers} workers", flush=True)
    if args.dry_run or not jobs:
        return
    t0, done = time.time(), 0
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futs = [pool.submit(work, j) for j in jobs]
        for f in as_completed(futs):
            inst, seed, cost, wall = f.result()
            done += 1
            print(f"[{done}/{len(jobs)} {(time.time() - t0) / 60:.1f} min] HILS-RVRP {inst} seed {seed}: "
                  f"cost={cost:.3f} wall={wall:.1f}s", flush=True)
    print("end", time.strftime("%c"), flush=True)


if __name__ == "__main__":
    main()
