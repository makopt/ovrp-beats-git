#!/usr/bin/env python3
"""Solve the benchmark with Gurobi Models 4 and 5.

Each (model, instance) solve runs in its own process: memory is released between
solves and the Gurobi log of every solve is kept in its own file.

Outputs, per solve:
    results/exact/<model>/<instance>.json   status, objective, bound, gap, times, model size,
                                    routes of the best solution, incumbent/bound history
    results/exact/<model>/logs/<instance>.log   full Gurobi log

Usage (from any directory):
    python3 scripts/run_exact.py                       # settings from config/experiments.json
    python3 scripts/run_exact.py --models model4 --instances 11-nC50-nD4,12-nC50-nD4
    python3 scripts/run_exact.py --dry-run             # print the schedule only
Finished solves are skipped; use --force to redo them.
"""

from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys
import time

import common as C

MODELS = ("model4", "model5")


# ---------------------------------------------------------------- child process

def _parse_gurobi_log(path):
    """Model size and search statistics from a Gurobi log."""
    out = {}
    try:
        text = open(path, errors="replace").read()
    except OSError:
        return out
    m = re.search(r"Gurobi Optimizer version (\S+)", text)
    if m:
        out["gurobi_version"] = m.group(1)
    m = re.search(r"Optimize a model with (\d+) rows, (\d+) columns and (\d+) nonzeros", text)
    if m:
        out["rows"], out["columns"], out["nonzeros"] = map(int, m.groups())
    m = re.search(r"Variable types: (\d+) continuous, (\d+) integer \((\d+) binary\)", text)
    if m:
        out["continuous_vars"], out["integer_vars"], out["binary_vars"] = map(int, m.groups())
    m = re.search(r"Presolved: (\d+) rows, (\d+) columns, (\d+) nonzeros", text)
    if m:
        out["presolved_rows"], out["presolved_columns"], out["presolved_nonzeros"] = map(int, m.groups())
    m = re.search(r"Root relaxation: objective ([-\d.e+]+)", text)
    if m:
        out["root_relaxation"] = float(m.group(1))
    m = re.findall(r"Explored (\d+) nodes \((\d+) simplex iterations\)", text)
    if m:
        out["nodes_explored"], out["simplex_iterations"] = map(int, m[-1])
    m = re.search(r"Thread count was (\d+)", text)
    if m:
        out["threads_used"] = int(m.group(1))
    return out


def _thin_progress(entries, min_dt=5.0):
    """Keep every new incumbent, every bound change, and one point per min_dt seconds."""
    kept, last_t, last_obj, last_bnd = [], -1e9, None, None
    for e in sorted(entries, key=lambda x: x["Time_s"]):
        obj, bnd = e.get("Best_Objective"), e.get("Best_Bound")
        changed = (
            e.get("Event") == "NEW_SOLUTION"
            or last_obj is None or last_bnd is None
            or abs((obj or 0) - (last_obj or 0)) > 1e-6
            or abs((bnd or 0) - (last_bnd or 0)) > 1e-6
        )
        if changed or e["Time_s"] - last_t >= min_dt:
            kept.append({
                "time_s": C.clean_float(e["Time_s"], 3),
                "event": e.get("Event"),
                "nodes": e.get("Node_Count"),
                "incumbent": C.clean_float(obj if obj is not None and abs(obj) < 1e99 else None, 4),
                "bound": C.clean_float(bnd, 4),
            })
            last_t, last_obj, last_bnd = e["Time_s"], obj, bnd
    return kept


def _memory_limit(ex, model):
    """Soft memory limit (GB): one value for all models, or one per model."""
    limit = ex["soft_memory_limit_gb"]
    return float(limit[model] if isinstance(limit, dict) else limit)


def _threads(ex, model):
    """Exclusive models run alone and get threads_exclusive; others threads_per_solve."""
    if model in ex.get("exclusive_models", []):
        return int(ex.get("threads_exclusive", ex["threads_per_solve"]))
    return int(ex["threads_per_solve"])


def run_child(model, inst, out_json, log_path, cfg):
    sys.path.insert(0, C.EXACT_CODE_DIR)
    os.chdir(C.EXACT_CODE_DIR)
    import config as gcfg
    from problem import Problem
    from models import m4solve, m5solve
    from utils import ResultTracker

    ex = cfg["exact"]
    os.makedirs(ex["node_file_dir"], exist_ok=True)
    gcfg.GUROBI_NODE_FILE_START = float(ex["node_file_start_gb"])
    gcfg.GUROBI_NODE_FILE_DIR = ex["node_file_dir"]
    gcfg.GUROBI_MEMORY_LIMIT = _memory_limit(ex, model)

    problem = Problem(inst, C.name_map().get(inst, "unknown.txt"))
    problem.load_instance(C.instance_path(inst))
    tracker = ResultTracker()
    solver = m4solve if model == "model4" else m5solve

    started = C.utc_now()
    w0, c0 = time.perf_counter(), time.process_time()
    solution = solver(
        problem=problem, result_tracker=tracker,
        time_limit=int(ex["time_limit_s"]), mip_gap=float(ex["mip_gap"]),
        threads=_threads(ex, model), verbose=True,
    )
    wall, cpu = time.perf_counter() - w0, time.process_time() - c0
    sys.stdout.flush()

    res = tracker.get_results()[-1] if tracker.get_results() else {}
    routes = []
    if solution is not None:
        for r in solution.routes:
            routes.append({
                "depot": int(r.depot), "vehicle_type": int(r.vehicle_type),
                "customers": [int(c) for c in r.route],
                "demand": C.clean_float(r.demand), "distance": C.clean_float(r.distance),
                "cost": C.clean_float(r.cost),
            })
    status = res.get("Status")
    if status == "UNKNOWN_STATUS_17":        # GRB.MEM_LIMIT is missing from models.status_dict
        status = "MEM_LIMIT"
    payload = {
        "instance": inst, "model": model, "started_utc": started,
        "status": status,
        "objective": C.clean_float(res.get("Objective_Value")),
        "best_bound": C.clean_float(res.get("Best_Bound")),
        "gap_pct": C.clean_float(res.get("Gap_%")),
        "gurobi_runtime_s": C.clean_float(res.get("CPU_Time_s"), 3),
        "process_wall_s": C.clean_float(wall, 3),
        "process_cpu_s": C.clean_float(cpu, 3),
        "n_routes": len(routes),
        "settings": {
            **{k: ex[k] for k in ("time_limit_s", "mip_gap", "node_file_start_gb")},
            "threads": _threads(ex, model),
            "soft_memory_limit_gb": _memory_limit(ex, model),
            "ran_alone": model in ex.get("exclusive_models", []),
        },
        "log_stats": _parse_gurobi_log(log_path),
        "routes": routes,
        "progress": _thin_progress(tracker.get_gurobi_logs()),
    }
    C.write_json_atomic(out_json, payload)
    print(f"\n[run_exact] wrote {out_json}", flush=True)


# ---------------------------------------------------------------- orchestrator

# Gurobi run times (s) of the previous campaign on instances 01-10, used only to
# schedule the longest solves first; every other solve is assumed to reach the limit.
PREVIOUS_RUNTIME_S = {
    "model4": {"01-nC10-nD2": 2.4, "02-nC10-nD2": 1.2, "03-nC15-nD2": 69.9, "04-nC15-nD2": 27.9,
               "05-nC20-nD3": 208.6, "06-nC20-nD3": 26.0, "07-nC25-nD3": 115.7,
               "08-nC25-nD3": 2916.1, "10-nC30-nD3": 376.0},
    "model5": {"01-nC10-nD2": 36.0, "02-nC10-nD2": 16.6, "03-nC15-nD2": 20.1, "04-nC15-nD2": 78.7,
               "05-nC20-nD3": 453.8, "06-nC20-nD3": 522.1, "07-nC25-nD3": 1022.5,
               "08-nC25-nD3": 969.9, "10-nC30-nD3": 1807.8},
}


def _expected_seconds(model, inst, time_limit):
    return min(PREVIOUS_RUNTIME_S.get(model, {}).get(inst, time_limit), time_limit)


def main():
    cfg = C.load_config()
    ex = cfg["exact"]
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", default=",".join(ex["models"]))
    ap.add_argument("--instances", default=None,
                    help="Instance list (default: model4 all, model5 per config)")
    ap.add_argument("--jobs", type=int, default=int(ex["concurrent_solves"]))
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--child", nargs=4, metavar=("MODEL", "INSTANCE", "OUT_JSON", "LOG"),
                    help=argparse.SUPPRESS)
    args = ap.parse_args()

    if args.child:
        run_child(*args.child, cfg)
        return

    models = C.parse_list(args.models, MODELS)
    jobs = []
    for model in models:
        default = ex.get(f"{model}_instances", "all")
        for inst in C.parse_list(args.instances or default, C.INSTANCES):
            out = os.path.join(C.EXACT_DIR, model, f"{inst}.json")
            if os.path.exists(out) and not args.force:
                continue
            jobs.append({
                "model": model, "inst": inst, "out": out,
                "log": os.path.join(C.EXACT_DIR, model, "logs", f"{inst}.log"),
                "heavy": C.n_customers(inst) >= int(ex["heavy_instances_min_customers"]),
                "exclusive": model in ex.get("exclusive_models", []),
                "expected": _expected_seconds(model, inst, ex["time_limit_s"]),
            })
    jobs.sort(key=lambda j: -j["expected"])

    total = sum(j["expected"] for j in jobs)
    print(f"{len(jobs)} solves, {args.jobs} at a time x {ex['threads_per_solve']} threads; "
          f"expected solver time {total/3600:.1f} h -> about {total/3600/max(args.jobs,1):.1f} h wall")
    for j in jobs:
        print(f"  {j['model']:7} {j['inst']:13} ~{j['expected']/60:6.1f} min{'  heavy' if j['heavy'] else ''}")
    if args.dry_run or not jobs:
        return

    C.capture_environment("exact")
    timeout = int(ex["time_limit_s"]) + 3600     # model building on large instances can be slow
    pending, running = list(jobs), []
    while pending or running:
        for item in list(running):
            proc, job, t0, logf = item
            elapsed = time.time() - t0
            if proc.poll() is None and elapsed > timeout:
                proc.kill()
            if proc.poll() is not None:
                logf.close()
                running.remove(item)
                ok = os.path.exists(job["out"])
                if not ok:      # crash, kill or out-of-memory before a result was written
                    C.write_json_atomic(job["out"], {
                        "instance": job["inst"], "model": job["model"],
                        "status": f"PROCESS_FAILED(returncode={proc.returncode})",
                        "objective": None, "best_bound": None, "gap_pct": None,
                        "process_wall_s": round(elapsed, 1), "routes": [], "progress": [],
                        "log_stats": _parse_gurobi_log(job["log"]),
                    })
                print(f"[{C.utc_now()}] done   {job['model']} {job['inst']} "
                      f"({elapsed/60:.1f} min){'' if ok else '  FAILED'}", flush=True)
        heavy_running = any(j["heavy"] for _, j, _, _ in running)
        exclusive_running = any(j["exclusive"] for _, j, _, _ in running)
        while pending and len(running) < args.jobs and not exclusive_running:
            # An exclusive solve (Model 5) starts only on an idle machine and runs alone.
            pick = next((j for j in pending
                         if not (j["heavy"] and heavy_running)
                         and not (j["exclusive"] and running)), None)
            if pick is None:
                break
            exclusive_running = pick["exclusive"]
            pending.remove(pick)
            os.makedirs(os.path.dirname(pick["log"]), exist_ok=True)
            logf = open(pick["log"], "w")
            proc = subprocess.Popen(
                [sys.executable, os.path.abspath(__file__), "--child",
                 pick["model"], pick["inst"], pick["out"], pick["log"]],
                stdout=logf, stderr=subprocess.STDOUT, cwd=C.SCRIPTS_DIR,
            )
            running.append((proc, pick, time.time(), logf))
            heavy_running = heavy_running or pick["heavy"]
            print(f"[{C.utc_now()}] start  {pick['model']} {pick['inst']}", flush=True)
        time.sleep(5)


if __name__ == "__main__":
    main()
