#!/usr/bin/env python3
"""Check every stored solution against the instance data, independently of the solvers.

For every solution of the exact models and of every heuristic run in results/runs (TS-ML,
BEATS and its variants, HILS-RVRP): every customer served exactly once, depot and
vehicle-type ids valid, demand within the vehicle capacity, open-route length
within the maximum route length, and the cost recomputed from scratch
(fixed cost + variable cost x Euclidean distance, no return leg) equal to the
reported cost.

Output: results/validation/validation_report.json and results/validation/validation_summary.xlsx
"""

from __future__ import annotations

import glob
import json
import math
import os

import common as C

TOL = 1e-6


def load_instance(name):
    with open(C.instance_path(name)) as f:
        d = json.load(f)
    nodes = [(p["x"], p["y"]) for p in d["depots"]] + [(p["x"], p["y"]) for p in d["customers"]]
    demand = {d["num_depots"] + i: float(c["demand"]) for i, c in enumerate(d["customers"])}
    return d, nodes, demand


def check(name, routes, reported_cost, cache):
    if name not in cache:
        cache[name] = load_instance(name)
    d, nodes, demand = cache[name]
    nd = d["num_depots"]
    errors, total, seen = [], 0.0, []
    for k, r in enumerate(routes):
        dep, vt, cust = r["depot"], r["vehicle_type"], r["customers"]
        if not 0 <= dep < nd:
            errors.append(f"route {k}: invalid depot {dep}")
            continue
        if not 0 <= vt < len(d["vehicle_capacities"]):
            errors.append(f"route {k}: invalid vehicle type {vt}")
            continue
        if not cust:
            errors.append(f"route {k}: empty route")
            continue
        load = sum(demand.get(c, math.nan) for c in cust)
        if math.isnan(load):
            errors.append(f"route {k}: unknown customer id")
            continue
        if load > d["vehicle_capacities"][vt] + TOL:
            errors.append(f"route {k}: load {load} > capacity {d['vehicle_capacities'][vt]}")
        path = [dep] + cust
        dist = sum(math.dist(nodes[a], nodes[b]) for a, b in zip(path, path[1:]))
        if dist > d["max_route_length"] + TOL:
            errors.append(f"route {k}: length {dist:.3f} > {d['max_route_length']}")
        total += d["fixed_costs"][vt] + d["variable_costs"][vt] * dist
        seen += cust
    missing = set(demand) - set(seen)
    repeated = len(seen) - len(set(seen))
    if missing:
        errors.append(f"{len(missing)} customers not served")
    if repeated:
        errors.append(f"{repeated} repeated visits")
    if reported_cost is not None and abs(total - reported_cost) > 1e-4 * max(1.0, abs(reported_cost)):
        errors.append(f"recomputed cost {total:.6f} != reported {reported_cost:.6f}")
    return {"recomputed_cost": round(total, 6), "errors": errors}


def main():
    cache, rows = {}, []
    for path in sorted(glob.glob(os.path.join(C.EXACT_DIR, "model*", "*.json"))):
        rec = C.read_json(path)
        if not rec.get("routes"):
            continue
        res = check(rec["instance"], rec["routes"], rec.get("objective"), cache)
        rows.append({"source": rec["model"], "instance": rec["instance"], "seed": "",
                     "reported_cost": rec.get("objective"), **res})
    # Heuristic runs: <group>/<method>/<instance>/seed_<s>.json, and hils_rvrp/<instance>/seed_<s>.json
    patterns = [os.path.join(d, "*", "*", "seed_*.json") for d in
                (C.TABU_DIR, C.BENCHMARK_RUNS_DIR, C.SENSITIVITY_RUNS_DIR, C.NEW_RUNS_DIR)]
    patterns.append(os.path.join(C.HILS_RUNS_DIR, "*", "seed_*.json"))
    for path in sorted(p for pat in patterns for p in glob.glob(pat)):
        rec = C.read_json(path)
        group = os.path.relpath(path, C.RUNS_DIR).split(os.sep)[0]
        res = check(rec["instance"], rec["routes"], rec["cost"], cache)
        rows.append({"source": f"{group}/{rec['configuration']}", "instance": rec["instance"], "seed": rec["seed"],
                     "reported_cost": rec["cost"], **res})

    bad = [r for r in rows if r["errors"]]
    C.write_json_atomic(os.path.join(C.VALIDATION_DIR, "validation_report.json"),
                        {"checked": len(rows), "invalid": len(bad), "created_utc": C.utc_now(),
                         "invalid_solutions": bad})
    import excel_tables as X
    X.write_workbook(os.path.join(C.VALIDATION_DIR, "validation_summary.xlsx"), "Independent check of every stored solution", [
        ("Content", "One line per solution: source (model or run group and method), instance, seed, reported cost, cost "
                    "recomputed from the instance data, validity and the errors found."),
        ("Checks", "Every customer served exactly once, valid depot and vehicle type, demand within the capacity of the "
                   "vehicle, route length from the depot to the last customer within the maximum route length, and "
                   "reported cost equal to the recomputed cost."),
        ("Source", "results/exact/ and results/runs/ (scripts/check_solutions.py).")],
        [X.Sheet("Solutions", [("Source", None, 40), ("Instance", None, 16), ("Seed", None, 7), ("Reported cost", X.COST, 12),
                               ("Recomputed cost", X.COST, 12), ("Valid", None, 7), ("Errors", None, 60)],
                 [[r["source"], r["instance"], r["seed"], r["reported_cost"], r["recomputed_cost"], "yes" if not r["errors"] else "no",
                   "; ".join(r["errors"])] for r in rows],
                 highlight=lambda row: row[5] == "no", freeze_cols=2)])
    print(f"Checked {len(rows)} solutions: {len(rows) - len(bad)} valid, {len(bad)} invalid")
    for r in bad[:20]:
        print(f"  {r['source']} {r['instance']} {r['seed']}: {r['errors'][:3]}")


if __name__ == "__main__":
    main()
