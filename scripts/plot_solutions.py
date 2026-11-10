"""Plot the best solution of every method on every instance.

One picture per instance, results/solution_plots/<set>/<instance>.png, with one panel per method
that was run on the instance:

    Model 4, Model 5   exact models (instances 01-24, when the solve found a solution)
    BEATS              the final method
    Core               lists + elastic moves + budget, without the bandit and set partitioning
    TS-ML              the earlier version of the method
    HILS-RVRP          the reimplemented matheuristic (01-24, held-out set, fresh sets A and B)

For a heuristic, the panel shows the cheapest of its runs (ten seeds, five on the tuning and
development sets). The panel title gives the cost and the number of routes, and the cheapest
panel of the instance is marked "best".

Drawing rules (the same as the figure of the best BEATS solutions of instances 21 and 22 in the paper):
    - the color of a route is its vehicle type (type 1 = smallest vehicle);
    - customers are circles whose area is proportional to their demand, depots are black squares;
    - an edge that would pass over a customer it does not visit is drawn as a dashed curve around
      that customer, so that every customer can be read as belonging to the route of its color.

The run records must be unpacked first (bash scripts/unpack_results.sh).

Usage (from any directory):
    python3 scripts/plot_solutions.py                      # every set
    python3 scripts/plot_solutions.py --sets benchmark     # one or several sets (comma separated)
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C  # noqa: E402

OUT_DIR = os.path.join(C.RESULTS_ROOT, "solution_plots")

# ttp_crt / ovrp_crt colours of five distinct hue families, from the smallest (type 1) to the
# largest vehicle (type 5): Set2 orange, ttp GOOD, ovrp LEARN, BrickRed, Navy
TYPE_COLORS = ["#FC8D62", "#80CDB4", "#B482C8", "#B23A48", "#1F3864"]
TEXT = "#333333"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "text.color": TEXT,
                     "savefig.dpi": 130, "savefig.bbox": "tight"})

# run folders of each method (relative to results/runs/), by instance set
BEATS_DIR = {"benchmark": "benchmark/K8-x2-noML-UCB-SP", "held_out": "new_instances/BEATS",
             "fresh_a": "new_instances/BEATS", "fresh_b": "new_instances/K8-x2-noML-UCB-SP",
             "development": "new_instances/K8-x2-noML-UCB-SP"}
TSML_DIR = {"benchmark": "ts_ml_study/TS-ML"}            # elsewhere new_instances/G-none
METHODS = ["Model 4", "Model 5", "BEATS", "Core", "TS-ML", "HILS-RVRP"]


def best_run(folder):
    """Cheapest feasible record of a folder of seed_<s>.json files, or None."""
    best = None
    for f in glob.glob(os.path.join(folder, "seed_*.json")):
        r = C.read_json(f)
        if r.get("feasible", True) and r.get("routes") and (best is None or r["cost"] < best["cost"]):
            best = r
    return best


def solutions(set_name, inst):
    """Best solution of every method run on the instance: {method: (cost, routes)}."""
    runs = C.RUNS_DIR
    out = {}
    if set_name == "benchmark":
        for label, model in (("Model 4", "model4"), ("Model 5", "model5")):
            p = os.path.join(C.EXACT_DIR, model, inst + ".json")
            if os.path.exists(p):
                r = C.read_json(p)
                if r.get("routes") and r.get("objective") is not None:
                    out[label] = (float(r["objective"]), r["routes"])
    folders = {
        "BEATS": BEATS_DIR.get(set_name),
        # the core method is K8-x2 below 50 customers (where the learned openings are not used)
        "Core": ("benchmark/K8-x2" if C.n_customers(inst) < 50 else "benchmark/K8-x2-noML")
                if set_name == "benchmark" else "new_instances/K8-x2-noML",
        "TS-ML": TSML_DIR.get(set_name, "new_instances/G-none"),
        "HILS-RVRP": "hils_rvrp",
    }
    for label, rel in folders.items():
        if rel is None:
            continue
        r = best_run(os.path.join(runs, rel, inst))
        if r is not None:
            out[label] = (float(r["cost"]), r["routes"])
    return {m: out[m] for m in METHODS if m in out}


def bezier(p0, c, p1, m=40):
    t = np.linspace(0, 1, m)[:, None]
    return (1 - t) ** 2 * p0 + 2 * (1 - t) * t * c + t ** 2 * p1


def draw(ax, P, nd, dem, routes):
    span = float(np.ptp(P, axis=0).max())
    eps = 0.012 * span
    top = max(dem)

    def passes_over(i, j):
        a, b = P[i], P[j]
        v = b - a
        L2 = float(v @ v)
        if L2 == 0:
            return False
        t = ((P - a) @ v) / L2
        dist = np.linalg.norm(P - (a + np.outer(np.clip(t, 0, 1), v)), axis=1)
        mask = (t > 0.02) & (t < 0.98) & (dist < eps)
        mask[[i, j]] = False
        return bool(mask.any())

    def curve(i, j):
        a, b = P[i], P[j]
        v = b - a
        nrm = np.array([-v[1], v[0]]) / np.linalg.norm(v)
        others = np.delete(P, [i, j], axis=0)
        best_c, best_d = None, -1.0
        for h in (0.3, -0.3, 0.4, -0.4, 0.55, -0.55):
            c = (a + b) / 2 + h * np.linalg.norm(v) * nrm
            B = bezier(a, c, b)[3:-3]
            dmin = float(np.min(np.linalg.norm(B[:, None, :] - others[None, :, :], axis=2)))
            if dmin > best_d + 1e-9:
                best_c, best_d = c, dmin
            if dmin > 2.5 * eps:
                break
        return bezier(a, best_c, b)

    for r in routes:
        col = TYPE_COLORS[r["vehicle_type"]]
        path = [r["depot"]] + list(r["customers"])
        for i, j in zip(path[:-1], path[1:]):
            if passes_over(i, j):
                B = curve(i, j)
                ax.plot(B[:, 0], B[:, 1], color=col, lw=1.1, ls=(0, (3, 1.5)), zorder=2.5)
            else:
                ax.plot([P[i, 0], P[j, 0]], [P[i, 1], P[j, 1]], color=col, lw=1.2, zorder=2)
        cs = list(r["customers"])
        ax.scatter(P[cs, 0], P[cs, 1], s=[6 + 30 * dem[j - nd] / top for j in cs], color=col,
                   edgecolors="#333333", linewidths=0.3, zorder=3)
    ax.scatter(P[:nd, 0], P[:nd, 1], s=45, marker="s", color="#000000", edgecolors="white",
               linewidths=0.7, zorder=4)
    ax.set_aspect("equal")
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)


def plot_instance(set_name, inst, out_path):
    sols = solutions(set_name, inst)
    if not sols:
        return False
    d = C.read_json(C.instance_path(inst))
    nd = d["num_depots"]
    P = np.array([(p["x"], p["y"]) for p in d["depots"]] + [(c["x"], c["y"]) for c in d["customers"]], float)
    dem = [c["demand"] for c in d["customers"]]
    best_cost = min(c for c, _ in sols.values())
    k = len(sols)
    fig, axs = plt.subplots(1, k, figsize=(3.3 * k, 3.9), squeeze=False)
    for ax, (label, (cost, routes)) in zip(axs[0], sols.items()):
        draw(ax, P, nd, dem, routes)
        mark = "  (best)" if cost <= best_cost * (1 + 1e-9) else f"  (+{100 * (cost - best_cost) / best_cost:.2f}%)"
        ax.set_title(f"{label}\ncost {cost:.2f}{mark}, {len(routes)} routes", fontsize=9)
    fig.suptitle(f"{inst}: best solution of each method", fontsize=10, y=1.02)
    fig.legend(handles=[Line2D([], [], color=TYPE_COLORS[t], lw=3, label=f"type {t + 1}") for t in range(5)],
               loc="lower center", ncol=5, frameon=False, fontsize=8, bbox_to_anchor=(0.5, -0.06),
               title="Vehicle type (capacity increases from type 1 to type 5); dashed curve: edge passing "
                     "over a customer it does not visit", title_fontsize=8)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)
    return True


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sets", default="benchmark," + ",".join(C.NEW_SETS),
                    help="instance sets, comma separated (default: all)")
    args = ap.parse_args()
    if not os.path.isdir(C.RUNS_DIR):
        sys.exit("run records not found: run  bash scripts/unpack_results.sh  first")
    sets = {"benchmark": list(C.INSTANCES), **C.instance_sets()}
    n = 0
    for s in [x.strip() for x in args.sets.split(",") if x.strip()]:
        for inst in sets[s]:
            if plot_instance(s, inst, os.path.join(OUT_DIR, s, inst + ".png")):
                n += 1
        print(f"{s}: {len(sets[s])} instances")
    print(f"{n} pictures in {OUT_DIR}")


if __name__ == "__main__":
    main()
