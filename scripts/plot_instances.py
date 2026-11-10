#!/usr/bin/env python3
"""One picture per instance: customers (marker area proportional to demand) and depots.

Output: instances/plots/<set>/<name>.png for the benchmark and the five new sets.

Usage (from any directory):
    python3 scripts/plot_instances.py                 # every set
    python3 scripts/plot_instances.py --sets fresh_b  # one set
"""

import argparse
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt   # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C                # noqa: E402

BENCH_LATTICE = ("15", "22", "23", "24")


def plot(path, meta, out):
    d = json.load(open(path))
    name = os.path.basename(path)[:-5]
    xs = [c["x"] for c in d["customers"]]
    ys = [c["y"] for c in d["customers"]]
    dem = [c["demand"] for c in d["customers"]]
    top = max(dem) if dem else 1
    fig, ax = plt.subplots(figsize=(6.4, 6.0))
    ax.scatter(xs, ys, s=[8 + 52 * q / top for q in dem], c="#3b6ea8", alpha=0.75, linewidths=0,
               label=f"customers (n={d['num_customers']}, area ~ demand)")
    ax.scatter([p["x"] for p in d["depots"]], [p["y"] for p in d["depots"]], s=140, marker="s",
               c="#c0392b", edgecolors="white", linewidths=1.2, label=f"depots (m={d['num_depots']})")
    for k, p in enumerate(d["depots"]):
        ax.annotate(str(k), (p["x"], p["y"]), textcoords="offset points", xytext=(6, 6), fontsize=8, color="#c0392b")
    caps = ", ".join(str(int(q)) for q in d["vehicle_capacities"])
    ax.set_title(f"{name}  ({meta.get('layout', '')}, {meta.get('source', '')})\n"
                 f"total demand {sum(dem):.0f}, capacities {caps}, H = {d['max_route_length']:.0f}", fontsize=9)
    ax.set_aspect("equal")
    ax.set_axisbelow(True)   # grid behind the customers and depots
    ax.grid(True, color="#e5e5e5", linewidth=0.6, zorder=0)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.06), ncol=2, fontsize=8, frameon=False)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def set_items(set_name):
    """(name, meta) pairs of a set. Benchmark instances get their layout from the paper."""
    if set_name == "benchmark":
        return [(n, {"layout": "lattice" if n[:2] in BENCH_LATTICE else "random", "source": "benchmark"})
                for n in C.INSTANCES]
    man = C.read_manifest(set_name)
    return sorted(man.items())


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sets", default=",".join(("benchmark",) + C.NEW_SETS))
    args = ap.parse_args()
    for set_name in args.sets.split(","):
        out_dir = os.path.join(C.PLOTS_DIR, set_name)
        os.makedirs(out_dir, exist_ok=True)
        items = set_items(set_name)
        for name, meta in items:
            plot(C.instance_path(name), meta, os.path.join(out_dir, f"{name}.png"))
        print(set_name, len(items), "plots")


if __name__ == "__main__":
    main()
