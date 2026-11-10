#!/usr/bin/env python3
"""The 100 new instances of the tuning, held-out and development sets.

Two sources, none derived from the benchmark instances 01-24.

1. Converted instances. The public MDVRP instances of raw/cordeau_mdvrp whose customer
   locations share at most 5% with any instance of 01-24 (p08-p11 and pr01-pr10). They are
   converted with the rule of the benchmark (Lahyani et al., 2018): five vehicle types with
   Q^k = (0.4 + 0.2k) Q, F^k = 70 + 10k and alpha^k = 0.7 + 0.1k, where Q is the capacity of the
   original instance, and open routes. The maximum route length is the original maximum
   duration D, or 1500 when D = 0 (no limit). Service times are ignored, as in the benchmark.
2. Generated instances, with fixed seeds, in the two layouts of the benchmark.
   - random: integer coordinates uniform in a square of side L in {60, 70, 80}, depots uniform in
     the central 60% of the square, at least 0.15 L apart; demands uniform in {1, ..., 41} or all
     equal to 20 (as instances 13, 16 and 17); Q chosen so that the total demand needs about
     5 to 15 vehicles of the middle type; H = 1500.
   - lattice: as instances 15 and 22-24, every depot has its customers on square rings of 8
     points around it; ring spacing s in {8, 10, 12}, 4 to 6 rings, demands decreasing with the
     ring; depots on a grid with spacing g in {90, 110, 130}; H = 1000 or 2000.

Every instance belongs to a group: instances that share their customer locations (p08-p11)
form one group, every other instance is its own group. The instances are split into the
tuning, held-out and development sets by the rule of split_new_instances.py.

Output: instances/<set>/<name>.json in the format of the benchmark instances, and
instances/<set>/manifest.json with source, layout, group and generation parameters.

Usage (from any directory):
    python3 scripts/make_new_instances.py                         # rewrites instances/<set>/
    python3 scripts/make_new_instances.py --out-root /tmp/check   # writes elsewhere, to compare
"""

from __future__ import annotations

import argparse
import glob
import json
import math
import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C                      # noqa: E402
import split_new_instances as SPLIT     # noqa: E402

BENCH_DIR = C.BENCHMARK_DIR
RAW_DIR = os.path.join(C.SOURCES_DIR, "cordeau_mdvrp")
MAX_OVERLAP = 0.05


def fleet(q_orig):
    caps = [int(round((0.4 + 0.2 * k) * q_orig)) for k in range(1, 6)]
    return caps, [70 + 10 * k for k in range(1, 6)], [round(0.7 + 0.1 * k, 1) for k in range(1, 6)]


def instance(depots, customers, q_orig, h):
    caps, fixed, var = fleet(q_orig)
    return {"vehicle_capacities": caps, "fixed_costs": fixed, "variable_costs": var,
            "num_customers": len(customers), "max_route_length": h, "num_depots": len(depots),
            "depots": [{"x": float(x), "y": float(y)} for x, y in depots],
            "customers": [{"x": float(x), "y": float(y), "demand": float(q)} for x, y, q in customers]}


def parse_cordeau(path):
    lines = [l for l in open(path).read().split("\n") if l.strip()]
    _, _, n, t = map(int, lines[0].split())
    dq = [tuple(map(float, lines[1 + k].split())) for k in range(t)]
    rows = [l.split() for l in lines[1 + t:]]
    cust = [(float(r[1]), float(r[2]), float(r[4])) for r in rows[:n]]
    dep = [(float(r[1]), float(r[2])) for r in rows[n:n + t]]
    return cust, dep, dq


def benchmark_locations():
    out = {}
    for f in sorted(glob.glob(os.path.join(BENCH_DIR, "*.json"))):
        d = json.load(open(f))
        out[os.path.basename(f)[:-5]] = {(c["x"], c["y"]) for c in d["customers"]}
    return out


def max_overlap(customers, bench):
    locs = {(x, y) for x, y, _ in customers}
    return max(len(locs & v) / len(locs) for v in bench.values())


def converted(bench):
    out = []
    for path in sorted(glob.glob(os.path.join(RAW_DIR, "*"))):
        name = os.path.basename(path)
        cust, dep, dq = parse_cordeau(path)
        ov = max_overlap(cust, bench)
        if ov > MAX_OVERLAP:
            continue
        d, q = dq[0]
        h = d if d > 0 else 1500.0
        group = "p08-p11" if name in ("p08", "p09", "p10", "p11") else name
        out.append((f"c{name}-nC{len(cust)}-nD{len(dep)}", instance(dep, cust, q, h),
                    {"source": f"Cordeau MDVRP {name}", "layout": "random", "group": group,
                     "overlap_with_benchmark": round(ov, 4), "q_orig": q, "D_orig": d}))
    return out


def q_for(total, rng):
    # Q of the middle type (k = 3) so that the total demand needs 5 to 15 such vehicles,
    # rounded to a multiple of 5 so that every capacity (0.6, 0.8, ..., 1.4) Q is an integer.
    r = rng.uniform(5, 15)
    return max(20, int(5 * round(total / r / 5)))


def gen_random(rng, n, m):
    side = rng.choice([60, 70, 80])
    depots = []
    while len(depots) < m:
        p = (rng.randint(int(0.2 * side), int(0.8 * side)), rng.randint(int(0.2 * side), int(0.8 * side)))
        if all(math.dist(p, d) >= 0.15 * side for d in depots):
            depots.append(p)
    const = rng.random() < 0.3
    locs, cust = set(depots), []
    while len(cust) < n:
        p = (rng.randint(0, side), rng.randint(0, side))
        if p in locs:
            continue
        locs.add(p)
        cust.append((p[0], p[1], 20 if const else rng.randint(1, 41)))
    q = q_for(sum(c[2] for c in cust), rng)
    return depots, cust, q, 1500.0, {"side": side, "constant_demand": const}


def gen_lattice(rng, m):
    s = rng.choice([8, 10, 12])
    rings = rng.choice([r for r in (4, 5, 6) if 8 * r * m <= 360])
    g = rng.choice([90, 110, 130])
    base = [12, 8, 4, 2, 1, 1]
    cols = math.ceil(math.sqrt(m))
    # The origin is shifted so that no point falls on the lattice of instances 15 and 22-24.
    ox, oy = rng.randint(1, s - 1), rng.randint(1, s - 1)
    depots = [(ox + (k % cols) * g, oy + (k // cols) * g) for k in range(m)]
    cust = []
    for dx, dy in depots:
        for r in range(1, rings + 1):
            for ix in (-1, 0, 1):
                for iy in (-1, 0, 1):
                    if ix or iy:
                        cust.append((dx + ix * r * s, dy + iy * r * s, base[r - 1]))
    q = q_for(sum(c[2] for c in cust), rng)
    return depots, cust, q, float(rng.choice([1000, 2000])), {"ring_spacing": s, "rings": rings, "depot_grid": g,
                                                              "origin": [ox, oy]}


def generated(n_total, seed, bench):
    rng = random.Random(seed)
    n_lattice = round(0.3 * n_total)
    plans = [("lattice", None, m) for m in [2 + k % 8 for k in range(n_lattice)]]
    sizes = [50 + round(k * 200 / max(1, n_total - n_lattice - 1)) for k in range(n_total - n_lattice)]
    plans += [("random", n, 2 + k % 5) for k, n in enumerate(sizes)]
    out = []
    for k, (layout, n, m) in enumerate(plans, 1):
        if layout == "random":
            depots, cust, q, h, par = gen_random(rng, n, m)
        else:
            depots, cust, q, h, par = gen_lattice(rng, m)
        ov = max_overlap(cust, bench)
        if ov > MAX_OVERLAP:
            raise SystemExit(f"generated instance {k} overlaps the benchmark ({ov:.2f})")
        name = f"g{k:03d}-nC{len(cust)}-nD{len(depots)}"
        out.append((name, instance(depots, cust, q, h),
                    {"source": "generated", "layout": layout, "group": name, "seed": seed,
                     "overlap_with_benchmark": round(ov, 4), "q_orig": q, **par}))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n-generated", type=int, default=86)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--out-root", default=C.INSTANCES_DIR, help="folder that receives tuning/, held_out/ and development/")
    args = ap.parse_args()
    bench = benchmark_locations()
    items = converted(bench) + generated(args.n_generated, args.seed, bench)
    manifest = {name: meta for name, _, meta in items}
    data = {name: inst for name, inst, _ in items}
    for set_name, names in SPLIT.assign_sets(manifest).items():
        out_dir = os.path.join(args.out_root, set_name)
        os.makedirs(out_dir, exist_ok=True)
        for name in names:
            with open(os.path.join(out_dir, f"{name}.json"), "w") as f:
                json.dump(data[name], f, indent=1)
        with open(os.path.join(out_dir, "manifest.json"), "w") as f:
            json.dump({n: manifest[n] for n in names}, f, indent=1)
        print(f"{set_name}: {len(names)} instances")
    print(f"{len(items)} instances ({sum(m['source'] != 'generated' for m in manifest.values())} converted)")
    for name, meta in manifest.items():
        print(f"  {name:22s} {meta['layout']:8s} overlap {meta['overlap_with_benchmark']:.2f}")


if __name__ == "__main__":
    main()
