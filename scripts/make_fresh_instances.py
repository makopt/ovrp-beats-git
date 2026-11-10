#!/usr/bin/env python3
"""The two fresh sets of new instances, fresh_a (f001-f030) and fresh_b (e001-e030).

The generator functions of make_new_instances.py are used unchanged. A drawn instance that
shares more than 5% of its customer locations with 01-24, with one of the 100 instances of
the tuning, held-out and development sets, with an excluded set or with an instance already
accepted is drawn again. The number of draws of each instance is kept in the manifest.

Usage (from any directory):
    python3 scripts/make_fresh_instances.py --set fresh_a                              # seed 2027
    python3 scripts/make_fresh_instances.py --set fresh_b --exclude fresh_a            # seed 2029
    python3 scripts/make_fresh_instances.py --set fresh_b --exclude fresh_a --out-root /tmp/check
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C                   # noqa: E402
import make_new_instances as MI      # noqa: E402

SEEDS = {"fresh_a": 2027, "fresh_b": 2029}
PREFIX = {"fresh_a": "f", "fresh_b": "e"}


def stage2_locations(extra_dirs=()):
    """Customer locations of the 100 instances and of the excluded sets."""
    dirs = [C.SET_DIRS[s] for s in ("tuning", "held_out", "development")] + list(extra_dirs)
    locs = []
    for f in [g for d in dirs for g in sorted(glob.glob(os.path.join(d, "*.json")))]:
        if f.endswith("manifest.json"):
            continue
        d = json.load(open(f))
        locs.append({(c["x"], c["y"]) for c in d["customers"]})
    return locs


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--set", default="fresh_a", choices=("fresh_a", "fresh_b"))
    ap.add_argument("--n", type=int, default=30)
    ap.add_argument("--seed", type=int, default=None, help="default: 2027 for fresh_a, 2029 for fresh_b")
    ap.add_argument("--exclude", default="", help="comma list of other sets whose locations are excluded")
    ap.add_argument("--out-root", default=C.INSTANCES_DIR)
    args = ap.parse_args()
    args.seed = SEEDS[args.set] if args.seed is None else args.seed
    args.prefix = PREFIX[args.set]
    bench = MI.benchmark_locations()
    stage2 = stage2_locations([C.SET_DIRS[x] for x in args.exclude.split(",") if x])
    out_dir = os.path.join(args.out_root, args.set)
    os.makedirs(out_dir, exist_ok=True)
    manifest = {}
    # Same plan as MI.generated (30% lattice, random sizes 50-250, depot counts), one random
    # stream. A drawn instance that shares more than 5% of its locations with 01-24, with a
    # stage-2 instance or with an instance already accepted here is drawn again.
    rng = random.Random(args.seed)
    n_lattice = round(0.3 * args.n)
    plans = [("lattice", None, m) for m in [2 + k % 8 for k in range(n_lattice)]]
    sizes = [50 + round(k * 200 / max(1, args.n - n_lattice - 1)) for k in range(args.n - n_lattice)]
    plans += [("random", n, 2 + k % 5) for k, n in enumerate(sizes)]
    accepted = []
    for k, (layout, n, m) in enumerate(plans, 1):
        draws = 0
        while True:
            draws += 1
            if layout == "random":
                depots, cust_l, q, h, par = MI.gen_random(rng, n, m)
            else:
                depots, cust_l, q, h, par = MI.gen_lattice(rng, m)
            cust = {(float(x), float(y)) for x, y, _ in cust_l}
            ov1 = MI.max_overlap(cust_l, bench)
            ov2 = max(len(cust & s) / len(cust) for s in stage2 + accepted)
            if ov1 <= MI.MAX_OVERLAP and ov2 <= MI.MAX_OVERLAP:
                break
        accepted.append(cust)
        inst = MI.instance(depots, cust_l, q, h)
        new = f"{args.prefix}{k:03d}-nC{len(cust_l)}-nD{len(depots)}"
        meta = {"source": "generated", "layout": layout, "group": new, "seed": args.seed, "draws": draws,
                "overlap_with_benchmark": round(ov1, 4), "overlap_with_stage2_or_final": round(ov2, 4),
                "q_orig": q, **par}
        with open(os.path.join(out_dir, f"{new}.json"), "w") as f:
            json.dump(inst, f, indent=1)
        manifest[new] = meta
    with open(os.path.join(out_dir, "manifest.json"), "w") as f:
        json.dump(manifest, f, indent=1)
    for n, m in manifest.items():
        print(f"{n:20s} {m['layout']:8s} draws {m['draws']} bench {m['overlap_with_benchmark']:.3f} "
              f"stage2/final {m['overlap_with_stage2_or_final']:.3f}")


if __name__ == "__main__":
    main()
