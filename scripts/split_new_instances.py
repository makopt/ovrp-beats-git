#!/usr/bin/env python3
"""Split rule of the 100 new instances into the tuning, held-out and development sets.

The rule was fixed before any run on the new instances.
1. Instances that share customer locations (the converted Cordeau instances p08-p11) form one
   group, and every other instance is its own group.
2. The groups are sorted by layout and size, and every fifth group (positions 2, 7, 12, ...) is
   held out. The other groups form the development pool.
3. The development pool is sorted by layout, size and name, and every fourth instance goes to
   the tuning set. The others form the development set.

make_new_instances.py applies this rule when it writes instances/tuning, instances/held_out and
instances/development. Run this file to print the split of the instances currently on disk:
    python3 scripts/split_new_instances.py
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def split(manifest):
    """Groups, held-out groups and the fold of each development group (steps 1-2)."""
    groups = {}
    for name, meta in manifest.items():
        groups.setdefault(meta["group"], []).append(name)

    def key(g):
        names = groups[g]
        return (manifest[names[0]]["layout"], max(int(n.split("-")[1][2:]) for n in names), g)
    order = sorted(groups, key=key)
    hold = [g for k, g in enumerate(order) if k % 5 == 2]
    dev = [g for k, g in enumerate(order) if k % 5 != 2]
    folds = {g: k % 5 for k, g in enumerate(dev)}
    return groups, hold, folds


def assign_sets(manifest):
    """Set of each of the 100 instances: {"tuning": [...], "held_out": [...], "development": [...]}."""
    groups, hold, folds = split(manifest)
    key = lambda n: (manifest[n]["layout"], int(n.split("-")[1][2:]), n)
    pool = sorted((n for n in manifest if manifest[n]["group"] in folds), key=key)
    held = sorted((n for n in manifest if manifest[n]["group"] in hold), key=key)
    tuning = pool[::4]
    return {"tuning": tuning, "held_out": held, "development": [n for n in pool if n not in tuning]}


def main():
    import common as C
    man = {}
    for s in ("tuning", "held_out", "development"):
        man.update(C.read_manifest(s))
    sets = assign_sets(man)
    for s, names in sets.items():
        on_disk = sorted(C.read_manifest(s))
        print(f"{s:12s} {len(names):3d} instances, same as instances/{s}: {sorted(names) == on_disk}")


if __name__ == "__main__":
    main()
