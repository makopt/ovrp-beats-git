"""HILS-RVRP of Penna et al. (2019) for the MDFSMOVRP.

Reimplementation of the hybrid iterated local search with randomized variable neighbourhood
descent and set partitioning of

  P.H.V. Penna, A. Subramanian, L.S. Ochi, T. Vidal, C. Prins (2019). A hybrid heuristic for a
  broad class of vehicle routing problems with heterogeneous fleet. Annals of Operations
  Research 273, 5-74 (Algorithms 1-3, Sections 4.1-4.3),

with the construction, RVND and perturbations of its ILS-RVND core,

  P.H.V. Penna, A. Subramanian, L.S. Ochi (2013). An iterated local search heuristic for the
  heterogeneous fleet vehicle routing problem. Journal of Heuristics 19, 201-232
  (Algorithms 2-7, Sections 5.1-5.3).

The attributes used here are those of the paper: unlimited fleet of several types (FSM), multiple
depots and open routes (the arc back to the depot costs nothing). Adaptations, all forced by the
problem or by the information available, are listed in ADAPTATIONS below and in the paper.
"""
from __future__ import annotations

import math
import random
import time

import numpy as np

ADAPTATIONS = [
    "open routes: a route is the path depot, c1, ..., cm, and its length has no return arc",
    "maximum route length H checked in every move, like the capacity",
    "initial fleet: one vehicle of each type, each at a random depot; vehicles added during the "
    "construction get a random type and a random depot",
    "fleet update: one empty vehicle of each type at each depot (Penna et al. 2019, multiple depots)",
    "ShiftDepot moves a route to another depot with the same visit order; SwapDepot exchanges the "
    "depots of two routes of different depots",
    "Merge perturbation: a random route whose type is not the largest is appended to the route that "
    "gives the cheapest merged route, served by the smallest feasible type",
    "route pool: every route of every local optimum, the cheapest route kept for each customer set "
    "(the gap filter of Subramanian et al. 2013 is not specified in the two papers)",
    "set partitioning: Gurobi, one thread, 30 s, warm start from the best solution; an improved "
    "solution is improved by RVND and the model is solved again (Algorithm 3), without the MIP "
    "callback and without the fleet-fixing constraint of RGapmax",
    "time limit: the search stops at the first of 30 restarts or the time budget, then solves the "
    "set-partitioning model with the remaining time",
]

GAMMAS = [round(0.05 * i, 2) for i in range(35)]   # {0.00, 0.05, ..., 1.70}


class Instance:
    def __init__(self, d):
        self.nd = d["num_depots"]
        self.n = d["num_customers"]
        pts = [(p["x"], p["y"]) for p in d["depots"]] + [(p["x"], p["y"]) for p in d["customers"]]
        xy = np.array(pts, float)
        self.D = np.sqrt(((xy[:, None, :] - xy[None, :, :]) ** 2).sum(-1))
        self.Dl = self.D.tolist()
        self.q = [0.0] * self.nd + [float(c["demand"]) for c in d["customers"]]
        self.Q = [float(x) for x in d["vehicle_capacities"]]
        self.F = [float(x) for x in d["fixed_costs"]]
        self.A = [float(x) for x in d["variable_costs"]]
        self.H = float(d["max_route_length"])
        self.K = len(self.Q)
        self.customers = list(range(self.nd, self.nd + self.n))
        self.depots = list(range(self.nd))


class Route:
    __slots__ = ("dep", "t", "c", "load", "length", "uid")
    _next = 0

    def __init__(self, dep, t, c, inst):
        self.dep, self.t, self.c = dep, t, list(c)
        Route._next += 1
        self.uid = Route._next
        self.refresh(inst)

    def refresh(self, inst):
        Dl, q = inst.Dl, inst.q
        self.load = sum(q[x] for x in self.c)
        L, prev = 0.0, self.dep
        for x in self.c:
            L += Dl[prev][x]; prev = x
        self.length = L

    def cost(self, inst):
        return 0.0 if not self.c else inst.F[self.t] + inst.A[self.t] * self.length


def path_len(inst, dep, seq):
    Dl, L, prev = inst.Dl, 0.0, dep
    for x in seq:
        L += Dl[prev][x]; prev = x
    return L


def rcost(inst, t, length, empty=False):
    return 0.0 if empty else inst.F[t] + inst.A[t] * length


class Solution:
    def __init__(self, inst, routes):
        self.inst = inst
        self.routes = [r for r in routes]

    def cost(self):
        return sum(r.cost(self.inst) for r in self.routes)

    def nonempty(self):
        return [r for r in self.routes if r.c]

    def copy(self):
        inst = self.inst
        rs = []
        for r in self.routes:
            x = Route.__new__(Route)
            x.dep, x.t, x.c, x.load, x.length, x.uid = r.dep, r.t, list(r.c), r.load, r.length, r.uid
            rs.append(x)
        return Solution(inst, rs)

    def update_fleet(self):
        """Exactly one empty vehicle of each type at each depot."""
        inst = self.inst
        keep, seen = [], set()
        for r in self.routes:
            if r.c:
                keep.append(r)
            elif (r.dep, r.t) not in seen:
                seen.add((r.dep, r.t)); keep.append(r)
        for d in inst.depots:
            for t in range(inst.K):
                if (d, t) not in seen:
                    keep.append(Route(d, t, [], inst))
        self.routes = keep

    def export(self):
        return [{"depot": r.dep, "vehicle_type": r.t, "customers": list(r.c)} for r in self.routes if r.c]


# ---------------------------------------------------------------------------
# construction (Penna et al. 2013, Algorithms 3-5)
# ---------------------------------------------------------------------------

def construct(inst, rng):
    while True:
        routes = [Route(rng.choice(inst.depots), t, [], inst) for t in range(inst.K)]
        CL = list(inst.customers)
        rng.shuffle(CL)
        for r in routes:                       # each route gets a random seed customer
            if not CL:
                break
            k = CL.pop()
            if inst.q[k] <= inst.Q[r.t] and inst.Dl[r.dep][k] <= inst.H:
                r.c.append(k); r.refresh(inst)
            else:
                CL.insert(0, k)
        crit = rng.choice(("MCFIC", "NFIC"))
        strat = rng.choice(("SIS", "PIS"))
        gamma = rng.choice(GAMMAS)
        ok = _insert_all(inst, routes, CL, crit, strat, gamma, rng)
        if ok:
            s = Solution(inst, routes)
            s.update_fleet()
            return s


def _best_insertion(inst, r, k, crit, gamma):
    """Cheapest position of k in r: (g, pos) or None if infeasible."""
    if r.load + inst.q[k] > inst.Q[r.t] + 1e-9:
        return None
    Dl, dep, c = inst.Dl, r.dep, r.c
    best = None
    path = [dep] + c
    for pos in range(len(c) + 1):          # insert after path[pos]
        i = path[pos]
        j = path[pos + 1] if pos + 1 < len(path) else None
        add = Dl[i][k] + (Dl[k][j] - Dl[i][j] if j is not None else 0.0)
        if r.length + add > inst.H + 1e-9:
            continue
        if crit == "MCFIC":
            g = add - gamma * Dl[dep][k]          # open route: c_k0 = 0
        else:                                     # NFIC: distance to the customer it follows
            if pos == 0 and c:
                continue
            g = Dl[i][k]
        if best is None or g < best[0]:
            best = (g, pos)
    return best


def _insert_all(inst, routes, CL, crit, strat, gamma, rng):
    guard = 0
    while CL:
        guard += 1
        if guard > 10 * inst.n + 100:
            return False
        progress = False
        if strat == "SIS":
            for r in routes:
                if not CL:
                    break
                cand = None
                for k in CL:
                    b = _best_insertion(inst, r, k, crit, gamma)
                    if b and (cand is None or b[0] < cand[0]):
                        cand = (b[0], b[1], k)
                if cand:
                    _, pos, k = cand
                    r.c.insert(pos, k); r.refresh(inst); CL.remove(k); progress = True
        else:
            cand = None
            for r in routes:
                for k in CL:
                    b = _best_insertion(inst, r, k, crit, gamma)
                    if b and (cand is None or b[0] < cand[0]):
                        cand = (b[0], b[1], k, r)
            if cand:
                _, pos, k, r = cand
                r.c.insert(pos, k); r.refresh(inst); CL.remove(k); progress = True
        if CL and not progress:
            routes.append(Route(rng.choice(inst.depots), rng.randrange(inst.K), [], inst))
    return True


# ---------------------------------------------------------------------------
# inter-route neighbourhoods (Penna et al. 2013 Section 5.2.2, 2019 Section 4.2.1)
# ---------------------------------------------------------------------------

def _replace(inst, r, i, j, seg):
    """Length of r after replacing customers c[i:j] by seg (i <= j)."""
    Dl, c = inst.Dl, r.c
    a = r.dep if i == 0 else c[i - 1]
    b = c[j] if j < len(c) else None
    L = r.length
    # remove old part
    if i < j:
        L -= Dl[a][c[i]]
        for x in range(i, j - 1):
            L -= Dl[c[x]][c[x + 1]]
        if b is not None:
            L -= Dl[c[j - 1]][b]
    elif b is not None:
        L -= Dl[a][b]
    # add new part
    if seg:
        L += Dl[a][seg[0]]
        for x in range(len(seg) - 1):
            L += Dl[seg[x]][seg[x + 1]]
        if b is not None:
            L += Dl[seg[-1]][b]
    elif b is not None:
        L += Dl[a][b]
    return L


def _feas(inst, t, load, length):
    return load <= inst.Q[t] + 1e-9 and length <= inst.H + 1e-9


def _segments(c, size):
    for i in range(len(c) - size + 1):
        yield i, c[i:i + size]


def nb_shift_swap(inst, s, k1, k2, dirty):
    """Shift(k1,0) and Swap(k1,k2) with k1, k2 in {0,1,2}; both orientations of pairs."""
    best = (-1e-7, None)
    routes = s.routes
    q = inst.q
    for r1 in routes:
        if len(r1.c) < k1:
            continue
        c1o = r1.cost(inst)
        for r2 in routes:
            if r2 is r1 or len(r2.c) < k2:
                continue
            if not (r1.uid in dirty or r2.uid in dirty):
                continue
            if k2 == 0 and not r2.c and (k1 == 0):
                continue
            c2o = r2.cost(inst)
            for i, segA in _segments(r1.c, k1):
                lA = sum(q[x] for x in segA)
                nl2_base = r2.load + lA
                if k2 == 0 and nl2_base > inst.Q[r2.t] + 1e-9:
                    continue
                L1 = _replace(inst, r1, i, i + k1, []) if k2 == 0 else None
                orientsA = [segA] if k1 < 2 else [segA, segA[::-1]]
                if k2 == 0:
                    e1 = len(r1.c) == k1
                    cost1 = rcost(inst, r1.t, L1, e1)
                    if L1 > inst.H + 1e-9:
                        continue
                    for pos in range(len(r2.c) + 1):
                        for sa in orientsA:
                            L2 = _replace(inst, r2, pos, pos, sa)
                            if L2 > inst.H + 1e-9:
                                continue
                            d = cost1 + rcost(inst, r2.t, L2) - c1o - c2o
                            if d < best[0]:
                                best = (d, ("ss", r1, i, i + k1, [], r2, pos, pos, sa))
                else:
                    for j, segB in _segments(r2.c, k2):
                        lB = sum(q[x] for x in segB)
                        n1 = r1.load - lA + lB
                        n2 = r2.load - lB + lA
                        if n1 > inst.Q[r1.t] + 1e-9 or n2 > inst.Q[r2.t] + 1e-9:
                            continue
                        orientsB = [segB] if k2 < 2 else [segB, segB[::-1]]
                        for sb in orientsB:
                            L1 = _replace(inst, r1, i, i + k1, sb)
                            if L1 > inst.H + 1e-9:
                                continue
                            co1 = rcost(inst, r1.t, L1)
                            for sa in orientsA:
                                L2 = _replace(inst, r2, j, j + k2, sa)
                                if L2 > inst.H + 1e-9:
                                    continue
                                d = co1 + rcost(inst, r2.t, L2) - c1o - c2o
                                if d < best[0]:
                                    best = (d, ("ss", r1, i, i + k1, sb, r2, j, j + k2, sa))
            if k1 == k2:
                pass
    return best


def nb_two_opt_star(inst, s, dirty):
    """Exchange of the tails of two routes (Cross of Penna et al. 2013, 2-opt* of 2019)."""
    best = (-1e-7, None)
    Dl, q = inst.Dl, inst.q
    rs = [r for r in s.routes if r.c]
    for x, r1 in enumerate(rs):
        pre1 = [0.0]
        for v in r1.c:
            pre1.append(pre1[-1] + q[v])
        for r2 in rs[x + 1:]:
            if not (r1.uid in dirty or r2.uid in dirty):
                continue
            pre2 = [0.0]
            for v in r2.c:
                pre2.append(pre2[-1] + q[v])
            c0 = r1.cost(inst) + r2.cost(inst)
            p1 = [r1.dep] + r1.c
            p2 = [r2.dep] + r2.c
            # prefix lengths
            L1p = [0.0]
            for a in range(1, len(p1)):
                L1p.append(L1p[-1] + Dl[p1[a - 1]][p1[a]])
            L2p = [0.0]
            for a in range(1, len(p2)):
                L2p.append(L2p[-1] + Dl[p2[a - 1]][p2[a]])
            for a in range(len(p1)):            # keep p1[0..a], append tail of r2 after b
                for b in range(len(p2)):
                    if a == len(p1) - 1 and b == len(p2) - 1:
                        continue
                    if a == 0 and b == 0:
                        continue
                    n1 = pre1[a] + (r2.load - pre2[b])
                    n2 = pre2[b] + (r1.load - pre1[a])
                    if n1 > inst.Q[r1.t] + 1e-9 or n2 > inst.Q[r2.t] + 1e-9:
                        continue
                    t1 = L2p[-1] - L2p[b + 1] if b + 1 < len(p2) else 0.0
                    t2 = L1p[-1] - L1p[a + 1] if a + 1 < len(p1) else 0.0
                    nl1 = L1p[a] + (Dl[p1[a]][p2[b + 1]] + t1 if b + 1 < len(p2) else 0.0)
                    nl2 = L2p[b] + (Dl[p2[b]][p1[a + 1]] + t2 if a + 1 < len(p1) else 0.0)
                    if nl1 > inst.H + 1e-9 or nl2 > inst.H + 1e-9:
                        continue
                    e1 = a == 0 and b + 1 >= len(p2)
                    e2 = b == 0 and a + 1 >= len(p1)
                    d = rcost(inst, r1.t, nl1, e1) + rcost(inst, r2.t, nl2, e2) - c0
                    if d < best[0]:
                        best = (d, ("tail", r1, a, r2, b))
    return best


def nb_k_shift(inst, s, dirty):
    """Consecutive customers of r1 moved to the end of a cheaper route r2 (possibly empty)."""
    best = (-1e-7, None)
    Dl, q = inst.Dl, inst.q
    for r1 in s.routes:
        if not r1.c:
            continue
        c1o = r1.cost(inst)
        for r2 in s.routes:
            if r2 is r1 or r2.t >= r1.t:
                continue
            if not (r1.uid in dirty or r2.uid in dirty):
                continue
            c2o = r2.cost(inst)
            last = r2.c[-1] if r2.c else r2.dep
            m = len(r1.c)
            for i in range(m):
                load, inner = 0.0, 0.0
                for j in range(i, m):
                    load += q[r1.c[j]]
                    if j > i:
                        inner += Dl[r1.c[j - 1]][r1.c[j]]
                    if r2.load + load > inst.Q[r2.t] + 1e-9:
                        break
                    L2 = r2.length + Dl[last][r1.c[i]] + inner
                    L1 = _replace(inst, r1, i, j + 1, [])
                    if L2 > inst.H + 1e-9 or L1 > inst.H + 1e-9:
                        continue
                    d = rcost(inst, r1.t, L1, i == 0 and j == m - 1) + rcost(inst, r2.t, L2) - c1o - c2o
                    if d < best[0]:
                        best = (d, ("kshift", r1, i, j + 1, r2))
    return best


def nb_shift_depot(inst, s, dirty):
    best = (-1e-7, None)
    for r in s.routes:
        if not r.c or r.uid not in dirty:
            continue
        for d in inst.depots:
            if d == r.dep:
                continue
            L = r.length - inst.Dl[r.dep][r.c[0]] + inst.Dl[d][r.c[0]]
            if L > inst.H + 1e-9:
                continue
            delta = inst.A[r.t] * (L - r.length)
            if delta < best[0]:
                best = (delta, ("depot", r, d))
    return best


def nb_swap_depot(inst, s, dirty):
    best = (-1e-7, None)
    rs = [r for r in s.routes if r.c]
    Dl = inst.Dl
    for x, r1 in enumerate(rs):
        for r2 in rs[x + 1:]:
            if r1.dep == r2.dep or not (r1.uid in dirty or r2.uid in dirty):
                continue
            L1 = r1.length - Dl[r1.dep][r1.c[0]] + Dl[r2.dep][r1.c[0]]
            L2 = r2.length - Dl[r2.dep][r2.c[0]] + Dl[r1.dep][r2.c[0]]
            if L1 > inst.H + 1e-9 or L2 > inst.H + 1e-9:
                continue
            delta = inst.A[r1.t] * (L1 - r1.length) + inst.A[r2.t] * (L2 - r2.length)
            if delta < best[0]:
                best = (delta, ("swapdepot", r1, r2))
    return best


def apply_move(inst, s, mv):
    kind = mv[0]
    if kind == "ss":
        _, r1, i, j, sb, r2, k, l, sa = mv
        segA = r1.c[i:j]
        segB = r2.c[k:l]
        r1.c[i:j] = sb
        r2.c[k:l] = sa
        del segA, segB
        changed = [r1, r2]
    elif kind == "tail":
        _, r1, a, r2, b = mv
        t1 = r1.c[a:]
        t2 = r2.c[b:]
        r1.c = r1.c[:a] + t2
        r2.c = r2.c[:b] + t1
        changed = [r1, r2]
    elif kind == "kshift":
        _, r1, i, j, r2 = mv
        seg = r1.c[i:j]
        del r1.c[i:j]
        r2.c.extend(seg)
        changed = [r1, r2]
    elif kind == "depot":
        _, r, d = mv
        r.dep = d
        changed = [r]
    else:
        _, r1, r2 = mv
        r1.dep, r2.dep = r2.dep, r1.dep
        changed = [r1, r2]
    for r in changed:
        r.refresh(inst)
    return changed


# ---------------------------------------------------------------------------
# intra-route neighbourhoods (Penna et al. 2013 Section 5.2.3)
# ---------------------------------------------------------------------------

def _intra_best(inst, r, kind):
    c = r.c
    m = len(c)
    if m < 2:
        return None
    best_len, best_seq = r.length - 1e-9, None
    dep = r.dep
    if kind in ("reins", "or2", "or3"):
        k = {"reins": 1, "or2": 2, "or3": 3}[kind]
        for i in range(m - k + 1):
            seg = c[i:i + k]
            rest = c[:i] + c[i + k:]
            for p in range(len(rest) + 1):
                if p == i:
                    continue
                seq = rest[:p] + seg + rest[p:]
                L = path_len(inst, dep, seq)
                if L < best_len:
                    best_len, best_seq = L, seq
    elif kind == "2opt":
        for i in range(m - 1):
            for j in range(i + 1, m):
                seq = c[:i] + c[i:j + 1][::-1] + c[j + 1:]
                L = path_len(inst, dep, seq)
                if L < best_len:
                    best_len, best_seq = L, seq
    else:   # exchange
        for i in range(m - 1):
            for j in range(i + 1, m):
                seq = list(c)
                seq[i], seq[j] = seq[j], seq[i]
                L = path_len(inst, dep, seq)
                if L < best_len:
                    best_len, best_seq = L, seq
    if best_seq is None or best_len > inst.H + 1e-9:
        return None
    return best_seq


def intra_route_search(inst, r, rng):
    NL = ["reins", "or2", "or3", "2opt", "exch"]
    while NL:
        kind = rng.choice(NL)
        seq = _intra_best(inst, r, kind)
        if seq is not None:
            r.c = seq; r.refresh(inst)
        else:
            NL.remove(kind)


INTER = ["shift10", "shift20", "swap11", "swap21", "swap22", "2optstar", "kshift", "shiftdepot", "swapdepot"]


def rvnd(inst, s, rng, deadline):
    """Algorithm 6 of Penna et al. (2013), with the neighbourhood status of Section 5.2.1."""
    s.update_fleet()
    dirty = {nb: {r.uid for r in s.routes} for nb in INTER}
    if inst.nd == 1:
        NLall = [x for x in INTER if "depot" not in x]
    else:
        NLall = list(INTER)
    NL = list(NLall)
    while NL:
        if time.time() > deadline:
            break
        nb = rng.choice(NL)
        dset = dirty[nb]
        if nb == "shift10":
            d, mv = nb_shift_swap(inst, s, 1, 0, dset)
        elif nb == "shift20":
            d, mv = nb_shift_swap(inst, s, 2, 0, dset)
        elif nb == "swap11":
            d, mv = nb_shift_swap(inst, s, 1, 1, dset)
        elif nb == "swap21":
            d, mv = nb_shift_swap(inst, s, 2, 1, dset)
        elif nb == "swap22":
            d, mv = nb_shift_swap(inst, s, 2, 2, dset)
        elif nb == "2optstar":
            d, mv = nb_two_opt_star(inst, s, dset)
        elif nb == "kshift":
            d, mv = nb_k_shift(inst, s, dset)
        elif nb == "shiftdepot":
            d, mv = nb_shift_depot(inst, s, dset)
        else:
            d, mv = nb_swap_depot(inst, s, dset)
        if mv is not None:
            before = {r.uid for r in s.routes}
            changed = apply_move(inst, s, mv)
            for r in changed:
                if r.c:
                    intra_route_search(inst, r, rng)
            s.update_fleet()
            # modified routes and routes created by the fleet update are examined again
            new_ids = {r.uid for r in changed} | ({r.uid for r in s.routes} - before)
            for k in INTER:
                dirty[k] |= new_ids
            NL = list(NLall)
        else:
            dirty[nb] = set()
            NL.remove(nb)
    return s


# ---------------------------------------------------------------------------
# perturbations (Penna et al. 2013 Section 5.3, 2019 Section 4.3)
# ---------------------------------------------------------------------------

def _rand_count(v, rng):
    return max(1, int(round(rng.choice([0.1 * x for x in range(5, 16)]) * v)))


def _try_swap(inst, s, rng, shift=False):
    rs = s.nonempty()
    if len(rs) < 2:
        return False
    for _ in range(50):
        r1, r2 = rng.sample(rs, 2)
        i = rng.randrange(len(r1.c)); j = rng.randrange(len(r2.c))
        a, b = r1.c[i], r2.c[j]
        n1 = r1.load - inst.q[a] + inst.q[b]
        n2 = r2.load - inst.q[b] + inst.q[a]
        if n1 > inst.Q[r1.t] + 1e-9 or n2 > inst.Q[r2.t] + 1e-9:
            continue
        c1, c2 = list(r1.c), list(r2.c)
        if shift:     # Shift(1,1): each customer goes to a random position of the other route
            c1.pop(i); c2.pop(j)
            c1.insert(rng.randrange(len(c1) + 1), b)
            c2.insert(rng.randrange(len(c2) + 1), a)
        else:
            c1[i], c2[j] = b, a
        if path_len(inst, r1.dep, c1) > inst.H + 1e-9 or path_len(inst, r2.dep, c2) > inst.H + 1e-9:
            continue
        r1.c, r2.c = c1, c2
        r1.refresh(inst); r2.refresh(inst)
        return True
    return False


def perturb_multiple(inst, s, rng, shift):
    v = len(s.nonempty())
    for _ in range(_rand_count(v, rng)):
        _try_swap(inst, s, rng, shift)


def perturb_split(inst, s, rng):
    v = len(s.nonempty())
    for _ in range(rng.randint(1, max(1, v))):
        cands = [r for r in s.nonempty() if r.t > 0]
        if not cands:
            return
        r = rng.choice(cands)
        rest = list(r.c)
        new = []
        tries = 0
        while rest:
            tries += 1
            u = rng.randrange(r.t) if tries < 20 * len(r.c) + 20 else r.t
            nr = Route(r.dep, u, [], inst)
            while rest and nr.load + inst.q[rest[0]] <= inst.Q[u] + 1e-9 and \
                    path_len(inst, nr.dep, nr.c + [rest[0]]) <= inst.H + 1e-9:
                nr.c.append(rest.pop(0)); nr.refresh(inst)
            if not nr.c:       # the next customer does not fit type u: try again with another type
                if u == r.t or all(inst.q[rest[0]] > inst.Q[x] for x in range(r.t)):
                    nr = Route(r.dep, r.t, [rest.pop(0)], inst)
                else:
                    continue
            new.append(nr)
        s.routes.remove(r)
        s.routes.extend(new)


def perturb_merge(inst, s, rng):
    rs = s.nonempty()
    cands = [r for r in rs if r.t < inst.K - 1]
    if not cands or len(rs) < 2:
        return
    r = rng.choice(cands)
    best = None
    for r2 in rs:
        if r2 is r or r.load + r2.load > inst.Q[-1] + 1e-9:
            continue
        for first, second in ((r2, r), (r, r2)):
            seq = first.c + second.c
            L = path_len(inst, first.dep, seq)
            if L > inst.H + 1e-9:
                continue
            t = next(x for x in range(inst.K) if inst.Q[x] >= r.load + r2.load - 1e-9)
            saving = rcost(inst, t, L) - r.cost(inst) - r2.cost(inst)
            if best is None or saving < best[0]:
                best = (saving, first, second, seq, t)
    if best is None:
        return
    _, first, second, seq, t = best
    s.routes.remove(first); s.routes.remove(second)
    s.routes.append(Route(first.dep, t, seq, inst))


def perturb(inst, s, rng):
    p = rng.choice(("mswap", "mshift", "split", "merge"))
    if p == "mswap":
        perturb_multiple(inst, s, rng, False)
    elif p == "mshift":
        perturb_multiple(inst, s, rng, True)
    elif p == "split":
        perturb_split(inst, s, rng)
    else:
        perturb_merge(inst, s, rng)
    s.update_fleet()
    return p


# ---------------------------------------------------------------------------
# set partitioning (Penna et al. 2019, Algorithm 3)
# ---------------------------------------------------------------------------

def add_to_pool(inst, pool, s):
    for r in s.nonempty():
        key = frozenset(r.c)
        c = r.cost(inst)
        if key not in pool or c < pool[key][0] - 1e-9:
            pool[key] = (c, r.dep, r.t, list(r.c))


def solve_sp(inst, pool, best, time_limit):
    import gurobipy as gp
    keys = list(pool)
    env = gp.Env(empty=True)
    env.setParam("OutputFlag", 0)
    env.start()
    m = gp.Model(env=env)
    m.Params.Threads = 1
    m.Params.TimeLimit = max(1.0, time_limit)
    x = m.addVars(len(keys), vtype=gp.GRB.BINARY, obj=[pool[k][0] for k in keys])
    cover = {c: [] for c in inst.customers}
    for idx, k in enumerate(keys):
        for c in k:
            cover[c].append(idx)
    for c, lst in cover.items():
        m.addConstr(gp.quicksum(x[i] for i in lst) == 1)
    inbest = {frozenset(r.c) for r in best.nonempty()}
    for idx, k in enumerate(keys):
        x[idx].Start = 1.0 if k in inbest else 0.0
    m.optimize()
    status = m.Status
    out = None
    if m.SolCount > 0:
        routes = []
        for idx, k in enumerate(keys):
            if x[idx].X > 0.5:
                c, dep, t, seq = pool[k]
                routes.append(Route(dep, t, seq, inst))
        out = Solution(inst, routes)
    stats = {"pool": len(keys), "status": int(status), "sec": round(m.Runtime, 3)}
    m.dispose(); env.dispose()
    return out, stats


def sp_phase(inst, pool, best, rng, deadline, sp_max=30.0):
    """Algorithm 3: solve, improve the result by RVND, repeat while it improves."""
    stats = []
    while True:
        tl = min(sp_max, deadline - time.time())
        if tl < 0.5:
            break
        sol, st = solve_sp(inst, pool, best, tl)
        stats.append(st)
        if sol is None or sol.cost() >= best.cost() - 1e-6:
            break
        sol.update_fleet()
        sol = rvnd(inst, sol, rng, deadline)
        add_to_pool(inst, pool, sol)
        if sol.cost() < best.cost() - 1e-6:
            best = sol.copy()
            st["improved"] = True
        else:
            break
    return best, stats


# ---------------------------------------------------------------------------
# HILS-RVRP (Penna et al. 2019, Algorithms 1-2)
# ---------------------------------------------------------------------------

def hils(inst, seed, budget_s, ims=30, beta=5, n_large=150):
    rng = random.Random(seed)
    t0 = time.time()
    deadline = t0 + budget_s
    ils_deadline = t0 + 0.9 * budget_s
    pool = {}
    best, best_t = None, 0.0
    restarts, ils_iters, sp_stats, pert_count = 0, 0, [], {}
    for it in range(ims):
        if time.time() > ils_deadline:
            break
        s = construct(inst, rng)
        v = len(s.nonempty())
        max_iter_ils = inst.n + beta * v
        s = rvnd(inst, s, rng, ils_deadline)
        add_to_pool(inst, pool, s)
        sbest = s.copy()
        k = 0
        while k <= max_iter_ils and time.time() < ils_deadline:
            sp_ = sbest.copy()
            p = perturb(inst, sp_, rng)
            pert_count[p] = pert_count.get(p, 0) + 1
            sp_ = rvnd(inst, sp_, rng, ils_deadline)
            add_to_pool(inst, pool, sp_)
            ils_iters += 1
            if sp_.cost() < sbest.cost() - 1e-6:
                sbest = sp_.copy(); k = 0
            else:
                k += 1
        restarts += 1
        if best is None or sbest.cost() < best.cost() - 1e-6:
            best = sbest.copy(); best_t = time.time() - t0
        last = (it == ims - 1) or time.time() > ils_deadline
        if inst.n >= n_large or last:
            nb, st = sp_phase(inst, pool, best, rng, deadline if last else min(deadline, time.time() + 30.0))
            sp_stats += st
            if nb.cost() < best.cost() - 1e-6:
                best = nb; best_t = time.time() - t0
    if not sp_stats:
        nb, st = sp_phase(inst, pool, best, rng, deadline)
        sp_stats += st
        if nb.cost() < best.cost() - 1e-6:
            best = nb; best_t = time.time() - t0
    return {"solution": best, "cost": best.cost(), "time_to_best_s": round(best_t, 3),
            "restarts": restarts, "ils_iterations": ils_iters, "sp": sp_stats,
            "perturbations": pert_count, "pool_size": len(pool)}
