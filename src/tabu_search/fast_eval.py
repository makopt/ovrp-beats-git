"""Faster distance access for the Tabu Search, with identical results.

A profile of TS-ML on instance 22 shows that about 70% of the time is spent in
Route.find_best_position, which reads every distance through the networkx graph
(problem.graph[i][j]['weight']). install() replaces that method by the same loop
reading a list-of-lists copy of the same weights. The floats, the order of the
positions and the comparisons are unchanged, so every decision of the search is
the same. route.py and tabu_improved.py are not modified, so the runs of the
final study stay reproducible without this module.
"""

from __future__ import annotations

import route as R

_original = R.Route.find_best_position


def _tables(problem):
    t = getattr(problem, "_fast_tables", None)
    if t is None:
        g = problem.graph
        n = max(g.nodes) + 1
        D = [[0.0] * n for _ in range(n)]
        for i, j, w in g.edges(data="weight"):
            D[i][j] = w
        cust = {v: d.get("demand") for v, d in g.nodes(data=True) if d.get("type") == "customer"}
        caps = {k: vt["capacity"] for k, vt in problem.vehicle_types.items()} \
            if isinstance(problem.vehicle_types, dict) else [vt["capacity"] for vt in problem.vehicle_types]
        t = problem._fast_tables = (D, cust, caps)
    return t


def find_best_position(self, node):
    D, cust, caps = _tables(self.problem)
    demand = cust.get(node)
    if demand is None or node in self.route:
        return None
    if self.demand + demand > caps[self.vehicle_type]:
        return None
    route = self.route
    depot = self.depot
    best_position = None
    min_increase = float('inf')
    n = len(route)
    if not route:
        return 0 if D[depot][node] < min_increase else None
    Dn = D[node]
    # position 0
    increase = D[depot][node] + Dn[route[0]] - D[depot][route[0]]
    if increase < min_increase:
        min_increase = increase
        best_position = 0
    for position in range(1, n):
        prev_node = route[position - 1]
        next_node = route[position]
        increase = D[prev_node][node] + Dn[next_node] - D[prev_node][next_node]
        if increase < min_increase:
            min_increase = increase
            best_position = position
    increase = D[route[-1]][node]
    if increase < min_increase:
        best_position = n
    return best_position


def install():
    R.Route.find_best_position = find_best_position


def uninstall():
    R.Route.find_best_position = _original
