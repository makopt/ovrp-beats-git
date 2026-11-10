from problem import Problem
from route import Route
from solution import Solution

class SavingsAlgorithm:
    """
    Clarke-Wright Savings algorithm as a class for MDFSMOVRP.
    Usage: SavingsAlgorithm().solve(problem)
    """

    def __init__(self, problem: Problem):
        self.problem = problem

    def compute_savings(self, depot: int) -> list:
        customers = [n for n in self.problem.graph.nodes if self.problem.graph.nodes[n]['type'] == 'customer']
        savings = []
        for i in customers:
            for j in customers:
                if i != j:
                    dij = self.problem.graph[i][j]['weight']
                    did = self.problem.graph[depot][i]['weight']
                    djd = self.problem.graph[depot][j]['weight']
                    s = did + djd - dij
                    savings.append((i, j, s))
        return sorted(savings, key=lambda x: x[2], reverse=True)

    def solve(self) -> Solution:
        solution = Solution(self.problem)
        customers = [n for n in self.problem.graph.nodes if self.problem.graph.nodes[n]['type'] == 'customer']
        depots = [n for n in self.problem.graph.nodes if self.problem.graph.nodes[n]['type'] == 'depot']

        # Initialize one route per customer
        routes = {}
        for c in customers:
            best_vehicle = None
            best_cost = float('inf')
            best_depot = None
            for depot in depots:
                for vtype, vehicle in self.problem.vehicle_types.items():
                    if self.problem.graph.nodes[c]['demand'] > vehicle['capacity']:
                        continue
                    dist = self.problem.graph[depot][c]['weight']
                    if dist > self.problem.max_length:
                        continue
                    cost = vehicle['fixed_cost'] + vehicle['var_cost'] * dist
                    if cost < best_cost:
                        best_cost = cost
                        best_vehicle = vtype
                        best_depot = depot
            route = Route(self.problem, best_depot, best_vehicle)
            route.insert_node(c, 0)
            routes[c] = route

        # Apply savings
        for depot in depots:
            savings = self.compute_savings(depot)
            for i, j, _ in savings:
                if i not in routes or j not in routes or i == j:
                    continue

                r1 = routes[i]
                r2 = routes[j]

                # Make sure they share the same depot and vehicle type
                if r1.depot != r2.depot or r1.vehicle_type != r2.vehicle_type:
                    continue

                # Merge r2 into r1 if i is at end of r1 and j at start of r2
                if r1.route[-1] == i and r2.route[0] == j:
                    merged = r1.route + r2.route
                    new_demand = r1.demand + r2.demand
                    if new_demand > self.problem.vehicle_types[r1.vehicle_type]['capacity']:
                        continue

                    # Build merged route
                    temp_route = Route(self.problem, r1.depot, r1.vehicle_type)
                    for node in merged:
                        temp_route.insert_node(node, len(temp_route.route))

                    if temp_route.distance <= self.problem.max_length:
                        routes[i] = temp_route
                        del routes[j]

        # Finalize solution
        for route in routes.values():
            solution.add_route(route)

        return solution

