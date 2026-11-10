"""
Solution class for MDFSMOVRP (Multi-Depot Fleet Size and Mix Open Vehicle Routing Problem).

Author: Mahdi Khemakhem
Date: 21-04-2025
License: Free to use for personal or commercial projects.
"""

import matplotlib.pyplot as plt
import networkx as nx
from matplotlib.patches import Patch
from route import Route
from problem import Problem
from typing import List

class Solution:
    """
    Represents a full solution to the MDFSMOVRP problem.
    A solution consists of a list of routes, each starting from a depot,
    using a specific vehicle type, and ending at the last visited customer.
    """

    def __init__(self, problem: Problem, routes: List[Route] = None, objective_value: float = None):
        self.problem = problem
        self.routes = []  # Improved by Claude Sonnet 4.5: Initialize empty, then add routes
        # Reason: Prevents duplicate aggregation if routes were added before __init__ was called
        self.total_cost = 0.0
        self.total_distance = 0.0
        self.total_demand = 0.0
        self.objective_value = 0.0
        self.computation_time = 0.0
        
        # Improved by Claude Sonnet 4.5: Add routes via add_route to maintain consistency
        # Reason: Ensures totals are correctly calculated instead of being set to stale initial values
        if routes is not None:
            for route in routes:
                self.add_route(route)
        
        # Override objective value if provided (for exact solver results)
        if objective_value is not None:
            self.objective_value = objective_value

    def compute_objective(self) -> float:
        """
        Compute the objective value of the solution as the total cost of all routes.
        This matches the MILP objective: sum of fixed vehicle costs and variable travel costs.
        Ensures route.distance and route.variable_cost are recalculated for each route.
        Returns:
            float: The computed objective value.
        """
        # Improved by Claude Sonnet 4.5: Recalculate all metrics, not just objective_value
        # Reason: Previously only updated objective_value, leaving total_cost/distance/demand stale and inconsistent
        total_cost = 0.0
        total_distance = 0.0
        total_demand = 0.0
        
        for route in self.routes:
            # Recalculate distance: depot to first customer, then between customers
            distance = 0.0
            if route.route:
                distance += route.problem.graph[route.depot][route.route[0]]['weight']
                for i in range(len(route.route) - 1):
                    distance += route.problem.graph[route.route[i]][route.route[i+1]]['weight']
            route.distance = distance
            route.variable_cost = route.problem.vehicle_types[route.vehicle_type]['var_cost'] * route.distance
            route.cost = route.fixed_cost + route.variable_cost
            
            total_cost += route.cost
            total_distance += route.distance
            total_demand += route.demand
        
        self.total_cost = total_cost
        self.total_distance = total_distance
        self.total_demand = total_demand
        self.objective_value = total_cost
        return self.objective_value
    
    def add_route(self, route: Route):
        """Add a route to the solution and update aggregates."""
        self.routes.append(route)
        self.total_cost += route.get_cost()
        self.total_distance += route.get_distance()
        self.total_demand += route.get_demand()
        self.objective_value = self.total_cost  # Improved by Claude Sonnet 4.5: Keep in sync
        # Reason: Ensures objective_value stays synchronized with total_cost for consistency

    # Improved by Claude Sonnet 4.5: Add helper method to recalculate all totals
    # Reason: Provides convenient way to refresh aggregates after manual route modifications
    def _recalculate_totals(self):
        """Internal helper to recalculate all aggregate totals from routes."""
        self.total_cost = sum(r.get_cost() for r in self.routes)
        self.total_distance = sum(r.get_distance() for r in self.routes)
        self.total_demand = sum(r.get_demand() for r in self.routes)
        self.objective_value = self.total_cost

    # Improved by Claude Sonnet 4.5: Add method to remove empty routes
    # Reason: Cleans up solutions after route merging or customer removal operations
    def remove_empty_routes(self):
        """Remove routes with no customers and recalculate totals."""
        self.routes = [r for r in self.routes if len(r.route) > 0]
        self._recalculate_totals()

    def get_routes(self) -> List[Route]:
        return self.routes

    def is_feasible(self) -> bool:
        visited = set()
        for route in self.routes:
            if not route.is_feasible():
                return False
            for customer in route.route:
                if customer in visited:
                    return False
                visited.add(customer)

        # Check if the route length is less than or equal to the max route length
        for route in self.routes:
            if route.get_distance() > self.problem.max_length:
                return False
        return True

    def get_total_cost(self) -> float:
        return self.total_cost

    def get_total_distance(self) -> float:
        return self.total_distance

    def get_total_demand(self) -> float:
        return self.total_demand

    def get_customers_served(self) -> set:
        customers = set()
        for route in self.routes:
            customers.update(route.route)
        return customers

    def to_dict(self) -> dict:
        return {
            "total_cost": self.total_cost,
            "total_distance": self.total_distance,
            "total_demand": self.total_demand,
            "num_routes": len(self.routes),
            "routes": [r.get_route_as_dict() for r in self.routes]
        }

    def save_to_file(self, path: str):
        """
        Save a human-readable summary of the solution to a file.

        Args:
            path (str): Path to the output text file.
        """
        with open(path, 'w') as f:
            f.write(str(self))
        print(f"✅ Saved: solution for {self.problem.instance_name}")

    def visualize_all_routes(self, save_path: str = None):
        """
        Visualize all routes on the problem graph.

        Args:
            save_path (str, optional): If specified, saves the figure to a file.
        """
        pos = {node: (self.problem.graph.nodes[node]['x'], self.problem.graph.nodes[node]['y'])
            for node in self.problem.graph.nodes}
        # Create a figure with a grid
        plt.figure(figsize=(12, 10))
        plt.grid(visible=True, linestyle='--', alpha=0.5)  # Add a grid to the plot

         # Set tighter grid steps
        x_min, x_max = min(x for x, y in pos.values()), max(x for x, y in pos.values())
        y_min, y_max = min(y for x, y in pos.values()), max(y for x, y in pos.values())
        step = 3  # Adjust this value to make the grid tighter or looser
        plt.xticks(ticks=[x for x in range(int(x_min) - 1, int(x_max) + 2, step)])
        plt.yticks(ticks=[y for y in range(int(y_min) - 1, int(y_max) + 2, step)])

        # Draw depots and customers
        depot_nodes = [n for n in self.problem.graph.nodes if self.problem.graph.nodes[n]['type'] == 'depot']
        customer_nodes = [n for n in self.problem.graph.nodes if self.problem.graph.nodes[n]['type'] == 'customer']

        nx.draw_networkx_nodes(self.problem.graph, pos, nodelist=depot_nodes,
                            node_color='red', node_shape='s', node_size=500)
        nx.draw_networkx_nodes(self.problem.graph, pos, nodelist=customer_nodes,
                            node_color='black', node_size=500)

        # Draw routes with different colors
        colors = ['orange', 'gray', 'darkgreen', 'purple', 'darkblue']
        edges_types = ['solid', 'dashed', 'dotted', 'dashdot', 'solid']

        for idx, route in enumerate(self.routes):
            path = [route.depot] + route.route
            edges = [(path[i], path[i + 1]) for i in range(len(path) - 1)]
            nx.draw_networkx_edges(self.problem.graph, pos, edgelist=edges,
                                edge_color=colors[route.get_vehicle_type()],
                                style=edges_types[route.get_vehicle_type()],
                                width=2, alpha=0.7)

        # Node labels
        labels = {n: str(n) for n in self.problem.graph.nodes}
        nx.draw_networkx_labels(self.problem.graph, pos, labels=labels, font_size=8, font_color='white')

        # Legend (for vehicle types using different colors and shapes)
        legend_elements = [
            Patch(facecolor='red', edgecolor='red', label='Depot'),
            Patch(facecolor='black', edgecolor='black', label='Customer'),
            Patch(facecolor='orange', edgecolor='orange', label='Vehicle Type 0'),
            Patch(facecolor='gray', edgecolor='gray', label='Vehicle Type 1'),
            Patch(facecolor='darkgreen', edgecolor='darkgreen', label='Vehicle Type 2'),
            Patch(facecolor='purple', edgecolor='purple', label='Vehicle Type 3'),
            Patch(facecolor='darkblue', edgecolor='darkblue', label='Vehicle Type 4'),
        ]
        #plt.legend(handles=legend_elements, loc='upper left', bbox_to_anchor=(1, 1), fontsize=8)
        plt.legend(handles=legend_elements, loc='lower left', fontsize=10, frameon=True)
        # print the name of the instance and its original name in the title 
        plt.title(f"MDFSMOVRP Solution - {self.problem.instance_name} (Original: {self.problem.original_name})", fontsize=14, pad=-20)
        #plt.title("MDFSMOVRP Solution - Route Visualization with Grid", fontsize=14, pad=-20)
        plt.axis('on')  # Keep the axis visible
        plt.tight_layout()

        if save_path:
            plt.savefig(save_path)
        else:
            plt.show()
        plt.close()
        print(f"🖼️  Plotted: solution for {self.problem.instance_name}") 

    def __str__(self):
        summary = (
            f"Solution Summary:\n"
            f"  Routes: {len(self.routes)}\n"
            f"  Total Cost: {self.total_cost:.3f}\n"
            f"  Total Distance: {self.total_distance:.3f}\n"
            f"  Total Demand: {self.total_demand}\n"
            f"  Feasible: {'Yes' if self.is_feasible() else 'No'}\n"
        )
        for i, route in enumerate(self.routes):
            summary += f"  - Route {i + 1}, VT {route.get_vehicle_type()}: {route.get_route_as_string()} (Cost: {route.get_cost():.3f})\n"
        return summary
    
    # Improved by Claude Sonnet 4.5: Add iterator support
    # Reason: Enables Pythonic iteration (for route in solution:) and indexing (solution[0]) for cleaner code
    def __iter__(self):
        """Iterate over routes."""
        return iter(self.routes)
    
    def __len__(self):
        """Return number of routes."""
        return len(self.routes)
    
    def __getitem__(self, index):
        """Get route by index."""
        return self.routes[index]
