"""
Route class for MDFSMOVRP (Multi-Depot Fleet Size and Mix Open Vehicle Routing Problem).

Author: Mahdi Khemakhem
Date: 21-04-2025
License: Free to use for personal or commercial projects.
"""

import problem as pb
import matplotlib.pyplot as plt
import networkx as nx
from copy import deepcopy

class Route:
    """
    Represents a route in a solution of the MDFSMOVRP.
    A route is a sequence of customer nodes visited by a specific vehicle, starting from a depot.
    """

    def __init__(self, problem: pb.Problem, depot: int, vehicle_type: int): 
        """
        Initialize a Route instance.

        Args:
            problem (Problem): The problem instance with graph and vehicle info.
            depot (int): ID of the depot node.
            vehicle_type (int): ID of the vehicle type assigned to this route.
        """
        self.problem = problem
        self.depot = depot
        self.vehicle_type = vehicle_type
        self.route = []  # List of customer nodes in the route
        self.distance = 0
        self.demand = 0
        self.fixed_cost = self.problem.vehicle_types[vehicle_type]['fixed_cost']
        self.variable_cost = 0
        self.cost = self.fixed_cost  # Starts with fixed cost only

    def update_vehicle_type(self, vehicle_type: int):
        """
        Update the vehicle type used for this route.

        Args:
            vehicle_type (int): New vehicle type ID.
        """
        self.vehicle_type = vehicle_type
        self.fixed_cost = self.problem.vehicle_types[vehicle_type]['fixed_cost']
        self.variable_cost = self.problem.vehicle_types[vehicle_type]['var_cost'] * self.distance
        self.cost = self.fixed_cost + self.variable_cost

    def update_depot(self, depot: int):
        """
        Update the depot used for this route.

        Args:
            depot (int): New depot node ID.
        """
        if self.route:
            self.distance -= self.problem.graph[self.depot][self.route[0]]['weight']
            self.distance += self.problem.graph[depot][self.route[0]]['weight']
        self.depot = depot
        self.variable_cost = self.problem.vehicle_types[self.vehicle_type]['var_cost'] * self.distance
        self.cost = self.fixed_cost + self.variable_cost

    def insert_node(self, node: int, position: int) -> bool:
        """
        Insert a customer node into the route at the specified position.

        Args:
            node (int): Node ID to insert.
            position (int): Index to insert the node at.

        Returns:
            bool: True if insertion succeeded, False otherwise.
        """
        # Ensure it's a customer and not already in the route
        if self.problem.graph.nodes[node]['type'] != 'customer' or node in self.route:
            print(f"Node {node} is not a valid customer or already in the route.")
            return False

        if not (0 <= position <= len(self.route)):
            print(f"Position {position} is out of valid range.")
            return False

        demand = self.problem.graph.nodes[node]['demand']
        if self.demand + demand > self.problem.vehicle_types[self.vehicle_type]['capacity']:
            # print(f"Cannot add node {node}: demand exceeds capacity.")
            return False

        # Distance adjustments based on position
        if not self.route:
            self.distance += self.problem.graph[self.depot][node]['weight']
        elif position == 0:
            self.distance -= self.problem.graph[self.depot][self.route[0]]['weight']
            self.distance += self.problem.graph[self.depot][node]['weight']
            self.distance += self.problem.graph[node][self.route[0]]['weight']
        elif position == len(self.route):
            self.distance += self.problem.graph[self.route[-1]][node]['weight']
        else:
            prev_node = self.route[position - 1]
            next_node = self.route[position]
            self.distance -= self.problem.graph[prev_node][next_node]['weight']
            self.distance += self.problem.graph[prev_node][node]['weight']
            self.distance += self.problem.graph[node][next_node]['weight']

        self.route.insert(position, node)
        self.demand += demand
        self.variable_cost = self.problem.vehicle_types[self.vehicle_type]['var_cost'] * self.distance
        self.cost = self.fixed_cost + self.variable_cost
        return True

    def remove_node(self, position: int):
        """
        Remove a customer node from the route.

        Args:
            position (int): Index of the node to remove.

        Returns:
            tuple: (True, node_id) if successful, (False, None) otherwise.
        """
        if not (0 <= position < len(self.route)):
            print(f"Invalid position {position}.")
            return False, None

        node = self.route[position]
        if self.problem.graph.nodes[node]['type'] != 'customer':
            print(f"Node {node} is not a customer.")
            return False, None

        demand = self.problem.graph.nodes[node]['demand']
        self.demand -= demand

        if len(self.route) == 1:
            self.distance = 0
        elif position == 0:
            self.distance -= self.problem.graph[self.depot][self.route[0]]['weight']
            self.distance -= self.problem.graph[self.route[0]][self.route[1]]['weight']
            self.distance += self.problem.graph[self.depot][self.route[1]]['weight']
        elif position == len(self.route) - 1:
            self.distance -= self.problem.graph[self.route[-2]][node]['weight']
        else:
            prev_node = self.route[position - 1]
            next_node = self.route[position + 1]
            self.distance -= self.problem.graph[prev_node][node]['weight']
            self.distance -= self.problem.graph[node][next_node]['weight']
            self.distance += self.problem.graph[prev_node][next_node]['weight']

        self.route.pop(position)
        self.variable_cost = self.problem.vehicle_types[self.vehicle_type]['var_cost'] * self.distance
        self.cost = self.fixed_cost + self.variable_cost
        return True, node
    
    def find_best_position(self, node: int) -> int:
        """
        Find the best position to insert a node that minimizes the increase in distance.

        Args:
            node (int): Node ID to insert.

        Returns:
            int: Best position index to insert the node, or None if insertion is not feasible.
        """
        # Improved by Claude Sonnet 4.5: Check feasibility once before loop
        # Reason: Avoids redundant feasibility checks inside the position loop, improving performance
        if self.problem.graph.nodes[node]['type'] != 'customer' or node in self.route:
            return None
        
        demand = self.problem.graph.nodes[node]['demand']
        if self.demand + demand > self.problem.vehicle_types[self.vehicle_type]['capacity']:
            return None
        
        best_position = None
        min_increase = float('inf')

        for position in range(len(self.route) + 1):
            increase = 0
            if not self.route:
                increase = self.problem.graph[self.depot][node]['weight']
            elif position == 0:
                increase = (self.problem.graph[self.depot][node]['weight'] +
                            self.problem.graph[node][self.route[0]]['weight'] -
                            self.problem.graph[self.depot][self.route[0]]['weight'])
            elif position == len(self.route):
                increase = self.problem.graph[self.route[-1]][node]['weight']
            else:
                prev_node = self.route[position - 1]
                next_node = self.route[position]
                increase = (self.problem.graph[prev_node][node]['weight'] +
                            self.problem.graph[node][next_node]['weight'] -
                            self.problem.graph[prev_node][next_node]['weight'])
            if increase < min_increase:
                min_increase = increase
                best_position = position

        return best_position

    def find_geni_positions(self, node: int) -> list:
        """
        Find insertion positions ranked by GENI heuristic (geometric proximity).

        For each consecutive pair (u, v) on the route, score the slot between them
        by the sum of distances from node to u and node to v. Lower is better.

        Args:
            node (int): Customer node ID to insert.

        Returns:
            list: Position indices sorted best-first, or empty if infeasible.
        """
        if self.problem.graph.nodes[node]['type'] != 'customer' or node in self.route:
            return []

        demand = self.problem.graph.nodes[node]['demand']
        if self.demand + demand > self.problem.vehicle_types[self.vehicle_type]['capacity']:
            return []

        scored_positions = []
        graph = self.problem.graph

        for position in range(len(self.route) + 1):
            if not self.route:
                score = graph[self.depot][node]['weight']
            elif position == 0:
                score = graph[self.depot][node]['weight'] + graph[node][self.route[0]]['weight']
            elif position == len(self.route):
                score = graph[self.route[-1]][node]['weight']
            else:
                prev_node = self.route[position - 1]
                next_node = self.route[position]
                score = (graph[prev_node][node]['weight'] +
                         graph[node][next_node]['weight'])

            scored_positions.append((score, position))

        scored_positions.sort(key=lambda x: x[0])
        return [pos for _, pos in scored_positions]
    
    def is_feasible(self) -> bool:
        """
        Check whether the current route satisfies capacity and max route length constraints.

        Returns:
            bool: True if feasible, False otherwise.
        """
        capacity_ok = self.demand <= self.problem.vehicle_types[self.vehicle_type]['capacity']
        distance_ok = self.distance <= self.problem.max_length
        return capacity_ok and distance_ok

    def clear(self):
        """
        Clear the current route (customers only), resetting cost, demand, and distance.
        """
        self.route.clear()
        self.distance = 0
        self.demand = 0
        self.variable_cost = 0
        self.cost = self.fixed_cost  # Reset to fixed cost only
    
    def contains_node(self, node: int) -> bool:
        """
        Check whether the given node is in the route.

        Args:
            node (int): Node ID.

        Returns:
            bool: True if in route, else False.
        """
        return node in self.route
    
    def copy(self, new_problem=None):
        """
        Create a deep copy of this route instance.

        Args:
            new_problem (Problem, optional): Use a different problem instance. Improved by Claude Sonnet 4.5.

        Returns:
            Route: A new identical Route object.
        """
        # Improved by Claude Sonnet 4.5: Allow copying to different problem instance
        # Reason: Enables route copying across problem instances for matheuristics and adaptive search methods
        prob = new_problem if new_problem else self.problem
        new_route = Route(prob, self.depot, self.vehicle_type)
        new_route.route = self.route.copy()
        new_route.distance = self.distance
        new_route.demand = self.demand
        new_route.fixed_cost = self.fixed_cost
        new_route.variable_cost = self.variable_cost
        new_route.cost = self.cost
        return new_route

    def plot(self, save_path=None):
        """
        Plot this route on the problem graph.

        Args:
            save_path (str, optional): Path to save the plot image. If None, display interactively.
        """
        pos = {node: (self.problem.graph.nodes[node]['x'], self.problem.graph.nodes[node]['y'])
            for node in self.problem.graph.nodes}
        
        plt.figure(figsize=(10, 8))
        
        # Draw full graph in light gray
        nx.draw_networkx_edges(self.problem.graph, pos, edge_color='lightgray')
        nx.draw_networkx_nodes(self.problem.graph, pos,
                            node_color='lightgray', node_size=200)
        
        # Draw route edges
        path = [self.depot] + self.route
        for i in range(len(path) - 1):
            u, v = path[i], path[i + 1]
            nx.draw_networkx_edges(self.problem.graph, pos, edgelist=[(u, v)], edge_color='red', width=2)

        # Highlight route nodes
        nx.draw_networkx_nodes(self.problem.graph, pos,
                            nodelist=path, node_color='blue', node_size=300)
        nx.draw_networkx_labels(self.problem.graph, pos)

        plt.title(f"Route from depot {self.depot} with vehicle {self.vehicle_type}")
        plt.axis('off')
        
        if save_path:
            plt.savefig(save_path)
        else:
            plt.show()

    def get_route(self) -> list:
        """
        Get the route as a list of node IDs.

        Returns:
            list: List of node IDs in the route.
        """
        return [self.depot] + self.route
    
    def get_cost(self) -> float:
        """
        Get the total cost of the route.

        Returns:
            float: Total cost of the route.
        """
        return self.cost
    
    def get_distance(self) -> float:
        """
        Get the total distance of the route.

        Returns:
            float: Total distance of the route.
        """
        return self.distance
    
    def get_demand(self) -> int:
        """
        Get the total demand of the route.

        Returns:
            int: Total demand of the route.
        """
        return self.demand
    
    def get_fixed_cost(self) -> float:
        """
        Get the fixed cost of the route.

        Returns:
            float: Fixed cost of the route.
        """
        return self.fixed_cost
    
    def get_variable_cost(self) -> float:
        """
        Get the variable cost of the route.

        Returns:
            float: Variable cost of the route.
        """
        return self.variable_cost
    
    def get_vehicle_type(self) -> int:
        """
        Get the vehicle type used for this route.

        Returns:
            int: Vehicle type ID.
        """
        return self.vehicle_type
    
    def get_depot(self) -> int:
        """
        Get the depot used for this route.

        Returns:
            int: Depot node ID.
        """
        return self.depot
    
    def get_route_length(self) -> int:
        """
        Get the length of the route (number of nodes).

        Returns:
            int: Length of the route.
        """
        return len(self.route)
    
    def get_route_as_string(self) -> str:
        """
        Get the route as a string representation.

        Returns:
            str: String representation of the route.
        """
        return " -> ".join(map(str, self.get_route()))
    
    def get_route_as_dict(self) -> dict:
        """
        Get the route as a dictionary representation.

        Returns:
            dict: Dictionary representation of the route.
        """
        return {
            "depot": self.depot,
            "vehicle_type": self.vehicle_type,
            "route": self.route
        }
    
    def __str__(self):
        """
        String representation of the route.
        """
        route_str = f"Depot: {self.depot}, Vehicle Type: {self.vehicle_type}, Route: {self.route}"
        return route_str
    
    def __len__(self):
        """
        Get the number of nodes in the route.
        
        Returns:
            int: Number of nodes in the route.
        """
        return len(self.route)

    def __getitem__(self, index):
        """
        Get a node from the route by index.

        Args:
            index (int): Index of the node to get.

        Returns:
            int: Node ID at the specified index.
        """
        return self.route[index]
    
    # Improved by Claude Sonnet 4.5: Add equality and hash methods
    # Reason: Enables route comparison with == and use in sets/dicts for duplicate detection and efficient lookups
    def __eq__(self, other):
        """
        Check if two routes are equal.
        
        Args:
            other: Another Route object.
            
        Returns:
            bool: True if routes are equal, False otherwise.
        """
        if not isinstance(other, Route):
            return False
        return (self.depot == other.depot and 
                self.vehicle_type == other.vehicle_type and
                self.route == other.route)
    
    def __hash__(self):
        """
        Return hash of the route for use in sets/dicts.
        
        Returns:
            int: Hash value.
        """
        return hash((self.depot, self.vehicle_type, tuple(self.route)))