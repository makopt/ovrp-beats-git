"""
Problem class for MDFSMOVRP (Multi-Depot Fleet Size and Mix Open Vehicle Routing Problem).

Author: Mahdi Khemakhem
Date: 21-04-2025
License: Free to use for personal or commercial projects.
"""

import os
import json
import networkx as nx
import matplotlib.pyplot as plt
from matplotlib.patches import Patch


class Problem:
    """
    Represents an MDFSMOVRP problem instance, including depots, customers,
    vehicle types, and the complete routing graph.
    """

    def __init__(self, filename: str, original_name: str):
        """Initialize an empty problem structure."""
        self.instance_name = filename
        self.original_name = original_name
        self.graph = nx.DiGraph()
        self.vehicle_types = {}
        self.num_vehicle_types = 0
        self.max_length = 0
        self.num_customers = 0
        self.num_depots = 0
        # Improved by Claude Sonnet 4.5: Add caching for expensive lookups
        # Reason: Avoids repeated O(n) filtering of graph nodes when accessing customers/depots multiple times
        self._customers = None
        self._depots = None

    def load_instance(self, filename: str):
        """
        Load problem data from a JSON file and build the graph.

        Args:
            filename (str): Path to the JSON instance file.
        """
        with open(filename, 'r') as f:
            data = json.load(f)

        # Load vehicle types with 0-based integer keys
        self.vehicle_types = {
            i: {
                'capacity': data['vehicle_capacities'][i],
                'fixed_cost': data['fixed_costs'][i],
                'var_cost': data['variable_costs'][i]
            }
            for i in range(len(data['vehicle_capacities']))
        }
        self.num_vehicle_types = len(self.vehicle_types)

        self.num_customers = data['num_customers']
        self.num_depots = data['num_depots']
        self.max_length = data['max_route_length']

        # Add depots (IDs: 0, 1, ..., num_depots-1)
        for i, depot in enumerate(data['depots']):
            self.graph.add_node(i, type='depot', x=depot['x'], y=depot['y'])

        # Add customers (IDs: num_depots, ..., num_depots + num_customers - 1)
        base_id = self.num_depots
        for i, cust in enumerate(data['customers']):
            cust_id = base_id + i
            self.graph.add_node(cust_id, type='customer', x=cust['x'], y=cust['y'], demand=cust['demand'])

        # Add edges with weights as Euclidean distances
        for i in self.graph.nodes:
            for j in self.graph.nodes:
                if i == j or (self.graph.nodes[i]['type'] == 'customer' and self.graph.nodes[j]['type'] == 'depot'):
                    distance = 0.0
                else:
                    distance = self.euclidean_distance(i, j)
                self.graph.add_edge(i, j, weight=distance)
        
        # Improved by Claude Sonnet 4.5: Validate loaded instance
        # Reason: Catches malformed instances early with clear error messages instead of cryptic failures later
        if self.num_customers == 0:
            raise ValueError("Instance must have at least one customer")
        if self.num_depots == 0:
            raise ValueError("Instance must have at least one depot")
        if self.num_vehicle_types == 0:
            raise ValueError("Instance must have at least one vehicle type")

    def euclidean_distance(self, i: int, j: int) -> float:
        """
        Calculate the Euclidean distance between two graph nodes.

        Args:
            i (int): Source node ID.
            j (int): Target node ID.

        Returns:
            float: Euclidean distance.
        """
        xi, yi = self.graph.nodes[i]['x'], self.graph.nodes[i]['y']
        xj, yj = self.graph.nodes[j]['x'], self.graph.nodes[j]['y']
        return ((xi - xj) ** 2 + (yi - yj) ** 2) ** 0.5

    # Improved by Claude Sonnet 4.5: Add cached properties for customers and depots
    # Improved by Claude Sonnet 4.5: Cached property for efficient customer lookups
    # Reason: Prevents O(n) filtering on every access - critical for metaheuristics that query customers thousands of times
    @property
    def customers(self):
        """Return list of customer nodes (cached for performance)."""
        if self._customers is None:
            self._customers = [n for n in self.graph.nodes if self.graph.nodes[n]['type'] == 'customer']
        return self._customers
    
    # Improved by Claude Sonnet 4.5: Cached property for efficient depot lookups
    # Reason: Prevents O(n) filtering on every access - critical for metaheuristics that query depots thousands of times
    @property
    def depots(self):
        """Get list of depot node IDs (cached)."""
        if self._depots is None:
            self._depots = [n for n in self.graph.nodes 
                           if self.graph.nodes[n]['type'] == 'depot']
        return self._depots

    def print_summary(self):
        """
        Print a summary of the instance including vehicle types and graph stats.
        """
        print(f"Number of depots       : {self.num_depots}")
        print(f"Number of customers    : {self.num_customers}")
        print(f"Max route length       : {self.max_length}")
        print(f"Number of vehicle types: {self.num_vehicle_types}")
        print("Vehicle types:")
        for v_id, info in self.vehicle_types.items():
            print(f"  Type {v_id}: Capacity={info['capacity']}, "
                  f"Fixed={info['fixed_cost']}, Variable={info['var_cost']}")
        print(f"Graph: {len(self.graph.nodes)} nodes, {len(self.graph.edges)} edges")

    def print_graph(self):
        """
        Print the graph structure, including node details and edge weights.
        """
        print("Graph nodes:")
        for node in self.graph.nodes:
            ntype = self.graph.nodes[node]['type']
            if ntype == 'customer':
                demand = self.graph.nodes[node].get('demand', '?')
                print(f"  {node} (Type: customer, Demand: {demand})")
            else:
                print(f"  {node} (Type: depot)")

        print("Graph edges:")
        for u, v, data in self.graph.edges(data=True):
            print(f"  {u} -> {v} (Weight: {data['weight']:.2f})")

    def visualize(self, instance_name="instance", original_name="original.txt", save_dir="."):
        """
        Visualize the instance with depots and customers, labeled and styled.

        Args:
            instance_name (str): Name used to save the output PNG file.
            original_name (str): Original file name to display in the legend.
            save_dir (str): Directory to save the figure in.
        """
        pos = {node: (self.graph.nodes[node]['x'], self.graph.nodes[node]['y']) for node in self.graph.nodes}

        plt.figure(figsize=(12, 10))
        nx.draw_networkx_edges(self.graph, pos, edge_color='lightgray')

        # Identify nodes dynamically based on type
        depots = [n for n in self.graph.nodes if self.graph.nodes[n]['type'] == 'depot']
        customers = [n for n in self.graph.nodes if self.graph.nodes[n]['type'] == 'customer']

        nx.draw_networkx_nodes(self.graph, pos, nodelist=depots,
                               node_color='red', node_shape='s', node_size=500)
        nx.draw_networkx_nodes(self.graph, pos, nodelist=customers,
                               node_color='blue', node_size=500)

        labels = {}
        for node in self.graph.nodes:
            if self.graph.nodes[node]['type'] == 'customer':
                demand = self.graph.nodes[node].get('demand', '?')
                labels[node] = f"{node}\n({int(demand)})"
            else:
                labels[node] = f"{node}"

        nx.draw_networkx_labels(self.graph, pos, labels=labels, font_color='white', font_size=9)

        legend_elements = [
            Patch(facecolor='red', edgecolor='red', label='Depot'),
            Patch(facecolor='blue', edgecolor='blue', label='Customer (Demand)'),
            Patch(facecolor='white', edgecolor='black', label=f"Original name: {original_name}")
        ]
        plt.legend(handles=legend_elements, loc='upper right')
        plt.title(f"MDFSMOVRP - {instance_name}")
        plt.axis('off')
        plt.tight_layout()

        output_path = os.path.join(save_dir, f"{instance_name}.png")
        plt.savefig(output_path)
        plt.close()

    # Improved by Claude Sonnet 4.5: Added method to get distance matrix
    # Reason: Provides convenient access to all distances at once for algorithms that need full matrix
    def get_distance_matrix(self):
        """
        Return the distance matrix as a nested dictionary.
        Returns:
            dict: {i: {j: distance}} for all i, j in graph
        """
        return {i: {j: self.graph[i][j]['weight'] for j in self.graph.nodes} 
                for i in self.graph.nodes}

    @staticmethod
    def load_name_mapping(mapping_path: str) -> dict:
        """
        Load instance name mapping from a mapping file.

        Args:
            mapping_path (str): Path to the mapping file.

        Returns:
            dict: Mapping of new instance names (without extension) to original filenames.
        """
        name_map = {}
        with open(mapping_path, 'r') as f:
            for line in f:
                if '->' in line:
                    original, new = line.strip().split('->')
                    original = original.strip()
                    new = os.path.splitext(new.strip())[0]
                    name_map[new] = original
        return name_map