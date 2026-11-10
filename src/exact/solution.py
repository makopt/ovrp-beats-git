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

    def __init__(self, problem: Problem, routes: List[Route] = None, objective_value: float = None, 
                 model_name: str = None, is_optimal: bool = False):
        self.problem = problem
        self.routes = []  # Improved by Claude Sonnet 4.5: Initialize empty, then add routes
        # Reason: Prevents duplicate aggregation if routes were added before __init__ was called
        self.total_cost = 0.0
        self.total_distance = 0.0
        self.total_demand = 0.0
        self.objective_value = 0.0
        self.computation_time = 0.0
        self.model_name = model_name  # Store which model was used (Model 4 or Model 5)
        self.is_optimal = is_optimal  # Store whether solution is optimal or just feasible
        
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
        Save solution to Excel file with beautiful formatting.

        Args:
            path (str): Path to the output Excel file (should end with .xlsx)
        """
        import pandas as pd
        from openpyxl import load_workbook
        from openpyxl.styles import Font, PatternFill, Alignment, Border, Side
        
        # Change extension to .xlsx if it's .txt
        if path.endswith('.txt'):
            path = path.replace('.txt', '.xlsx')
        
        # Create summary data
        summary_data = {
            'Metric': ['Total Cost', 'Total Distance', 'Total Demand', 'Number of Routes', 'Feasible'],
            'Value': [
                f"{self.total_cost:.3f}",
                f"{self.total_distance:.3f}",
                f"{self.total_demand:.0f}",
                len(self.routes),
                'Yes' if self.is_feasible() else 'No'
            ]
        }
        
        # Create route details
        route_data = []
        for i, route in enumerate(self.routes, 1):
            route_data.append({
                'Route #': i,
                'Depot': route.depot,
                'Vehicle Type': route.vehicle_type,
                'Route': ' → '.join(map(str, route.get_route())),
                'Distance': f"{route.distance:.3f}",
                'Demand': route.demand,
                'Cost': f"{route.cost:.3f}"
            })
        
        # Write to Excel
        with pd.ExcelWriter(path, engine='openpyxl') as writer:
            # Summary sheet
            pd.DataFrame(summary_data).to_excel(writer, sheet_name='Summary', index=False)
            
            # Routes sheet
            pd.DataFrame(route_data).to_excel(writer, sheet_name='Routes', index=False)
            
            # Style Summary sheet
            workbook = writer.book
            summary_sheet = writer.sheets['Summary']
            
            # Header styling - Green
            header_fill = PatternFill(start_color="70AD47", end_color="70AD47", fill_type="solid")
            header_font = Font(color="FFFFFF", bold=True, size=12)
            
            for cell in summary_sheet[1]:
                cell.fill = header_fill
                cell.font = header_font
                cell.alignment = Alignment(horizontal="center", vertical="center")
            
            # Data styling
            for row in summary_sheet.iter_rows(min_row=2, max_row=summary_sheet.max_row):
                row[0].font = Font(bold=True, size=11)
                row[0].alignment = Alignment(horizontal="left", vertical="center")
                row[1].alignment = Alignment(horizontal="center", vertical="center")
                
                # Highlight feasibility
                if row[0].value == 'Feasible':
                    if row[1].value == 'Yes':
                        row[1].fill = PatternFill(start_color="C6EFCE", end_color="C6EFCE", fill_type="solid")
                        row[1].font = Font(color="006100", bold=True)
                    else:
                        row[1].fill = PatternFill(start_color="FFC7CE", end_color="FFC7CE", fill_type="solid")
                        row[1].font = Font(color="9C0006", bold=True)
            
            # Adjust column widths
            summary_sheet.column_dimensions['A'].width = 20
            summary_sheet.column_dimensions['B'].width = 25
            
            # Style Routes sheet
            routes_sheet = writer.sheets['Routes']
            
            # Header styling - Blue
            route_header_fill = PatternFill(start_color="4472C4", end_color="4472C4", fill_type="solid")
            
            for cell in routes_sheet[1]:
                cell.fill = route_header_fill
                cell.font = header_font
                cell.alignment = Alignment(horizontal="center", vertical="center")
            
            # Data styling with alternating colors
            light_fill = PatternFill(start_color="E7E6E6", end_color="E7E6E6", fill_type="solid")
            white_fill = PatternFill(start_color="FFFFFF", end_color="FFFFFF", fill_type="solid")
            
            for idx, row in enumerate(routes_sheet.iter_rows(min_row=2, max_row=routes_sheet.max_row), start=2):
                fill = light_fill if idx % 2 == 0 else white_fill
                for cell in row:
                    cell.alignment = Alignment(horizontal="center", vertical="center")
                    cell.fill = fill
                    cell.border = Border(
                        left=Side(style='thin'),
                        right=Side(style='thin'),
                        top=Side(style='thin'),
                        bottom=Side(style='thin')
                    )
            
            # Auto-adjust column widths
            for column in routes_sheet.columns:
                max_length = max(len(str(cell.value or '')) for cell in column)
                routes_sheet.column_dimensions[column[0].column_letter].width = min(max_length + 2, 60)
        
        print(f"✅ Saved: solution for {self.problem.instance_name}")

    def visualize_all_routes(self, save_path: str = None):
        """
        Visualize all routes on the problem graph with professional styling.

        Args:
            save_path (str, optional): If specified, saves the figure to a file.
        """
        pos = {node: (self.problem.graph.nodes[node]['x'], self.problem.graph.nodes[node]['y'])
            for node in self.problem.graph.nodes}
        
        # Create a figure with professional styling
        fig, ax = plt.subplots(figsize=(16, 12), facecolor='white')
        ax.set_facecolor('#F8F9FA')  # Light gray background
        
        # Professional grid styling
        ax.grid(visible=True, linestyle='--', alpha=0.3, linewidth=0.8, color='#CCCCCC')
        ax.set_axisbelow(True)  # Grid behind elements

        # Set axis ranges with padding
        x_min, x_max = min(x for x, y in pos.values()), max(x for x, y in pos.values())
        y_min, y_max = min(y for x, y in pos.values()), max(y for x, y in pos.values())
        padding = max((x_max - x_min), (y_max - y_min)) * 0.08
        ax.set_xlim(x_min - padding, x_max + padding)
        ax.set_ylim(y_min - padding, y_max + padding)
        
        # Set professional tick styling
        step = max(3, int((x_max - x_min) / 15))
        ax.set_xticks([x for x in range(int(x_min) - 1, int(x_max) + 2, step)])
        ax.set_yticks([y for y in range(int(y_min) - 1, int(y_max) + 2, step)])
        ax.tick_params(labelsize=10, colors='#444444')

        # Draw depots and customers with professional styling
        depot_nodes = [n for n in self.problem.graph.nodes if self.problem.graph.nodes[n]['type'] == 'depot']
        customer_nodes = [n for n in self.problem.graph.nodes if self.problem.graph.nodes[n]['type'] == 'customer']

        # Draw depots as large diamonds with professional colors
        nx.draw_networkx_nodes(self.problem.graph, pos, nodelist=depot_nodes,
                            node_color='#E74C3C', node_shape='D', node_size=800,
                            edgecolors='#C0392B', linewidths=2.5, alpha=0.95)
        
        # Draw customers as circles with gradient effect
        nx.draw_networkx_nodes(self.problem.graph, pos, nodelist=customer_nodes,
                            node_color='#3498DB', node_size=600,
                            edgecolors='#2874A6', linewidths=2, alpha=0.9)

        # Draw routes with professional color palette
        # High-contrast, colorblind-friendly, professional colors
        colors = [
            '#FF6B35',  # Vibrant Orange
            '#004E89',  # Deep Blue
            '#27AE60',  # Emerald Green
            '#8E44AD',  # Rich Purple
            '#E67E22',  # Burnt Orange
            '#16A085',  # Teal
            '#C0392B',  # Dark Red
            '#2C3E50',  # Dark Gray-Blue
            '#F39C12',  # Golden Yellow
            '#9B59B6',  # Lavender
        ]
        
        # Professional edge styles with better visibility
        edges_types = ['solid', 'dashed', 'solid', 'dashed', 'solid', 'dashed', 'solid', 'dashed', 'solid', 'dashed']
        edge_widths = [3.0, 2.8, 3.2, 2.8, 3.0, 2.8, 3.2, 2.8, 3.0, 2.8]

        for idx, route in enumerate(self.routes):
            # Skip empty routes
            if not route.route:
                continue
                
            path = [route.depot] + route.route
            edges = [(path[i], path[i + 1]) for i in range(len(path) - 1)]
            
            # Use modulo to cycle through colors/styles if we have more vehicle types than colors
            vehicle_type = route.get_vehicle_type()
            color = colors[vehicle_type % len(colors)]
            edge_style = edges_types[vehicle_type % len(edges_types)]
            edge_width = edge_widths[vehicle_type % len(edge_widths)]
            
            # Draw edges with shadow effect for depth
            nx.draw_networkx_edges(self.problem.graph, pos, edgelist=edges,
                                edge_color='#CCCCCC',
                                style=edge_style,
                                width=edge_width + 1, alpha=0.3,
                                arrows=True, arrowsize=15, arrowstyle='->')
            
            nx.draw_networkx_edges(self.problem.graph, pos, edgelist=edges,
                                edge_color=color,
                                style=edge_style,
                                width=edge_width, alpha=0.85,
                                arrows=True, arrowsize=15, arrowstyle='-|>',
                                connectionstyle='arc3,rad=0.1')

        # Node labels with professional styling
        labels = {n: str(n) for n in self.problem.graph.nodes}
        
        # Depot labels in white
        depot_labels = {n: str(n) for n in depot_nodes}
        nx.draw_networkx_labels(self.problem.graph, pos, labels=depot_labels, 
                              font_size=11, font_color='white', font_weight='bold',
                              font_family='sans-serif')
        
        # Customer labels in white
        customer_labels = {n: str(n) for n in customer_nodes}
        nx.draw_networkx_labels(self.problem.graph, pos, labels=customer_labels,
                              font_size=9, font_color='white', font_weight='bold',
                              font_family='sans-serif')

        # Professional legend with detailed information
        legend_elements = [
            Patch(facecolor='#E74C3C', edgecolor='#C0392B', label='🏭 Depot', linewidth=2),
            Patch(facecolor='#3498DB', edgecolor='#2874A6', label='📍 Customer', linewidth=2),
        ]
        
        # Add legend entries only for vehicle types that are actually used
        used_vehicle_types = sorted(set(route.get_vehicle_type() for route in self.routes if route.route))
        for vt in used_vehicle_types:
            color = colors[vt % len(colors)]
            vt_info = self.problem.vehicle_types[vt]
            label = f"🚚 VT-{vt} │ Cap: {vt_info['capacity']} │ Cost: ${vt_info['fixed_cost']}"
            legend_elements.append(Patch(facecolor=color, edgecolor='black', label=label, linewidth=1))
        
        # Position legend with professional styling
        legend = ax.legend(handles=legend_elements, loc='upper left', 
                          fontsize=11, frameon=True, fancybox=True,
                          shadow=True, framealpha=0.95, edgecolor='#34495E',
                          title='Legend', title_fontsize=12)
        legend.get_frame().set_facecolor('#FFFFFF')
        legend.get_title().set_weight('bold')
        legend.get_title().set_color('#2C3E50')
        
        # Professional title with solution metrics
        # Display "Optimal" if solution is optimal, otherwise "Feasible" or "Infeasible"
        if self.is_optimal:
            optimality_status = "✓ Optimal"
        elif self.is_feasible():
            optimality_status = "✓ Feasible"
        else:
            optimality_status = "✗ Infeasible"
        
        # Include model name if available
        model_info = f"{self.model_name} │ " if self.model_name else ""
        
        title_text = (
            f"MDFSMOVRP Solution Visualization\n"
            f"{model_info}{self.problem.instance_name} │ {self.problem.original_name} │ "
            f"{len(self.routes)} Routes │ Cost: ${self.total_cost:.2f} │ {optimality_status}"
        )
        ax.set_title(title_text, fontsize=14, weight='bold', color='#2C3E50', 
                    pad=20, linespacing=1.5)
        
        # Add axis labels
        ax.set_xlabel('X Coordinate', fontsize=11, weight='bold', color='#34495E')
        ax.set_ylabel('Y Coordinate', fontsize=11, weight='bold', color='#34495E')
        
        # Add subtle border
        for spine in ax.spines.values():
            spine.set_edgecolor('#BDC3C7')
            spine.set_linewidth(1.5)
        
        plt.tight_layout()

        if save_path:
            # Save with high quality for presentations
            plt.savefig(save_path, dpi=300, bbox_inches='tight', 
                       facecolor='white', edgecolor='none',
                       format='png', metadata={'Software': 'MDFSMOVRP Solver'})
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
