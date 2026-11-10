"""
Gurobi-based MILP model for solving the MDFSMOVRP (Multi-Depot Fleet Size and Mix Open Vehicle Routing Problem).
Inspired from the Models 4 and 5 of the work of Lahyani, Rahma, Leandro C. Coelho, and Jacques Renaud. 
"Alternative formulations and improved bounds for the multi-depot fleet size and mix vehicle routing problem." 
OR Spectrum 40, no. 1 (2018): 125-157. 
The two models are formally described in the file models.tex.

Author: Mahdi Khemakhem
Date: October 31, 2025
License: Free to use for personal or commercial projects.
"""

import gurobipy as gp
from gurobipy import GRB
from problem import Problem
from solution import Solution
from route import Route
import numpy as np
import math
import os
import time
from typing import Optional, List, Dict, Any

# ===========================
# STATUS CODE MAPPING
# ===========================
status_dict = {
    GRB.LOADED: "LOADED",                    # Model loaded
    GRB.OPTIMAL: "OPTIMAL",                  # Optimal solution found
    GRB.SUBOPTIMAL: "SUBOPTIMAL",            # Suboptimal solution found
    GRB.INFEASIBLE: "INFEASIBLE",            # Infeasible solution
    GRB.INF_OR_UNBD: "INF_OR_UNBD",          # Infeasible or unbounded solution
    GRB.UNBOUNDED: "UNBOUNDED",              # Unbounded solution
    GRB.CUTOFF: "CUTOFF",                    # Objective cutoff reached
    GRB.ITERATION_LIMIT: "ITERATION_LIMIT",  # Maximum number of iterations reached
    GRB.NODE_LIMIT: "NODE_LIMIT",            # Maximum number of nodes reached
    GRB.TIME_LIMIT: "TIME_LIMIT",            # Maximum time limit reached
    GRB.SOLUTION_LIMIT: "SOLUTION_LIMIT",    # Maximum number of solutions reached
    GRB.INTERRUPTED: "INTERRUPTED",          # Solution interrupted
    GRB.NUMERIC: "NUMERIC",                  # Numerical issues
    GRB.USER_OBJ_LIMIT: "USER_OBJ_LIMIT",    # User-defined objective limit reached
}


# ===========================
# GUROBI CALLBACK FOR LOGGING
# ===========================
class GurobiCallback:
    """
    Callback class to track Gurobi solver progress.
    Records bounds, gaps, solutions, and node counts during optimization.
    """
    
    def __init__(self):
        self.log_entries = []
        self.start_time = time.time()
    
    def __call__(self, model, where):
        """
        Callback function called by Gurobi during optimization.
        
        Args:
            model: Gurobi model object
            where: Indicates where in the optimization the callback is called
        """
        try:
            # Log at MIP node
            if where == GRB.Callback.MIPNODE:
                if model.cbGet(GRB.Callback.MIPNODE_STATUS) == GRB.OPTIMAL:
                    obj_best = model.cbGet(GRB.Callback.MIPNODE_OBJBST)
                    obj_bound = model.cbGet(GRB.Callback.MIPNODE_OBJBND)
                    node_count = model.cbGet(GRB.Callback.MIPNODE_NODCNT)
                    elapsed_time = time.time() - self.start_time
                    
                    # Calculate gap
                    if abs(obj_best) > 1e-10:
                        gap = abs(obj_best - obj_bound) / abs(obj_best)
                    else:
                        gap = float('inf')
                    
                    self.log_entries.append({
                        'Time_s': elapsed_time,
                        'Node_Count': int(node_count),
                        'Best_Objective': obj_best,
                        'Best_Bound': obj_bound,
                        'Gap': gap,
                        'Event': 'MIPNODE'
                    })
            
            # Log when new incumbent solution is found
            elif where == GRB.Callback.MIPSOL:
                obj = model.cbGet(GRB.Callback.MIPSOL_OBJ)
                obj_bound = model.cbGet(GRB.Callback.MIPSOL_OBJBND)
                node_count = model.cbGet(GRB.Callback.MIPSOL_NODCNT)
                elapsed_time = time.time() - self.start_time
                
                # Calculate gap
                if abs(obj) > 1e-10:
                    gap = abs(obj - obj_bound) / abs(obj)
                else:
                    gap = float('inf')
                
                self.log_entries.append({
                    'Time_s': elapsed_time,
                    'Node_Count': int(node_count),
                    'Best_Objective': obj,
                    'Best_Bound': obj_bound,
                    'Gap': gap,
                    'Event': 'NEW_SOLUTION'
                })
        
        except Exception as e:
            # Silently ignore callback errors to not interrupt optimization
            pass
    
    def get_logs(self) -> List[Dict[str, Any]]:
        """Return all logged entries."""
        return self.log_entries

def m4solve(
    problem: Problem,
    result_tracker: Optional[Any] = None,
    time_limit: int = 3600,
    mip_gap: float = 1e-4,
    threads: int = 0,
    verbose: bool = True,
    save_lp: bool = False,
    lp_file_path: Optional[str] = None
) -> Optional[Solution]:
    """
    Solve MDFSMOVRP using Model 4 (Flow-based formulation).
    
    Args:
        problem: Problem instance to solve
        result_tracker: Optional result tracker to store solving information
        time_limit: Time limit in seconds for Gurobi solver
        mip_gap: MIP gap tolerance
        threads: Number of threads (0 = use all available)
        verbose: Whether to show Gurobi output
        save_lp: Whether to save LP file
        lp_file_path: Path to save LP file
    
    Returns:
        Solution object if solution found, None otherwise
    """
    # ===========================
    # MODEL INITIALIZATION
    # ===========================
    model = gp.Model("MDFSMOVRP_Model4")
    
    # Suppress or show Gurobi output
    if not verbose:
        model.setParam('OutputFlag', 0)
    
    # Initialize callback for tracking
    callback = GurobiCallback()

    # ===========================
    # PARAMETERS
    # ===========================
    # Number of depots, customers, and vehicle types
    M = problem.num_depots
    N = problem.num_customers
    VT = problem.num_vehicle_types
    # Set of depots, customers, arcs, and vehicle types
    V = list(problem.graph.nodes) # All nodes (depots + customers)
    Vd = problem.depots  # Depots set (Improved by Claude Sonnet 4.5: use cached property)
    # Reason: Consistent with problem.py caching approach, avoids repeated O(n) filtering
    Vc = problem.customers  # Customers set (Improved by Claude Sonnet 4.5: use cached property)
    # Reason: Consistent with problem.py caching approach, avoids repeated O(n) filtering
    A = [(i, j) for i in V for j in V] # All possible arcs 
    K = [k for k in range(VT)]  # Vehicle types set
    # Vehicle type parameters
    Fk = [problem.vehicle_types[k]['fixed_cost'] for k in K] 
    # Fixed cost of vehicle type k
    alphak = [problem.vehicle_types[k]['var_cost'] for k in K] # Variable cost of vehicle type k
    Qk = [problem.vehicle_types[k]['capacity'] for k in K] # Capacity of vehicle type k
    H = problem.max_length # Maximum route length
    # Distance matrix
    betaij = {(i, j): 0.0 if (i==j or (i in Vc and j in Vd)) else problem.graph[i][j]['weight'] for i in V for j in V}
    # demand of customers (including depot)
    qi = [problem.graph.nodes[i].get('demand', 0) for i in V] # Demand of customer i

    # # === Decision Variables ===
    x = model.addVars(V, V, K, Vd, vtype=GRB.BINARY, name="x")
    y = model.addVars(V, K, Vd, vtype=GRB.BINARY, name="y")
    z = model.addVars(V, V, K, vtype=GRB.CONTINUOUS, name="z")

    # # === Objective Function ===
    model.setObjective(
        gp.quicksum(Fk[k] * x[d, i, k, d] for i in Vc for k in K for d in Vd) + gp.quicksum(alphak[k] * betaij[i, j] * x[i, j, k, d] for (i, j) in A for k in K for d in Vd),GRB.MINIMIZE
    )

    # # === Constraints ===

    # (2) Each customer is visited exactly once
    for i in Vc:
        model.addConstr(gp.quicksum(y[i, k, d] for k in K for d in Vd) == 1, name=f"visit_once_{i}")
    
    # (3) If a customer is served by vehicle type k housed at depot d, then vehicle type k must leave that depot
    for i in Vc:
        for k in K:
            for d in Vd:
                model.addConstr(
                    y[i, k, d] <= y[d, k, d], 
                    name=f"vehicle_leaves_{i}_{k}_{d}"
                )

    # (4) Flow conservation for customer arcs: For each customer, sum in/out = 2*y
    for i in Vc:
        for k in K:
            for d in Vd:
                model.addConstr(
                    gp.quicksum(x[i, j, k, d] for j in V) + gp.quicksum(x[j, i, k, d] for j in V)
                    == 2 * y[i, k, d],
                    name=f"flow_conservation_cust_{i}_{k}_{d}"
                )

    # (5) Flow conservation for depot arcs: For each depot, sum in/out = 0
    for i in V:
        for k in K:
            for d in Vd:
                model.addConstr(
                    gp.quicksum(x[j, i, k, d] for j in V) == gp.quicksum(x[i, j, k, d] for j in V),
                    name=f"flow_conservation_dep_{i}_{k}_{d}"
                )

    # (6) and (7) link the two types of variables of the problem. With constraints (3), they enforce that only used vehicles may serve customers.
    for k in K:
        for d in Vd:
            model.addConstr(y[d, k, d] <= gp.quicksum(x[i, j, k, d] for (i, j) in A), name=f"link_y_x_{k}_{d}")
    for k in K:
        for d in Vd:
            model.addConstr(2 * y[d, k, d] <= gp.quicksum(x[i, d, k, d] for i in Vc) + gp.quicksum(x[d, i, k, d] for i in Vc), name=f"link_x_y_{k}_{d}")

    # (8), (9), and (10) Vehicle capacity constraints
    model.addConstr(
        gp.quicksum(z[d, i, k] for d in Vd for i in Vc for k in K) == gp.quicksum(qi[i] for i in Vc), name="total_demand_satisfied"
    )
    for i in Vc:
        for k in K:
            model.addConstr(
                gp.quicksum(z[j, i, k] for j in V) - gp.quicksum(z[i, j, k] for j in V)
                == gp.quicksum(qi[i] * y[i, k, d] for d in Vd),
                name=f"flow_demand_{i}_{k}"
            )
    for i in V:
        for j in Vc:
            for k in K:
                model.addConstr(z[i, j, k] <= gp.quicksum((Qk[k] - qi[i]) * x[i, j, k, d] for d in Vd), name=f"z_capacity_{i}_{j}_{k}")

    # Valid Constraints 
    # stop here
    # (14) adds a lower bound on flow variables, stating that load must be at least equal to the demand served
    for i in Vc:
        for j in Vc:
            for k in K:
                model.addConstr(z[i, j, k] >= gp.quicksum(qi[j] * x[i, j, k, d] for d in Vd), name=f"lower_bound_flow_{i}_{j}_{k}_{d}")
    
    # (15) and (16) reinforce flow conservation by ensuring that each customer has exactly one incoming and one outgoing arc in the global network. 
    for i in Vc:
        model.addConstr(
            gp.quicksum(x[j, i, k, d] for j in V for k in K for d in Vd) == 1, name=f"flow_conservation_{i}"
        )
    for i in Vc:
        model.addConstr(
            gp.quicksum(x[i, j, k, d] for j in V for k in K for d in Vd) == 1, name=f"flow_conservation_{i}"
        )
    
    # (17) and (18) prevent disjointed vehicle trips by ensuring that vehicles departing or arriving at depots correspond to actual visits. 
    for i in Vc:
        for d in Vd:
                model.addConstr(
                    gp.quicksum(x[i, d, k, d] for k in K) <= gp.quicksum(y[i, k, d] for k in K), name=f"disjointed_trip_{i}_{d}"
                )
    for i in Vc:
        for d in Vd:
                model.addConstr(
                    gp.quicksum(x[d, i, k, d] for k in K) <= gp.quicksum(y[i, k, d] for k in K), name=f"disjointed_trip_{d}_{i}"
                )
    
    # (19) is a compound constraint that prevents inconsistencies in routing when two different vehicles are considered for customer pairs
    for i in Vc:
        for j in Vc:
            if i != j:
                for d in Vd:
                    model.addConstr(
                        gp.quicksum(x[i, j, k, d] for k in K) + gp.quicksum(y[i, k, d] for k in K) + gp.quicksum(y[j, k, h] for k in K for h in Vd if h != d) <= 2, name=f"disjointed_trip_{i}_{j}_{d}"
                    )
    
    # (20) is a subtour elimination constraint for two-node subtours, disallowing two vehicles to traverse the same arc in opposite directions simultaneously.
    for i in Vc:
        for j in Vc:
            for k in K:
                for d in Vd:
                    model.addConstr(
                        x[i, j, k, d] + x[j, i, k, d] <= 1, name=f"subtour_elimination_{i}_{j}_{k}_{d}"
                    )
    
    # (21) gives a lower bound on the number of vehicle departures based on total demand and maximum vehicle capacity
    model.addConstr(math.ceil(sum(qi[i] for i in Vc) / max(Qk[k] for k in K)) <= gp.quicksum(x[d, i, k, d] for i in Vc for k in K for d in Vd), name="lower_bound_vehicle_departures")

    # Additional constraints from the cplex model coded in cpp 
    for i in Vc:
        for j in Vd:
            for k in K:
                for d in Vd:
                    if j != d:
                        model.addConstr(x[i, j, k, d] == 0, name=f"no_flow_{i}_{j}_{k}_{d}")
                        model.addConstr(x[j, i, k, d] == 0, name=f"no_flow_{j}_{i}_{k}_{d}")
    for i in Vc:
        for k in K:
            for d in Vd:
                model.addConstr(x[i, i, k, d] == 0, name=f"no_flow_{i}_{i}_{k}_{d}")
    for i in Vd:
        for j in Vd:
            for k in K:
                for d in Vd:
                    model.addConstr(x[i, j, k, d] == 0, name=f"no_flow_{i}_{j}_{k}_{d}")
    for i in Vc:
        for j in Vd:
            for k in K:
                model.addConstr(z[i, j, k] == 0, name=f"no_flow_z_{i}_{j}_{k}")
    for i in Vd:
        for j in Vd:
            for k in K:
                model.addConstr(z[i, j, k] == 0, name=f"no_flow_z_{i}_{j}_{k}")
    for i in Vc:
        for k in K:
            model.addConstr(z[i, i, k] == 0, name=f"no_flow_z_{i}_{i}_{k}")
    
    # ===========================
    # SOLVER CONFIGURATION
    # ===========================
    if save_lp and lp_file_path:
        model.write(lp_file_path)
    
    model.setParam("TimeLimit", time_limit)
    model.setParam("MIPGap", mip_gap)
    model.setParam("Threads", threads if threads > 0 else os.cpu_count())
    
    # Memory management parameters (helps for large instances)
    from config import (GUROBI_NODE_FILE_START, GUROBI_NODE_FILE_DIR, 
                       GUROBI_MEMORY_LIMIT, GUROBI_PRESOLVE, GUROBI_CUTS, 
                       GUROBI_MIP_FOCUS)
    
    model.setParam("NodeFileStart", GUROBI_NODE_FILE_START)
    if GUROBI_NODE_FILE_DIR:
        model.setParam("NodeFileDir", GUROBI_NODE_FILE_DIR)
    if GUROBI_MEMORY_LIMIT is not None:
        model.setParam("SoftMemLimit", GUROBI_MEMORY_LIMIT)
    model.setParam("Presolve", GUROBI_PRESOLVE)
    model.setParam("Cuts", GUROBI_CUTS)
    model.setParam("MIPFocus", GUROBI_MIP_FOCUS)
    
    # ===========================
    # OPTIMIZATION
    # ===========================
    try:
        model.optimize(callback)
    except gp.GurobiError as e:
        # Handle Gurobi-specific errors (including memory errors)
        error_code = e.errno if hasattr(e, 'errno') else 'UNKNOWN'
        error_msg = str(e)
        
        # Try to capture partial solving information before crash
        elapsed_time = time.time() - callback.start_time if hasattr(callback, 'start_time') else 0.0
        best_obj = model.ObjVal if model.SolCount > 0 else float('nan')
        best_bound = model.ObjBound if hasattr(model, 'ObjBound') else float('nan')
        gap = model.MIPGap if hasattr(model, 'MIPGap') and model.MIPGap is not None else float('nan')
        
        # Check for memory-related errors
        if 'memory' in error_msg.lower() or error_code == 10001:
            print(f"\n❌ MEMORY ERROR in Model 4:")
            print(f"   {error_msg}")
            print(f"   Time before error: {elapsed_time:.2f}s")
            if model.SolCount > 0:
                print(f"   Best solution found: {best_obj:.2f}")
                print(f"   ✓ Partial progress saved to statistics")
            print(f"\n💡 Tips to resolve memory issues:")
            print(f"   1. Set GUROBI_MEMORY_LIMIT in config.py (e.g., 16 for 16GB)")
            print(f"   2. Reduce GUROBI_THREADS to free up memory")
            print(f"   3. Set GUROBI_NODE_FILE_START to smaller value (e.g., 0.2)")
            print(f"   4. Specify GUROBI_NODE_FILE_DIR with enough disk space")
            print(f"   5. Use GUROBI_MIP_FOCUS=1 to find feasible solutions faster")
            print(f"   6. Reduce GUROBI_CUTS to 0 or 1 to save memory")
        else:
            print(f"\n❌ GUROBI ERROR in Model 4: {error_msg}")
        
        # Store error with partial information in result tracker
        if result_tracker is not None:
            result_tracker.add_result({
                'Instance': problem.instance_name,
                'Original_Name': problem.original_name,
                'Customers': problem.num_customers,
                'Depots': problem.num_depots,
                'Vehicle_Types': problem.num_vehicle_types,
                'Model': 'Model4',
                'Status': f'ERROR_{error_code}',
                'Objective_Value': best_obj,
                'Best_Bound': best_bound,
                'Gap_%': gap * 100 if not math.isnan(gap) else float('nan'),
                'Num_Routes': model.SolCount if hasattr(model, 'SolCount') else 0,
                'Total_Distance': 0.0,
                'CPU_Time_s': elapsed_time
            })
            
            # Save any callback logs collected before error
            for log_entry in callback.get_logs():
                log_entry['Instance'] = problem.instance_name
                log_entry['Model'] = 'Model4'
                result_tracker.add_gurobi_log(log_entry)
        
        return None
    except MemoryError:
        # Handle Python memory errors
        elapsed_time = time.time() - callback.start_time if hasattr(callback, 'start_time') else 0.0
        
        print(f"\n❌ PYTHON MEMORY ERROR in Model 4")
        print(f"   Instance: {problem.instance_name} ({problem.num_customers} customers)")
        print(f"   Time before error: {elapsed_time:.2f}s")
        print(f"   ✓ Partial progress saved to statistics")
        print(f"\n💡 System ran out of memory. Try:")
        print(f"   1. Close other applications to free RAM")
        print(f"   2. Use Model 5 only (may be more memory-efficient)")
        print(f"   3. Set GUROBI_MEMORY_LIMIT and GUROBI_NODE_FILE_DIR in config.py")
        
        if result_tracker is not None:
            result_tracker.add_result({
                'Instance': problem.instance_name,
                'Original_Name': problem.original_name,
                'Customers': problem.num_customers,
                'Depots': problem.num_depots,
                'Vehicle_Types': problem.num_vehicle_types,
                'Model': 'Model4',
                'Status': 'MEMORY_ERROR',
                'Objective_Value': float('nan'),
                'Best_Bound': float('nan'),
                'Gap_%': float('nan'),
                'Num_Routes': 0,
                'Total_Distance': 0.0,
                'CPU_Time_s': elapsed_time
            })
            
            # Save any callback logs collected before error
            for log_entry in callback.get_logs():
                log_entry['Instance'] = problem.instance_name
                log_entry['Model'] = 'Model4'
                result_tracker.add_gurobi_log(log_entry)
        
        return None

    # ===========================
    # EXTRACT RESULTS
    # ===========================
    status_str = status_dict.get(model.status, f"UNKNOWN_STATUS_{model.status}")
    cpu_time = model.Runtime
    
    # Store Gurobi callback logs if result tracker is provided
    if result_tracker is not None:
        for log_entry in callback.get_logs():
            log_entry['Instance'] = problem.instance_name
            log_entry['Model'] = 'Model4'
            result_tracker.add_gurobi_log(log_entry)
    
    # Build solution if optimal or feasible solution found
    # Keep the best solution whenever one exists (also after a time, memory or interrupt stop)
    if model.status == GRB.OPTIMAL or model.SolCount > 0:
        obj = model.ObjVal
        best_bound = model.ObjBound
        gap = model.MIPGap if model.MIPGap is not None else 0.0
        
        # Construct routes from decision variables
        routes = []
        for d in Vd:  # Depots
            for k in K:  # Vehicle types
                visited = set()  # Keep track of visited nodes across all routes for this (depot, vehicle_type)
                
                while True:  # Outer loop: create multiple routes for same (depot, vehicle_type)
                    route = Route(problem=problem, depot=d, vehicle_type=k)
                    current_node = d
                    
                    while True:  # Inner loop: construct single route
                        # Find the next node in the route
                        next_node = None
                        for j in V:
                            if j not in visited and x[current_node, j, k, d].X > 0.5:
                                next_node = j
                                break
                        
                        if next_node is None or next_node == d:  # End of route or back to depot
                            break
                        
                        # Add the next node to the route
                        route.insert_node(next_node, len(route.route))
                        visited.add(next_node)
                        current_node = next_node
                    
                    # Add the route to the list if it contains any customers
                    if len(route.route) > 0:
                        routes.append(route)
                    else:
                        break  # No more routes for this (depot, vehicle_type)
        
        # Create the solution object
        is_optimal = (model.status == GRB.OPTIMAL)
        solution = Solution(problem=problem, routes=routes, objective_value=obj, 
                          model_name="Model 4", is_optimal=is_optimal)
        
        # Store result information
        if result_tracker is not None:
            result_tracker.add_result({
                'Instance': problem.instance_name,
                'Original_Name': problem.original_name,
                'Customers': problem.num_customers,
                'Depots': problem.num_depots,
                'Vehicle_Types': problem.num_vehicle_types,
                'Model': 'Model4',
                'Status': status_str,
                'Objective_Value': obj,
                'Best_Bound': best_bound,
                'Gap_%': gap * 100,
                'Num_Routes': len(routes),
                'Total_Distance': solution.total_distance,
                'CPU_Time_s': cpu_time
            })
        
        return solution
    
    else:
        # No solution found or infeasible
        best_bound = model.ObjBound if model.SolCount > 0 else float('nan')
        
        # Store result information
        if result_tracker is not None:
            result_tracker.add_result({
                'Instance': problem.instance_name,
                'Original_Name': problem.original_name,
                'Customers': problem.num_customers,
                'Depots': problem.num_depots,
                'Vehicle_Types': problem.num_vehicle_types,
                'Model': 'Model4',
                'Status': status_str,
                'Objective_Value': float('nan'),
                'Best_Bound': best_bound,
                'Gap_%': float('nan'),
                'Num_Routes': 0,
                'Total_Distance': 0.0,
                'CPU_Time_s': cpu_time
            })
        
        return None

def m5solve(
    problem: Problem,
    result_tracker: Optional[Any] = None,
    time_limit: int = 3600,
    mip_gap: float = 1e-4,
    threads: int = 0,
    verbose: bool = True,
    save_lp: bool = False,
    lp_file_path: Optional[str] = None
) -> Optional[Solution]:
    """
    Solve MDFSMOVRP using Model 5 (Capacity-indexed formulation).
    
    Args:
        problem: Problem instance to solve
        result_tracker: Optional result tracker to store solving information
        time_limit: Time limit in seconds for Gurobi solver
        mip_gap: MIP gap tolerance
        threads: Number of threads (0 = use all available)
        verbose: Whether to show Gurobi output
        save_lp: Whether to save LP file
        lp_file_path: Path to save LP file
    
    Returns:
        Solution object if solution found, None otherwise
    """
    # ===========================
    # MODEL INITIALIZATION
    # ===========================
    model = gp.Model("MDFSMOVRP_Model5")
    
    # Suppress or show Gurobi output
    if not verbose:
        model.setParam('OutputFlag', 0)
    
    # Initialize callback for tracking
    callback = GurobiCallback()
    
    # ===========================
    # PARAMETERS
    # ===========================
    # Number of depots, customers, and vehicle types
    M = problem.num_depots
    N = problem.num_customers
    VT = problem.num_vehicle_types
    # Set of depots, customers, arcs, and vehicle types
    V = list(problem.graph.nodes) # All nodes (depots + customers)
    Vd = problem.depots  # Depots set (Improved by Claude Sonnet 4.5: use cached property)
    # Reason: Consistent with problem.py caching approach, avoids repeated O(n) filtering
    Vc = problem.customers  # Customers set (Improved by Claude Sonnet 4.5: use cached property)
    # Reason: Consistent with problem.py caching approach, avoids repeated O(n) filtering
    A = [(i, j) for i in V for j in V] # All possible arcs 
    K = [k for k in range(VT)]  # Vehicle types set
    # Vehicle type parameters
    Fk = [problem.vehicle_types[k]['fixed_cost'] for k in K] 
    # Fixed cost of vehicle type k
    alphak = [problem.vehicle_types[k]['var_cost'] for k in K] # Variable cost of vehicle type k
    Qk = [problem.vehicle_types[k]['capacity'] for k in K] # Capacity of vehicle type k
    H = problem.max_length # Maximum route length
    # Distance matrix
    betaij = {(i, j): 0 if (i==j or (i in Vc and j in Vd)) else problem.graph[i][j]['weight'] for i in V for j in V}
    # demand of customers (including depot)
    qi = [problem.graph.nodes[i].get('demand', 0) for i in V] # Demand of customer i

    # # === Decision Variables ===
    # x is a 5-index binary variable, where x[i][j][k][d][q] where: i in V, j in V, k in K, d in Vd, q in range(Qk[k])
    x = {}
    for i in V:
        for j in V:
            for k in K:
                for d in Vd:
                    for q in range(0, Qk[k] + 1):
                        x[i, j, k, d, q] = model.addVar(vtype=GRB.BINARY, name=f"x[{i},{j},{k},{d},{q}]")
    
      # # === Objective Function ===
    model.setObjective(
        gp.quicksum(Fk[k] * x[d, i, k, d, q] for i in Vc for k in K for d in Vd for q in range(0, Qk[k]+1)) + 
        gp.quicksum(alphak[k] * betaij[i, j] * x[i, j, k, d, q] for (i, j) in A for k in K for d in Vd for q in range(0, Qk[k]+1)), GRB.MINIMIZE
    )

    # # === Constraints ===
    # (30) Each customer is visited exactly once
    for i in Vc:
        model.addConstr(gp.quicksum(x[i, j, k, d, q] for j in V for k in K for d in Vd for q in range(0, Qk[k]+1)) == 1, name=f"visit_once_{i}")

    # (31) Ensure flow conservation and guarantee that if a vehicle of type k leaves depot d with a load q, then it must return to the depot with a load of 0.
    for k in K:
        for d in Vd:
            model.addConstr(
                gp.quicksum(x[d, i, k, d, q] for i in Vc for q in range(0, Qk[k]+1)) == gp.quicksum(x[i, d, k, d, 0] for i in Vc), name=f"flow_conservation_{k}_{d}"
            )
    
    # (32) ensure the connectivity of the solution and the vehicle capacity requirements by linking the load levels of the vehicle type k to the customer demand qi. This constraint ensures that if a vehicle traverses an arc (i, j) with a load q, it must have a load of at least qi when leaving node i. 
    for i in Vc:
        for k in K:
            for d in Vd:
                for q in range(int(qi[i]), Qk[k]+1):
                    model.addConstr(
                        gp.quicksum(x[j, i, k, d, q] for j in V) == gp.quicksum(x[i, j, k, d, q-qi[i]] for j in V),
                        name=f"flow_conservation_{i}_{k}_{d}_{q}"
                    )

    # (33) eliminate infeasible arcs for the flow variable x_ijkdq, ensuring that it is only defined for valid routes.
    for i in V:
        for j in Vc:
            for k in K:
                for d in Vd:
                    for q in range(Qk[k]-int(qi[i])+1, Qk[k]+1):
                        model.addConstr(x[i, j, k, d, q] == 0, name=f"no_flow_{i}_{j}_{k}_{d}_{q}")

    # Valide Constraints

    # (35)
    model.addConstr(math.ceil(sum(qi[i] for i in Vc) / max(Qk[k] for k in K)) <= gp.quicksum(x[d, i, k, d, q] for i in Vc for k in K for d in Vd for q in range(int(qi[i]), Qk[k]+1)), name="lower_bound_vehicle_departures")

    #(36)
    model.addConstr(
        gp.quicksum(int(qi[i]) for i in Vc) <= gp.quicksum(q * x[i, j, k, d, q] for i in V for j in Vc for k in K for d in Vd for q in range(int(qi[i]), Qk[k]+1)), name="total_demand_satisfied"
    )
    
    # (37)
    for i in Vc:
        model.addConstr(
            gp.quicksum(q * x[j, i, k, d, q] for j in V for k in K for d in Vd for q in range(int(qi[i]), Qk[k]-int(qi[j])+1)) - gp.quicksum(q * x[i, j, k, d, q] for j in V for k in K for d in Vd for q in range(int(qi[j]), Qk[k]-int(qi[i])+1)) == int(qi[i]), name=f"flow_conservation_{i}"
        )
    
    # (38)
    for i in Vc:
        for j in Vc:
            for k in K:
                for d in Vd:
                    model.addConstr(
                            gp.quicksum(x[i, j, k, d, q] for q in range(int(qi[j]), Qk[k]-int(qi[i])+1)) <= gp.quicksum(x[h, d, k, d, 0] for h in Vc), name=f"flow_conservation_{i}_{j}_{k}_{d}"
                        )
               
    # (39)
    for h in Vc:
        for k in K:
            for d in Vd:
                model.addConstr(
                    x[h, d, k, d, 0] <= gp.quicksum(x[i, j, k, d, q] for i in V for j in Vc for q in range(int(qi[j]), Qk[k]-int(qi[i])+1)), name=f"flow_conservation_{h}_{k}_{d}"
                )

    # (40) Each customer is visited exactly once (reinforece (30))
    for i in Vc:
        model.addConstr(gp.quicksum(x[j, i, k, d, q] for j in V for k in K for d in Vd for q in range(0, Qk[k]+1)) == 1, name=f"visit_once_{i}")


    # Additional constraints to make some variables equal to 0
    for i in Vc:
        for j in Vd:
            for k in K:
                for d in Vd:
                    if j != d:
                        for q in range(Qk[k]+1):
                            model.addConstr(x[i, j, k, d, q] == 0, name=f"no_flow_{i}_{j}_{k}_{d}_{q}")
                            model.addConstr(x[j, i, k, d, q] == 0, name=f"no_flow_{j}_{i}_{k}_{d}_{q}")
                    # for q in range(1, Qk[k]+1):
                    #     model.addConstr(x[i, j, k, d, q] == 0, name=f"no_flow_{i}_{j}_{k}_{d}_{q}")
    for i in Vc:
        for k in K:
            for d in Vd:
                for q in range(Qk[k]+1):
                    model.addConstr(x[i, i, k, d, q] == 0, name=f"no_flow_{i}_{i}_{k}_{d}_{q}")
    for i in Vd:
        for j in Vd:
            for k in K:
                for d in Vd:
                    for q in range(Qk[k]+1):
                        model.addConstr(x[i, j, k, d, q] == 0, name=f"no_flow_{i}_{j}_{k}_{d}_{q}")
    

    # ===========================
    # SOLVER CONFIGURATION
    # ===========================
    if save_lp and lp_file_path:
        model.write(lp_file_path)
    
    model.setParam("TimeLimit", time_limit)
    model.setParam("MIPGap", mip_gap)
    model.setParam("Threads", threads if threads > 0 else os.cpu_count())
    
    # Memory management parameters (helps for large instances)
    from config import (GUROBI_NODE_FILE_START, GUROBI_NODE_FILE_DIR, 
                       GUROBI_MEMORY_LIMIT, GUROBI_PRESOLVE, GUROBI_CUTS, 
                       GUROBI_MIP_FOCUS)
    
    model.setParam("NodeFileStart", GUROBI_NODE_FILE_START)
    if GUROBI_NODE_FILE_DIR:
        model.setParam("NodeFileDir", GUROBI_NODE_FILE_DIR)
    if GUROBI_MEMORY_LIMIT is not None:
        model.setParam("SoftMemLimit", GUROBI_MEMORY_LIMIT)
    model.setParam("Presolve", GUROBI_PRESOLVE)
    model.setParam("Cuts", GUROBI_CUTS)
    model.setParam("MIPFocus", GUROBI_MIP_FOCUS)
    
    # ===========================
    # OPTIMIZATION
    # ===========================
    try:
        model.optimize(callback)
    except gp.GurobiError as e:
        # Handle Gurobi-specific errors (including memory errors)
        error_code = e.errno if hasattr(e, 'errno') else 'UNKNOWN'
        error_msg = str(e)
        
        # Try to capture partial solving information before crash
        elapsed_time = time.time() - callback.start_time if hasattr(callback, 'start_time') else 0.0
        best_obj = model.ObjVal if model.SolCount > 0 else float('nan')
        best_bound = model.ObjBound if hasattr(model, 'ObjBound') else float('nan')
        gap = model.MIPGap if hasattr(model, 'MIPGap') and model.MIPGap is not None else float('nan')
        
        # Check for memory-related errors
        if 'memory' in error_msg.lower() or error_code == 10001:
            print(f"\n❌ MEMORY ERROR in Model 5:")
            print(f"   {error_msg}")
            print(f"   Time before error: {elapsed_time:.2f}s")
            if model.SolCount > 0:
                print(f"   Best solution found: {best_obj:.2f}")
                print(f"   ✓ Partial progress saved to statistics")
            print(f"\n💡 Tips to resolve memory issues:")
            print(f"   1. Set GUROBI_MEMORY_LIMIT in config.py (e.g., 16 for 16GB)")
            print(f"   2. Reduce GUROBI_THREADS to free up memory")
            print(f"   3. Set GUROBI_NODE_FILE_START to smaller value (e.g., 0.2)")
            print(f"   4. Specify GUROBI_NODE_FILE_DIR with enough disk space")
            print(f"   5. Use GUROBI_MIP_FOCUS=1 to find feasible solutions faster")
            print(f"   6. Reduce GUROBI_CUTS to 0 or 1 to save memory")
        else:
            print(f"\n❌ GUROBI ERROR in Model 5: {error_msg}")
        
        # Store error with partial information in result tracker
        if result_tracker is not None:
            result_tracker.add_result({
                'Instance': problem.instance_name,
                'Original_Name': problem.original_name,
                'Customers': problem.num_customers,
                'Depots': problem.num_depots,
                'Vehicle_Types': problem.num_vehicle_types,
                'Model': 'Model5',
                'Status': f'ERROR_{error_code}',
                'Objective_Value': best_obj,
                'Best_Bound': best_bound,
                'Gap_%': gap * 100 if not math.isnan(gap) else float('nan'),
                'Num_Routes': model.SolCount if hasattr(model, 'SolCount') else 0,
                'Total_Distance': 0.0,
                'CPU_Time_s': elapsed_time
            })
            
            # Save any callback logs collected before error
            for log_entry in callback.get_logs():
                log_entry['Instance'] = problem.instance_name
                log_entry['Model'] = 'Model5'
                result_tracker.add_gurobi_log(log_entry)
        
        return None
    except MemoryError:
        # Handle Python memory errors
        elapsed_time = time.time() - callback.start_time if hasattr(callback, 'start_time') else 0.0
        
        print(f"\n❌ PYTHON MEMORY ERROR in Model 5")
        print(f"   Instance: {problem.instance_name} ({problem.num_customers} customers)")
        print(f"   Time before error: {elapsed_time:.2f}s")
        print(f"   ✓ Partial progress saved to statistics")
        print(f"\n💡 System ran out of memory. Try:")
        print(f"   1. Close other applications to free RAM")
        print(f"   2. Use Model 4 only (may be more memory-efficient)")
        print(f"   3. Set GUROBI_MEMORY_LIMIT and GUROBI_NODE_FILE_DIR in config.py")
        print(f"   4. For Model 5, consider reducing problem size (fewer vehicles/depots)")
        
        if result_tracker is not None:
            result_tracker.add_result({
                'Instance': problem.instance_name,
                'Original_Name': problem.original_name,
                'Customers': problem.num_customers,
                'Depots': problem.num_depots,
                'Vehicle_Types': problem.num_vehicle_types,
                'Model': 'Model5',
                'Status': 'MEMORY_ERROR',
                'Objective_Value': float('nan'),
                'Best_Bound': float('nan'),
                'Gap_%': float('nan'),
                'Num_Routes': 0,
                'Total_Distance': 0.0,
                'CPU_Time_s': elapsed_time
            })
            
            # Save any callback logs collected before error
            for log_entry in callback.get_logs():
                log_entry['Instance'] = problem.instance_name
                log_entry['Model'] = 'Model5'
                result_tracker.add_gurobi_log(log_entry)
        
        return None

    # ===========================
    # EXTRACT RESULTS
    # ===========================
    status_str = status_dict.get(model.status, f"UNKNOWN_STATUS_{model.status}")
    cpu_time = model.Runtime
    
    # Store Gurobi callback logs if result tracker is provided
    if result_tracker is not None:
        for log_entry in callback.get_logs():
            log_entry['Instance'] = problem.instance_name
            log_entry['Model'] = 'Model5'
            result_tracker.add_gurobi_log(log_entry)
    
    # Build solution if optimal or feasible solution found
    # Keep the best solution whenever one exists (also after a time, memory or interrupt stop)
    if model.status == GRB.OPTIMAL or model.SolCount > 0:
        obj = model.ObjVal
        best_bound = model.ObjBound if model.SolCount > 0 else float('nan')
        gap = model.MIPGap if model.MIPGap is not None else 0.0
        
        # Construct routes from decision variables
        routes = []
        for d in Vd:  # Depots
            for k in K:  # Vehicle types
                visited = set()  # Keep track of visited nodes
                
                while True:
                    route = Route(problem=problem, depot=d, vehicle_type=k)
                    current_node = d
                    
                    while True:
                        # Find the next node in the route
                        next_node = None
                        for j in V:  # Iterate over all nodes
                            if j not in visited and any(x[current_node, j, k, d, q].X > 0.5 for q in range(0, Qk[k] + 1)):
                                next_node = j
                                break
                        
                        if next_node is None or next_node == d:  # End of route or back to depot
                            break
                        
                        # Add the next node to the route
                        route.insert_node(next_node, len(route.route))
                        visited.add(next_node)
                        current_node = next_node
                    
                    # Add the route to the list if it contains any customers
                    if len(route.route) > 0:
                        routes.append(route)
                    else:
                        break
        
        # Create the solution object
        is_optimal = (model.status == GRB.OPTIMAL)
        solution = Solution(problem=problem, routes=routes, objective_value=obj, 
                          model_name="Model 5", is_optimal=is_optimal)
        
        # Store result information
        if result_tracker is not None:
            result_tracker.add_result({
                'Instance': problem.instance_name,
                'Original_Name': problem.original_name,
                'Customers': problem.num_customers,
                'Depots': problem.num_depots,
                'Vehicle_Types': problem.num_vehicle_types,
                'Model': 'Model5',
                'Status': status_str,
                'Objective_Value': obj,
                'Best_Bound': best_bound,
                'Gap_%': gap * 100,
                'Num_Routes': len(routes),
                'Total_Distance': solution.total_distance,
                'CPU_Time_s': cpu_time
            })
        
        return solution
    
    else:
        # No solution found or infeasible
        best_bound = model.ObjBound if model.SolCount > 0 else float('nan')
        
        # Store result information
        if result_tracker is not None:
            result_tracker.add_result({
                'Instance': problem.instance_name,
                'Original_Name': problem.original_name,
                'Customers': problem.num_customers,
                'Depots': problem.num_depots,
                'Vehicle_Types': problem.num_vehicle_types,
                'Model': 'Model5',
                'Status': status_str,
                'Objective_Value': float('nan'),
                'Best_Bound': best_bound,
                'Gap_%': float('nan'),
                'Num_Routes': 0,
                'Total_Distance': 0.0,
                'CPU_Time_s': cpu_time
            })
        
        return None