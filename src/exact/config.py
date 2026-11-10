"""
Configuration file for MDFSMOVRP solver.

This module contains all configurable parameters for running experiments,
including model selection, instance selection, and output settings.

Author: Mahdi Khemakhem
Date: October 31, 2025
License: Free to use for personal or commercial projects.
"""

import os

# ===========================
# EXPERIMENT CONFIGURATION
# ===========================

# Model selection: Choose which model(s) to run
# Options: "model4", "model5", or "both"
MODEL_TO_RUN = "both"  # Change this to "model4", "model5", or "both"

# Instance selection
# Set to None to solve all instances, or specify the number of instances to solve
# Instances are processed in order: 00, 01, 02, ...
NUM_INSTANCES_TO_SOLVE = None  # Set to None for all instances, or a specific number

# ===========================
# PATH CONFIGURATION
# ===========================

# Base paths
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
INSTANCES_PATH = os.path.join(PROJECT_ROOT, "..", "..", "instances", "benchmark")
RESULTS_BASE_PATH = os.path.join(PROJECT_ROOT, "..", "..", "results", "exact")

# Instance name mapping file
INSTANCE_NAME_MAPPING_FILE = os.path.join(INSTANCES_PATH, "instance_name_map.txt")

# ===========================
# SOLVER CONFIGURATION
# ===========================

# Gurobi solver parameters
GUROBI_TIME_LIMIT = 3600  # Time limit in seconds (1 hour)
GUROBI_MIP_GAP = 1e-4  # MIP gap tolerance (0.01%)
GUROBI_THREADS = 0  # 0 = use all available cores, or set specific number

# Memory management parameters
GUROBI_NODE_FILE_START = 0.5  # Start writing to disk at 50% memory (default: 0.5)
GUROBI_NODE_FILE_DIR = ""  # Directory for node files (empty = system temp)
GUROBI_MEMORY_LIMIT = None  # Soft memory limit in GB (None = no limit, e.g., 16 for 16GB)

# Presolve and cuts configuration (reduces memory for large instances)
GUROBI_PRESOLVE = 2  # -1=auto, 0=off, 1=conservative, 2=aggressive (default)
GUROBI_CUTS = -1  # -1=auto, 0=off, 1=conservative, 2=aggressive, 3=very aggressive
GUROBI_MIP_FOCUS = 0  # 0=balanced, 1=feasible sols, 2=optimal proof, 3=bound

# Logging configuration
VERBOSE_GUROBI = True  # Show Gurobi solver output
SAVE_LP_FILES = False  # Save .lp files for model inspection

# ===========================
# OUTPUT CONFIGURATION
# ===========================

# Output file naming
RESULTS_TIMESTAMP = True  # Include timestamp in result folder names

# Excel output configuration
EXCEL_SUMMARY_FILENAME = "summary_results.xlsx"
EXCEL_DETAILED_FILENAME = "detailed_results.xlsx"

# Visualization settings
PLOT_DPI = 300  # DPI for saved PNG files
PLOT_FORMAT = "png"  # Output format: png, pdf, svg
PLOT_FIGSIZE = (12, 10)  # Figure size in inches

# CSV output settings
CSV_DELIMITER = "\t"  # Delimiter for CSV files
CSV_ENCODING = "utf-8"  # Encoding for CSV files

# ===========================
# MEMORY OPTIMIZATION TIPS
# ===========================
"""
For large instances (100+ customers), memory can become an issue.
Here are recommended configurations based on your system:

**Small System (8-16 GB RAM):**
    GUROBI_MEMORY_LIMIT = 8
    GUROBI_NODE_FILE_START = 0.2
    GUROBI_THREADS = 4
    GUROBI_CUTS = 0
    GUROBI_MIP_FOCUS = 1
    MODEL_TO_RUN = "model4"  # Test one at a time

**Medium System (16-32 GB RAM):**
    GUROBI_MEMORY_LIMIT = 16
    GUROBI_NODE_FILE_START = 0.3
    GUROBI_THREADS = 8
    GUROBI_CUTS = 1
    MODEL_TO_RUN = "both"  # Can test both models

**Large System (32+ GB RAM):**
    GUROBI_MEMORY_LIMIT = None  # Let Gurobi manage
    GUROBI_NODE_FILE_START = 0.5
    GUROBI_THREADS = 0  # Use all cores
    GUROBI_CUTS = -1  # Auto
    MODEL_TO_RUN = "both"

**If Still Out of Memory:**
    - Set GUROBI_NODE_FILE_DIR to a large external drive
    - Reduce NUM_INSTANCES_TO_SOLVE to skip largest instances
    - Run models separately (not "both")
    - Increase TIME_LIMIT to let solver work with disk-based nodes
"""

# ===========================
# VALIDATION
# ===========================

def validate_config():
    """Validate configuration parameters."""
    if MODEL_TO_RUN not in ["model4", "model5", "both"]:
        raise ValueError("MODEL_TO_RUN must be 'model4', 'model5', or 'both'")
    
    if NUM_INSTANCES_TO_SOLVE is not None and NUM_INSTANCES_TO_SOLVE < 1:
        raise ValueError("NUM_INSTANCES_TO_SOLVE must be None or a positive integer")
    
    if GUROBI_TIME_LIMIT < 1:
        raise ValueError("GUROBI_TIME_LIMIT must be at least 1 second")
    
    if not os.path.exists(INSTANCES_PATH):
        raise FileNotFoundError(f"Instances path not found: {INSTANCES_PATH}")
    
    # Create results directory if it doesn't exist
    os.makedirs(RESULTS_BASE_PATH, exist_ok=True)
    
    # Validate memory parameters
    if GUROBI_MEMORY_LIMIT is not None and GUROBI_MEMORY_LIMIT < 1:
        raise ValueError("GUROBI_MEMORY_LIMIT must be None or at least 1 GB")
    
    if not (0 < GUROBI_NODE_FILE_START <= 1):
        raise ValueError("GUROBI_NODE_FILE_START must be between 0 and 1")
    
    if GUROBI_NODE_FILE_DIR and not os.path.exists(GUROBI_NODE_FILE_DIR):
        print(f"⚠️  Warning: GUROBI_NODE_FILE_DIR does not exist: {GUROBI_NODE_FILE_DIR}")
        print(f"   Creating directory...")
        try:
            os.makedirs(GUROBI_NODE_FILE_DIR, exist_ok=True)
        except Exception as e:
            print(f"   Failed to create directory: {e}")
            print(f"   Gurobi will use system temp directory instead.")

# Validate on import
validate_config()
