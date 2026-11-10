"""Shared paths, instance list, settings and I/O helpers for the final experiments."""

from __future__ import annotations

import json
import math
import os
import platform
import subprocess
import sys
import tempfile
from datetime import datetime, timezone

# Every path is built from the location of this file, so the scripts run from any directory.
SCRIPTS_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(SCRIPTS_DIR)

CONFIG_DIR = os.path.join(REPO_ROOT, "config")
CONFIG_PATH = os.path.join(CONFIG_DIR, "experiments.json")          # exact models, TS-ML study, partition model
TABU_PARAMS_PATH = os.path.join(CONFIG_DIR, "tabu_parameters.json")  # base parameters of the Tabu Search
VARIANTS_PATH = os.path.join(CONFIG_DIR, "variants.json")            # BEATS and every Tabu Search variant

SRC_DIR = os.path.join(REPO_ROOT, "src")
EXACT_CODE_DIR = os.path.join(SRC_DIR, "exact")
TABU_CODE_DIR = os.path.join(SRC_DIR, "tabu_search")
HILS_CODE_DIR = os.path.join(SRC_DIR, "hils_rvrp")

INSTANCES_DIR = os.path.join(REPO_ROOT, "instances")
BENCHMARK_DIR = os.path.join(INSTANCES_DIR, "benchmark")
# The five sets of new instances, in the order in which they were used.
NEW_SETS = ("tuning", "held_out", "development", "fresh_a", "fresh_b")
SET_DIRS = {s: os.path.join(INSTANCES_DIR, s) for s in NEW_SETS}
SOURCES_DIR = os.path.join(INSTANCES_DIR, "sources")
PLOTS_DIR = os.path.join(INSTANCES_DIR, "plots")

RESULTS_ROOT = os.path.join(REPO_ROOT, "results")
EXACT_DIR = os.path.join(RESULTS_ROOT, "exact")
LEARNING_DIR = os.path.join(RESULTS_ROOT, "learning")
MODEL_DIR = os.path.join(LEARNING_DIR, "partition_model")
SENSITIVITY_MODELS_DIR = os.path.join(LEARNING_DIR, "sensitivity_models")
PARTITION_ANALYSIS_DIR = os.path.join(LEARNING_DIR, "partition_analysis")
RUNS_DIR = os.path.join(RESULTS_ROOT, "runs")                   # unpacked from results/archives
TABU_DIR = os.path.join(RUNS_DIR, "ts_ml_study")               # TS-ML and its ablation on 01-24
BENCHMARK_RUNS_DIR = os.path.join(RUNS_DIR, "benchmark")       # BEATS and its variants on 01-24
SENSITIVITY_RUNS_DIR = os.path.join(RUNS_DIR, "sensitivity")   # sensitivity of TS-ML on 11-24
NEW_RUNS_DIR = os.path.join(RUNS_DIR, "new_instances")         # Tabu Search variants on the new instances
HILS_RUNS_DIR = os.path.join(RUNS_DIR, "hils_rvrp")            # HILS-RVRP on 01-24 and the new instances
PAPER_OUT_DIR = os.path.join(RESULTS_ROOT, "paper")            # rebuilt by make_paper_outputs.py
VALIDATION_DIR = os.path.join(RESULTS_ROOT, "validation")
TABLES_DIR = os.path.join(RESULTS_ROOT, "tables")
FIGURES_DIR = os.path.join(RESULTS_ROOT, "figures")
ENV_DIR = os.path.join(RESULTS_ROOT, "environment")
LOGS_DIR = os.path.join(RESULTS_ROOT, "logs")

INSTANCES = [
    "01-nC10-nD2", "02-nC10-nD2", "03-nC15-nD2", "04-nC15-nD2", "05-nC20-nD3",
    "06-nC20-nD3", "07-nC25-nD3", "08-nC25-nD3", "09-nC30-nD3", "10-nC30-nD3",
    "11-nC50-nD4", "12-nC50-nD4", "13-nC55-nD4", "14-nC75-nD5", "15-nC80-nD2",
    "16-nC85-nD3", "17-nC85-nD3", "18-nC100-nD2", "19-nC100-nD2", "20-nC100-nD3",
    "21-nC100-nD4", "22-nC160-nD4", "23-nC240-nD6", "24-nC360-nD9",
]
SMALL = INSTANCES[:10]
LARGE = INSTANCES[10:]


def load_config():
    with open(CONFIG_PATH) as f:
        return json.load(f)


def instance_path(name):
    """Path of a benchmark or new instance, found in instances/<set>/<name>.json."""
    for d in (BENCHMARK_DIR,) + tuple(SET_DIRS.values()):
        p = os.path.join(d, f"{name}.json")
        if os.path.exists(p):
            return p
    raise FileNotFoundError(f"instance {name} not found under {INSTANCES_DIR}")


def read_manifest(set_name):
    """Generation record of the instances of a new set (layout, source, group, parameters)."""
    with open(os.path.join(SET_DIRS[set_name], "manifest.json")) as f:
        return json.load(f)


def instance_sets():
    """Instances of each new set, sorted by layout, size and name (the order of the study)."""
    out = {}
    for s in NEW_SETS:
        man = read_manifest(s)
        out[s] = sorted(man, key=lambda n: (man[n]["layout"], n_customers(n), n))
    return out


def n_customers(name):
    return int(name.split("-")[1][2:])


def name_map():
    """Instance name -> original benchmark file name."""
    mapping = {}
    with open(os.path.join(BENCHMARK_DIR, "instance_name_map.txt")) as f:
        for line in f:
            if "->" in line:
                original, json_name = (s.strip() for s in line.split("->"))
                mapping[json_name.replace(".json", "")] = original
    return mapping


def parse_list(text, allowed):
    """Comma list -> validated list; 'all' -> allowed; 'small'/'large' -> subsets."""
    if text in (None, "", "all"):
        return list(allowed)
    if text == "small":
        return [x for x in allowed if x in SMALL]
    if text == "large":
        return [x for x in allowed if x in LARGE]
    items = [x.strip() for x in text.split(",") if x.strip()]
    unknown = [x for x in items if x not in allowed]
    if unknown:
        raise SystemExit(f"Unknown entries: {unknown}")
    return items


def clean_float(value, digits=6):
    """JSON-safe float (NaN/inf -> None), rounded."""
    if value is None:
        return None
    try:
        value = float(value)
    except (TypeError, ValueError):
        return None
    if math.isnan(value) or math.isinf(value):
        return None
    return round(value, digits)


def write_json_atomic(path, payload):
    """Write JSON through a temp file + rename so a crash never leaves half a file."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=os.path.dirname(path), suffix=".tmp")
    with os.fdopen(fd, "w") as f:
        json.dump(payload, f, indent=1, allow_nan=False)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def read_json(path):
    with open(path) as f:
        return json.load(f)


def utc_now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _cmd(args):
    try:
        return subprocess.run(args, capture_output=True, text=True, timeout=20).stdout.strip()
    except Exception:
        return None


def capture_environment(phase):
    """Record machine, OS, Python and package versions for the given phase."""
    info = {
        "phase": phase,
        "recorded_at_utc": utc_now(),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "cpu_brand": _cmd(["sysctl", "-n", "machdep.cpu.brand_string"]),
        "physical_cores": _cmd(["sysctl", "-n", "hw.physicalcpu"]),
        "performance_cores": _cmd(["sysctl", "-n", "hw.perflevel0.physicalcpu"]),
        "efficiency_cores": _cmd(["sysctl", "-n", "hw.perflevel1.physicalcpu"]),
        "memory_bytes": _cmd(["sysctl", "-n", "hw.memsize"]),
        "python": sys.version,
        "packages": {},
    }
    for pkg in ("numpy", "scipy", "sklearn", "joblib", "networkx", "matplotlib", "pandas", "gurobipy"):
        try:
            mod = __import__(pkg)
            info["packages"][pkg] = getattr(mod, "__version__", None)
            if pkg == "gurobipy":
                info["packages"]["gurobi"] = ".".join(map(str, mod.gurobi.version()))
        except Exception:
            info["packages"][pkg] = None
    write_json_atomic(os.path.join(ENV_DIR, f"environment_{phase}.json"), info)
    return info
