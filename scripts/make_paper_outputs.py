#!/usr/bin/env python3
"""Tables, figures and LaTeX macros of the BEATS paper.

Every number of the paper is read from the run records by this script and written as a LaTeX
macro (values_beats.tex), so that no number is typed by hand.

Reference values
- Instances 01-24: the proven optimum when Model 4 or Model 5 reports OPTIMAL, otherwise the
  best known value, the cheapest solution of Model 4, Model 5, HILS-RVRP and every Tabu Search
  run (TS-ML study, sensitivity study, variants of BEATS). Runs of variants guided by a known
  solution of the instance are left out. Every reference solution is checked again with
  check_solutions.check.
- New instances: the cheapest run on the instance of HILS-RVRP or of any Tabu Search variant,
  except in the development tests and the comparisons of the learned partition, where the
  reference is the best run of the compared variants.

Gaps are means over the seeds of an instance, then over instances. Paired comparisons are
two-sided Wilcoxon signed-rank tests on the instance means, with the Holm correction inside a
table when it reports several comparisons.

Output (repository layout): results/paper/{tables,figures}/, results/paper/values_beats.tex
and results/paper/beats_summary.json.

Usage (from any directory): python3 scripts/make_paper_outputs.py
"""

from __future__ import annotations

import glob
import json
import math
import os

import numpy as np
from scipy.stats import wilcoxon

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import common as C
import excel_tables as X
import summarize as S
try:
    import check_solutions as V     # repository
except ImportError:
    import validate as V            # working folder of the study

RES = C.RESULTS_ROOT
if hasattr(C, "RUNS_DIR"):      # layout of the public repository (scripts/common.py)
    OUT = C.PAPER_OUT_DIR
    DETAIL = os.path.join(C.RESULTS_ROOT, "detailed_tables")
    ORA, NEW, HILSD = C.BENCHMARK_RUNS_DIR, C.NEW_RUNS_DIR, C.HILS_RUNS_DIR
    TSML, SENS = C.TABU_DIR, C.SENSITIVITY_RUNS_DIR
    VARIANTS_PATH = C.VARIANTS_PATH
    PARTITION_ANALYSIS = os.path.join(C.PARTITION_ANALYSIS_DIR, "partition_analysis.json")

    def instance_sets():
        return C.instance_sets()

    def manifests():
        man = {}
        for s in C.NEW_SETS:
            man.update(C.read_manifest(s))
        return man
else:                            # layout of the working folder of the study
    import run_newinst as RN
    OUT = os.path.join(RES, "paper_beats")
    DETAIL = os.path.join(OUT, "detailed_tables")
    ORA, NEW, HILSD = os.path.join(RES, "oracle", "tabu"), os.path.join(RES, "newinst", "tabu"), os.path.join(RES, "hils")
    TSML, SENS = os.path.join(RES, "tabu"), os.path.join(RES, "sensitivity", "tabu")
    VARIANTS_PATH = os.path.join(C.REPO_ROOT, "config", "oracle_config.json")
    PARTITION_ANALYSIS = os.path.join(RES, "ml_analysis", "ml_analysis.json")

    def instance_sets():
        s = RN.instance_sets()
        return {"tuning": s["tune"], "held_out": s["hold"], "development": s["confirm"],
                "fresh_a": s["final"], "fresh_b": s["final2"]}

    def manifests():
        man = C.read_json(os.path.join(RN.NEW_DIR, "manifest.json"))
        man.update(C.read_json(os.path.join(RN.FINAL_DIR, "manifest.json")))
        man.update(C.read_json(os.path.join(RN.FINAL2_DIR, "manifest.json")))
        return man


def variant_info(rec):
    """Block of the variant options and counters ("oracle" in the records of the study)."""
    return rec.get("variant_info") or rec.get("oracle") or {}
TAB = os.path.join(OUT, "tables")
FIG = os.path.join(OUT, "figures")
SMALL = C.INSTANCES[:10]
LARGE = C.INSTANCES[10:]
LAT_BENCH = ("15", "22", "23", "24")

# colours: only colours of the ttp_crt and ovrp_crt palettes (slate INK, navy, brick red, the Set2
# hues, ttp GOOD and FigAmber, ovrp LEARN, cyan and INK2). Each colour has one meaning in every
# figure. The colours that appear together in a figure were checked for separation: pairwise
# OKLab distance (x100) at least 8 for normal vision and under simulated protanopia,
# deuteranopia and tritanopia, and chromatic hues at least 30 degrees apart.
INK, MUTED, GRID, TEXT = "#4A6FA0", "#9096A0", "#E4E4E4", "#333333"   # BEATS, reference lines, grid, text
C_TSML = "#52514E"      # TS-ML, the earlier version (ovrp INK2, dark gray)
CORE = "#FC8D62"        # lists + elastic moves + budget, without the bandit and set partitioning (Set2 orange)
NOEL = "#FC8D62"        # BEATS without the elastic moves (Set2 orange)
NOLISTS = "#FFD92F"     # BEATS without the candidate lists (Set2 yellow)
NOUCB = "#B482C8"       # BEATS without the bandit, cyclic order (ovrp LEARN purple)
NOSP = "#7FCDCD"        # BEATS without set partitioning, = core + bandit (ovrp cyan)
RANDOM, LATTICE = "#1F3864", "#FC8D62"   # instance layouts (navy, Set2 orange)
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10.5, "axes.edgecolor": "#8A8A8A",
                     "axes.linewidth": 0.8, "axes.labelcolor": TEXT, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.grid": False, "grid.color": GRID, "grid.linewidth": 0.7,
                     "xtick.color": TEXT, "ytick.color": TEXT, "text.color": TEXT, "legend.frameon": False,
                     "axes.axisbelow": True, "savefig.dpi": 300, "savefig.bbox": "tight"})
from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator
_PLAIN = FuncFormatter(lambda v, _: f"{v:g}")

MACROS = {}


def mac(name, value):
    assert name.isalpha(), name
    MACROS[name] = value


def fmt_p(p):
    return "< 0.0001" if p < 1e-4 else f"= {p:.4f}"


def runs_in(folder, inst):
    return [C.read_json(f) for f in sorted(glob.glob(os.path.join(folder, inst, "seed_*.json")))]


def holm(ps):
    """Holm step-down adjusted p-values, in the input order."""
    order = sorted(range(len(ps)), key=lambda i: ps[i])
    adj, run = [0.0] * len(ps), 0.0
    for rank, i in enumerate(order):
        run = max(run, min(1.0, (len(ps) - rank) * ps[i]))
        adj[i] = run
    return adj


# ---------------------------------------------------------------------------
# references on 01-24
# ---------------------------------------------------------------------------

def bench_references():
    exact = S.load_exact()
    cache = {}
    ref = {}
    folders = (glob.glob(os.path.join(TSML, "*")) + glob.glob(os.path.join(ORA, "*"))
               + glob.glob(os.path.join(SENS, "*")))
    # Variants guided by a known solution of the instance (options candidates "oracle", removal
    # "oracle", shell, route floor or partition) are left out, so that every reference comes from
    # the two models or from a heuristic that saw only the instance data.
    ocfg = C.read_json(VARIANTS_PATH)["variants"]
    def guided(sp):
        return bool((sp.get("candidates") not in (None, "knn")) or sp.get("removal") == "oracle"
                    or sp.get("shell") or sp.get("route_floor") or sp.get("partition"))
    excluded = {os.path.join(ORA, n) for n, sp in ocfg.items() if guided(sp)}
    # The S-oracle sensitivity runs start from the best known partition (Model 4 or TS-ML), so
    # they are guided by a known solution as well and are left out for the same reason.
    excluded |= set(glob.glob(os.path.join(SENS, "S-oracle-*")))
    folders = [fd for fd in folders if fd not in excluded] + [HILSD]
    for fd in folders:   # second guard: no record in the pool may come from a guided variant
        for f in glob.glob(os.path.join(fd, "*", "seed_*.json"))[:1]:
            o = variant_info(C.read_json(f))
            v = o.get("variant") or {}
            assert not (isinstance(v, dict) and guided(v)), fd
    for inst in C.INSTANCES:
        cands = []
        optimal = False
        for model in ("model4", "model5"):
            rec = exact.get((model, inst))
            if rec and rec.get("objective") is not None:
                cands.append((rec["objective"], model.replace("model", "Model "), rec.get("routes")))
                if rec.get("status") == "OPTIMAL":
                    optimal = True
        for fd in folders:
            for f in glob.glob(os.path.join(fd, inst, "seed_*.json")):
                r = C.read_json(f)
                if r.get("routes"):
                    cands.append((r["cost"], "HILS-RVRP" if fd == HILSD else "Tabu Search", r["routes"]))
        cands.sort(key=lambda t: t[0])
        for cost, src, routes in cands:
            if routes is None:
                continue
            chk = V.check(inst, [{"depot": int(x["depot"]), "vehicle_type": int(x["vehicle_type"]),
                                  "customers": [int(c) for c in x["customers"]]} for x in routes], cost, cache)
            if not chk["errors"]:
                ref[inst] = {"value": float(cost), "source": src, "optimal": optimal}
                break
        assert inst in ref, inst
        if optimal:   # the proven optimum is the reference; a Tabu run can only tie it
            opt = min(c for c, s, _ in cands if s.startswith("Model"))
            ref[inst]["value"] = min(ref[inst]["value"], opt)
    return ref, exact


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def gaps(records, refv):
    return [100.0 * (r["cost"] - refv) / refv for r in records]


def inst_means(folder_of, insts, ref):
    out = {}
    for i in insts:
        rs = runs_in(folder_of(i), i)
        if rs:
            out[i] = float(np.mean(gaps(rs, ref[i])))
    return out


def paired(a, b, insts):
    x = np.array([a[i] for i in insts]); y = np.array([b[i] for i in insts])
    d = x - y
    p = float(wilcoxon(x, y).pvalue) if np.any(d != 0) else 1.0
    return {"delta": float(d.mean()), "p": p, "better": int((d < 0).sum()), "n": len(insts)}


def newset_reference(insts, folders):
    """Cheapest run on each instance of any Tabu Search variant of `folders` and of HILS-RVRP."""
    ref = {}
    for i in insts:
        best = min([r["cost"] for v in folders for r in runs_in(os.path.join(NEW, v), i)]
                   + [r["cost"] for r in runs_in(HILSD, i)])
        ref[i] = best
    return ref


def nfolder(m):
    return HILSD if m == "HILS" else os.path.join(NEW, m)


def all_newinst_variants():
    return sorted(os.listdir(NEW))


# ---------------------------------------------------------------------------
# detailed workbooks (one per results table of the paper)
# ---------------------------------------------------------------------------

def _route_stats(inst_data, r):
    nd = inst_data["num_depots"]
    pts = [(p["x"], p["y"]) for p in inst_data["depots"]] + [(c["x"], c["y"]) for c in inst_data["customers"]]
    dem = {nd + j: c["demand"] for j, c in enumerate(inst_data["customers"])}
    path = [r["depot"]] + list(r["customers"])
    length = sum(math.dist(pts[a], pts[b]) for a, b in zip(path, path[1:]))
    k = r["vehicle_type"]
    return (sum(dem[c] for c in r["customers"]), length,
            inst_data["fixed_costs"][k] + inst_data["variable_costs"][k] * length, inst_data["vehicle_capacities"][k])


def _fleet(r):
    """Vehicle types used by a solution, e.g. 'type 2: 3, type 3: 5' (types numbered from 1)."""
    cnt = {}
    for x in r["routes"]:
        cnt[x["vehicle_type"] + 1] = cnt.get(x["vehicle_type"] + 1, 0) + 1
    return ", ".join(f"type {k}: {cnt[k]}" for k in sorted(cnt))


def _method_stats(rs, refv):
    cs = [r["cost"] for r in rs]; gs = gaps(rs, refv)
    return [min(cs), float(np.mean(cs)), max(cs), float(np.std(cs)), min(gs), float(np.mean(gs)), max(gs),
            int(sum(g <= 0.01 for g in gs)), float(np.mean([r["wall_time_s"] for r in rs]))]


def _runs_rows(inst, method, rs, refv, group=None):
    out = []
    for r in sorted(rs, key=lambda r: r["seed"]):
        row = ([group] if group is not None else []) + [inst, method, r["seed"], r["cost"], 100 * (r["cost"] - refv) / refv,
                                                         len(r["routes"]), _fleet(r), r["wall_time_s"], r.get("cpu_time_s"),
                                                         r.get("time_to_best_s")]
        out.append(row)
    return out


RUN_COLS = [("Instance", None, 16), ("Method", None, 24), ("Seed", X.INT, 7), ("Cost", X.COST, 11), ("Gap (%)", X.GAP, 9),
            ("Routes", X.INT, 8), ("Vehicle types used", None, 34), ("Wall time (s)", X.TIME, 10),
            ("CPU time (s)", X.TIME, 10), ("Time to best (s)", X.TIME, 10)]
STAT_HEADS = ["best cost", "mean cost", "worst cost", "std cost", "best gap (%)", "mean gap (%)", "worst gap (%)", "hits", "mean time (s)"]
STAT_FMTS = [X.COST, X.COST, X.COST, X.COST, X.GAP, X.GAP, X.GAP, X.INT, X.TIME]
SRC_NOTE = ("Every value is computed from the run records by scripts/make_paper_outputs.py, with the reference values of "
            "the paper. Gap = 100 (cost - reference) / reference. A run hits the reference when its gap is at most 0.01%.")


def detailed_workbooks(ctx):
    ref, exact, R, sets, man = ctx["ref"], ctx["exact"], ctx["R"], ctx["sets"], ctx["man"]
    os.makedirs(DETAIL, exist_ok=True)
    meth = [("BEATS", "BEATS"), ("TS-ML", "TS-ML"), ("HILS", "HILS-RVRP")]
    rfold = {"BEATS": "results/runs/benchmark/K8-x2-noML-UCB-SP/", "TS-ML": "results/runs/ts_ml_study/TS-ML/",
             "HILS": "results/runs/hils_rvrp/"}

    def ref_text(i):
        return "optimum" if ref[i]["optimal"] else f"best known ({ref[i]['source']})"

    # ---- exact formulations ----------------------------------------------------
    rows = []
    for i in C.INSTANCES:
        d = C.read_json(C.instance_path(i))
        for m in ("model4", "model5"):
            e = exact.get((m, i))
            if not e:
                continue
            ls = e.get("log_stats", {})
            rows.append([i, d["num_customers"], d["num_depots"], m.replace("model", "Model "), e.get("status"), e.get("objective"),
                         e.get("best_bound"), e.get("gap_pct"), e.get("gurobi_runtime_s"), ls.get("binary_vars"),
                         ls.get("rows"), ls.get("root_relaxation"), ls.get("nodes_explored"), e.get("n_routes")])
    X.write_workbook(os.path.join(DETAIL, "exact_formulations.xlsx"), "Models 4 and 5 on instances 01-24 (paper: table of the exact formulations)", [
        ("Content", "One line per instance and model: status of the Gurobi solve, best objective, best lower bound, final gap, "
                    "run time, model size and root relaxation."),
        ("Settings", "Gurobi 3600 s, relative gap 0.01%, memory limit 6.5 GB (Model 4) or 12 GB (Model 5), see config/experiments.json."),
        ("Status", "OPTIMAL: proven optimum. TIME_LIMIT: stopped at 3600 s. MEM_LIMIT: stopped at the memory limit."),
        ("Note", "The models leave out the maximum route length, so their bounds are bounds of a relaxation. Every solution "
                 "shown satisfies the route length limit (scripts/check_solutions.py)."),
        ("Source", "results/exact/<model>/<instance>.json and the Gurobi logs in results/exact/<model>/logs/.")],
        [X.Sheet("Models 4 and 5", [("Instance", None, 16), ("n", X.INT, 6), ("m", X.INT, 6), ("Model", None, 9), ("Status", None, 12),
                                    ("Objective", X.COST, 11), ("Best bound", X.COST, 11), ("Gap (%)", X.GAP, 9),
                                    ("Gurobi time (s)", X.TIME, 11), ("Binary variables", X.INT, 12), ("Rows", X.INT, 11),
                                    ("Root relaxation", X.COST, 12), ("Nodes", X.INT, 9), ("Routes", X.INT, 8)],
                 rows, band_key=0, gap_columns=["Gap (%)"])])

    # ---- small and large instances ---------------------------------------------
    for tag, I, title in (("small", SMALL, "Small instances 01-10"), ("large", LARGE, "Large instances 11-24")):
        summ, runs, sols = [], [], []
        for i in I:
            d = C.read_json(C.instance_path(i)); rv = ref[i]["value"]
            m4 = exact.get(("model4", i), {}); m5 = exact.get(("model5", i), {})
            row = [i, d["num_customers"], d["num_depots"], rv, ref_text(i), m4.get("objective"), m4.get("best_bound"),
                   m4.get("gurobi_runtime_s"), m5.get("objective"), m5.get("gurobi_runtime_s")]
            for k, _ in meth:
                row += _method_stats(R[k][i], rv) if R[k][i] else [None] * 9
            summ.append(row)
            for k, lab in meth:
                runs += _runs_rows(i, lab, R[k][i], rv)
            best = min(R["BEATS"][i], key=lambda r: r["cost"])
            for n_, r in enumerate(best["routes"], 1):
                q, L, c, cap = _route_stats(d, r)
                sols.append([i, best["seed"], n_, r["depot"], r["vehicle_type"] + 1, cap, q, L, c, len(r["customers"]),
                             " ".join(str(x) for x in r["customers"])])
        cols = [("Instance", None, 16), ("n", X.INT, 6), ("m", X.INT, 6), ("Reference", X.COST, 11), ("Reference type", None, 22),
                ("Model 4 objective", X.COST, 11), ("Model 4 bound", X.COST, 11), ("Model 4 time (s)", X.TIME, 10),
                ("Model 5 objective", X.COST, 11), ("Model 5 time (s)", X.TIME, 10)]
        for _, lab in meth:
            cols += [(f"{lab} {h}", f, 11) for h, f in zip(STAT_HEADS, STAT_FMTS)]
        gapcols = [f"{lab} mean gap (%)" for _, lab in meth]
        X.write_workbook(os.path.join(DETAIL, f"{tag}_instances.xlsx"), f"{title}: BEATS, TS-ML and HILS-RVRP (paper: table of the {tag} instances)", [
            ("Content", "Summary: one line per instance with the reference value, the exact models, and for each method the best, "
                        "mean and worst cost over ten seeds, the corresponding gaps, the number of runs that hit the reference "
                        "and the mean wall time. Runs: one line per run. BEATS best solutions: every route of the best BEATS "
                        "solution of each instance."),
            ("Reference", "Proven optimum when Model 4 or Model 5 closes the gap, otherwise the best known value: the cheapest "
                          "solution of Model 4, Model 5, HILS-RVRP and every unguided Tabu Search run."),
            ("Gaps", SRC_NOTE),
            ("Routes", "Depots are numbered from 0 and customers after the depots. Vehicle types are numbered from 1 (smallest) to 5."),
            ("Source", "; ".join(f"{lab}: {rfold[k]}" for k, lab in meth) + "; exact models: results/exact/.")],
            [X.Sheet("Summary", cols, summ, gap_columns=gapcols, bar_columns=[f"{lab} hits" for _, lab in meth]),
             X.Sheet("Runs", RUN_COLS, runs, band_key=0, gap_columns=["Gap (%)"], highlight=lambda r: r[1] == "BEATS", freeze_cols=2),
             X.Sheet("BEATS best solutions", [("Instance", None, 16), ("Seed", X.INT, 7), ("Route", X.INT, 7), ("Depot", X.INT, 7),
                                               ("Vehicle type", X.INT, 9), ("Capacity", X.INT, 9), ("Demand", X.INT, 9),
                                               ("Length", X.COST, 10), ("Cost", X.COST, 10), ("Customers (number)", X.INT, 10),
                                               ("Customers in visit order", None, 70)], sols, band_key=0)])

    # ---- ablation ------------------------------------------------------------------
    summ, runs = [], []
    order = ["BEATS"] + [k for k, _ in ctx["abl"]]
    labels = dict([("BEATS", "BEATS")] + list(ctx["abl"]))
    for i in C.INSTANCES:
        rv = ref[i]["value"]
        for k in order:
            if not R[k][i]:
                continue
            summ.append([i, labels[k].replace("~\\ref{sec:earlier}", " 4.5"), ctx["F_names"][k]] + _method_stats(R[k][i], rv))
            runs += _runs_rows(i, labels[k].replace("~\\ref{sec:earlier}", " 4.5"), R[k][i], rv)
    X.write_workbook(os.path.join(DETAIL, "ablation.xlsx"), "Ablation of BEATS on instances 01-24 (paper: ablation table and figure)", [
        ("Content", "One line per instance and variant: cost and gap statistics over ten seeds, hits and mean wall time. "
                    "Runs: one line per run. The learned partition is not used below 50 customers, so that variant has no run on 01-10."),
        ("Variants", "Defined in config/variants.json. 'Without the bandit and set partitioning' is K8-x2 on 01-10 and K8-x2-noML on 11-24."),
        ("Gaps", SRC_NOTE),
        ("Source", "results/runs/benchmark/<variant>/ and results/runs/ts_ml_study/TS-ML/.")],
        [X.Sheet("Summary", [("Instance", None, 16), ("Variant", None, 44), ("Records", None, 30)] +
                 [(h, f, 11) for h, f in zip(STAT_HEADS, STAT_FMTS)], summ, band_key=0, gap_columns=["mean gap (%)"],
                 highlight=lambda r: r[1] == "BEATS", freeze_cols=2),
         X.Sheet("Runs", RUN_COLS, runs, band_key=0, gap_columns=["Gap (%)"], highlight=lambda r: r[1] == "BEATS", freeze_cols=2)])

    # ---- bandit and set partitioning inside the BEATS runs -------------------------
    rows = []
    arms = ["location", "random", "cluster", "depot zone"]
    for i in C.INSTANCES:
        for r in sorted(R["BEATS"][i], key=lambda r: r["seed"]):
            st = variant_info(r).get("guidance_stats", {})
            ch, su = st.get("bandit_choices") or [], st.get("bandit_successes") or []
            sp = st.get("sp") or {}
            cnt = [ch.count(a) for a in range(4)]
            suc = [sum(1 for a, s in zip(ch, su) if a == k and s) for k in range(4)]
            gain = (100 * (sp.get("tabu_cost") - sp.get("sp_cost")) / sp.get("tabu_cost")
                    if sp.get("tabu_cost") and sp.get("sp_cost") is not None else None)
            rows.append([i, r["seed"]] + cnt + suc + [sp.get("pool_routes"), sp.get("tabu_cost"), sp.get("sp_cost"), gain,
                                                      sp.get("status"), sp.get("seconds")])
    cols = ([("Instance", None, 16), ("Seed", X.INT, 7)] + [(f"choices: {a}", X.INT, 10) for a in arms] +
            [(f"rewards: {a}", X.INT, 10) for a in arms] +
            [("Pool routes", X.INT, 10), ("Cost before SP", X.COST, 11), ("Cost after SP", X.COST, 11),
             ("SP gain (%)", X.GAP, 9), ("Gurobi status", None, 10), ("SP time (s)", X.TIME, 9)])
    X.write_workbook(os.path.join(DETAIL, "bandit_and_set_partitioning.xlsx"), "Bandit choices and set-partitioning step in the BEATS runs on 01-24 (paper: figure of the bandit and set partitioning)", [
        ("Content", "One line per BEATS run: number of times the bandit chose each ruin-and-recreate rule, number of these choices "
                    "that were rewarded (the search went below its pre-ruin cost before the next stagnation), size of the route "
                    "pool, cost before and after set partitioning, relative gain and solve time of the set-partitioning model."),
        ("Gurobi status", "2 = optimal, 9 = time limit."),
        ("Source", "field variant_info.guidance_stats of the records in results/runs/benchmark/K8-x2-noML-UCB-SP/.")],
        [X.Sheet("BEATS runs", cols, rows, band_key=0, bar_columns=["SP gain (%)"])])

    # ---- new instances: development tests -----------------------------------------
    I = sets["development"]; dv = ctx["dev_vars"]; refd = ctx["refd"]; lab = ctx["dev_labels"]
    summ, runs = [], []
    for i in I:
        row = [i, man[i]["layout"], C.n_customers(i), int(i.split("-nD")[1]), refd[i]]
        for v in dv:
            rs = runs_in(os.path.join(NEW, v), i)
            row += [float(np.mean([r["cost"] for r in rs])), float(np.mean(gaps(rs, refd[i]))), float(np.mean([r["wall_time_s"] for r in rs]))]
            runs += _runs_rows(i, lab[v], rs, refd[i])
        summ.append(row)
    cols = [("Instance", None, 16), ("Layout", None, 8), ("n", X.INT, 6), ("m", X.INT, 6), ("Reference", X.COST, 11)]
    for v in dv:
        cols += [(f"{lab[v]}: mean cost", X.COST, 12), (f"{lab[v]}: mean gap (%)", X.GAP, 11), (f"{lab[v]}: time (s)", X.TIME, 10)]
    X.write_workbook(os.path.join(DETAIL, "development_tests.xlsx"), "Development set: tests of the bandit and of set partitioning (paper: development table)", [
        ("Content", "One line per development instance (five seeds): mean cost, mean gap and mean wall time of each of the five "
                    "variants. Runs: one line per run."),
        ("Reference", "Best run of the five variants on the instance, as fixed by the rule of the test."),
        ("Variants", "; ".join(f"{lab[v]} = {v}" for v in dv) + " (config/variants.json)."),
        ("Source", "results/runs/new_instances/<variant>/.")],
        [X.Sheet("Summary", cols, summ, gap_columns=[f"{lab[v]}: mean gap (%)" for v in dv]),
         X.Sheet("Runs", RUN_COLS, runs, band_key=0, gap_columns=["Gap (%)"], freeze_cols=2)])

    # ---- fresh and held-out sets, and HILS-RVRP -------------------------------------
    summ, runs, hils = [], [], []
    mnames = [("BEATS", "BEATS"), ("K8-x2-noML", "Lists + elastic + budget"), ("G-none", "TS-ML"), ("HILS", "HILS-RVRP")]
    for key, sname in (("fresh_b", "Fresh B"), ("fresh_a", "Fresh A"), ("held_out", "Held-out")):
        I = sets[key]
        refn = newset_reference(I, all_newinst_variants())
        bfold = "K8-x2-noML-UCB-SP" if key == "fresh_b" else "BEATS"
        for i in I:
            for m, ml in mnames:
                rs = runs_in(nfolder(bfold if m == "BEATS" else m), i)
                if not rs:
                    continue
                summ.append([sname, i, man[i]["layout"], C.n_customers(i), int(i.split("-nD")[1]), refn[i], ml] + _method_stats(rs, refn[i]))
                runs += _runs_rows(i, ml, rs, refn[i], group=sname)
    for key, sname, I in (("benchmark", "01-24", C.INSTANCES),) + tuple((k, n, sets[k]) for k, n in (("fresh_b", "Fresh B"), ("fresh_a", "Fresh A"), ("held_out", "Held-out"))):
        for i in I:
            rs = runs_in(HILSD, i)
            for r in sorted(rs, key=lambda r: r["seed"]):
                hils.append([sname, i, r["seed"], r.get("budget_s"), r["wall_time_s"], r["cost"], r.get("restarts"), r.get("ils_iterations"),
                             r.get("pool_size"), sum(1 for x in r.get("sp", []) if x.get("improved")), len(r["routes"])])
    X.write_workbook(os.path.join(DETAIL, "fresh_and_held_out_sets.xlsx"), "Fresh and held-out sets: BEATS, the method without bandit and set partitioning, TS-ML and HILS-RVRP (paper: table and figure of the fresh sets)", [
        ("Content", "One line per set, instance and method: cost and gap statistics over ten seeds, hits and mean wall time. "
                    "Runs: one line per run."),
        ("Reference", "Cheapest run on the instance of HILS-RVRP or of any Tabu Search variant."),
        ("Gaps", SRC_NOTE),
        ("Source", "results/runs/new_instances/<variant>/ (BEATS: K8-x2-noML-UCB-SP on fresh set B, BEATS on fresh set A and "
                   "the held-out set; lists + elastic + budget: K8-x2-noML; TS-ML: G-none) and results/runs/hils_rvrp/.")],
        [X.Sheet("Summary", [("Set", None, 9), ("Instance", None, 16), ("Layout", None, 8), ("n", X.INT, 6), ("m", X.INT, 6),
                             ("Reference", X.COST, 11), ("Method", None, 24)] + [(h, f, 11) for h, f in zip(STAT_HEADS, STAT_FMTS)],
                 summ, band_key=1, gap_columns=["mean gap (%)"], highlight=lambda r: r[6] == "BEATS", freeze_cols=2),
         X.Sheet("Runs", [("Set", None, 9)] + RUN_COLS, runs, band_key=1, gap_columns=["Gap (%)"],
                 highlight=lambda r: r[2] == "BEATS", freeze_cols=3)])
    X.write_workbook(os.path.join(DETAIL, "hils_rvrp_comparison.xlsx"), "BEATS against HILS-RVRP at the same time budget (paper: table and figure of the comparison with HILS-RVRP)", [
        ("Content", "Summary: per group, the comparison reported in the paper. Instances: one line per instance and method. "
                    "HILS-RVRP runs: time budget, wall time, cost, restarts completed, iterated local search iterations, size of the "
                    "route pool, number of improving set-partitioning solves and routes."),
        ("Budget", "The time budget of HILS-RVRP on an instance is the mean wall time of the ten BEATS runs on it."),
        ("Reference", "Instances 01-24: reference values of the paper. New instances: cheapest run of HILS-RVRP or of any Tabu Search variant."),
        ("Source", "results/runs/hils_rvrp/ (code: src/hils_rvrp/hils.py, scripts/run_hils.py) and the BEATS records.")],
        [X.Sheet("Summary", [("Instances", None, 12), ("N", X.INT, 6), ("BEATS mean gap (%)", X.GAP, 12), ("HILS-RVRP mean gap (%)", X.GAP, 12),
                             ("Delta (HILS - BEATS)", X.GAP, 12), ("p (Wilcoxon, Holm)", X.P, 12), ("BEATS better", X.INT, 10),
                             ("HILS-RVRP better", X.INT, 10), ("BEATS time (s)", X.TIME, 10), ("HILS-RVRP time (s)", X.TIME, 10)],
                 ctx.get("hils_summary", [])),
         X.Sheet("Instances", [("Set", None, 9), ("Instance", None, 16), ("Method", None, 12)] + [(h, f, 11) for h, f in zip(STAT_HEADS, STAT_FMTS)],
                 ctx.get("hils_instances", []), band_key=1, gap_columns=["mean gap (%)"], highlight=lambda r: r[2] == "BEATS", freeze_cols=2),
         X.Sheet("HILS-RVRP runs", [("Set", None, 9), ("Instance", None, 16), ("Seed", X.INT, 7), ("Budget (s)", X.TIME, 10),
                                    ("Wall time (s)", X.TIME, 10), ("Cost", X.COST, 11), ("Restarts", X.INT, 9), ("ILS iterations", X.INT, 10),
                                    ("Pool routes", X.INT, 10), ("Improving SP solves", X.INT, 10), ("Routes", X.INT, 8)],
                 hils, band_key=1, freeze_cols=2)])

    # ---- learned depot partition -----------------------------------------------------
    rows = []
    for name, a, b, II, ga, gb in ctx["learned"]:
        for i in II:
            rows.append([name, i, a, b, ga[i], gb[i], ga[i] - gb[i]])
    routes = ctx["learned_routes"]
    X.write_workbook(os.path.join(DETAIL, "learned_partition.xlsx"), "Learned depot partition against the savings opening (paper: table and figure of the learned partition)", [
        ("Content", "Comparisons: one line per comparison and instance, mean gap of the first and of the second variant and their "
                    "difference (positive: the first is worse). Routes: held-out set, mean number of routes of the opening and of "
                    "the final solution for the learned openings (K8-x2) and the savings opening (K8-x2-noML)."),
        ("Reference", "Instances 11-24: reference values of the paper. New instances: best run of the compared variants."),
        ("Source", "results/runs/new_instances/<variant>/ and results/runs/benchmark/<variant>/.")],
        [X.Sheet("Comparisons", [("Comparison", None, 56), ("Instance", None, 16), ("First variant", None, 18), ("Second variant", None, 18),
                                 ("First: mean gap (%)", X.GAP, 11), ("Second: mean gap (%)", X.GAP, 11), ("Difference", X.GAP, 10)],
                 rows, band_key=0, gap_columns=["Difference"], freeze_cols=2),
         X.Sheet("Routes (held-out)", [("Instance", None, 16), ("Layout", None, 8), ("Routes of the best run", X.INT, 10),
                                       ("Learned: opening routes", X.TIME, 11), ("Learned: final routes", X.TIME, 11),
                                       ("Savings: opening routes", X.TIME, 11), ("Savings: final routes", X.TIME, 11)],
                 routes)])


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------

def main():
    os.makedirs(TAB, exist_ok=True); os.makedirs(FIG, exist_ok=True)
    summary = {}
    ref, exact = bench_references()
    summary["reference_0124"] = ref
    n_opt = sum(ref[i]["optimal"] for i in SMALL)
    mac("valBNoptSmall", str(n_opt))
    # exact models
    m4 = {i: exact.get(("model4", i), {}) for i in C.INSTANCES}
    m5 = {i: exact.get(("model5", i), {}) for i in C.INSTANCES}
    mac("valBMFourOpt", str(sum(m4[i].get("status") == "OPTIMAL" for i in SMALL)))
    mac("valBMFiveOpt", str(sum(m5[i].get("status") == "OPTIMAL" for i in SMALL)))
    mac("valBMFourOptMaxTime", f"{max(m4[i]['gurobi_runtime_s'] for i in SMALL if m4[i].get('status') == 'OPTIMAL'):.0f}")
    inc = [i for i in LARGE if m4[i].get("objective") is not None]
    mac("valBLargeWithIncumbent", str(len(inc)))
    mac("valBLargeGapMin", f"{min(m4[i]['gap_pct'] for i in inc):.2f}"); mac("valBLargeGapMax", f"{max(m4[i]['gap_pct'] for i in inc):.2f}")
    nos = [i[:2] for i in LARGE if m4[i].get("objective") is None]
    mac("valBLargeNoSolList", ", ".join(nos[:-1]) + " and " + nos[-1] if len(nos) > 1 else "".join(nos))
    nine = [i for i in SMALL if m4[i].get("status") != "OPTIMAL"]
    mac("valBSmallOpenInst", ", ".join(x[:2] for x in nine))
    mac("valBSmallOpenGap", f"{m4[nine[0]]['gap_pct']:.2f}" if nine else "0")
    import platform, gurobipy, sklearn
    mac("valBGurobiVersion", ".".join(map(str, gurobipy.gurobi.version())))
    mac("valBPythonVersion", platform.python_version()); mac("valBSklearnVersion", sklearn.__version__)

    F = {  # folder of each method on 01-24
        "BEATS": lambda i: os.path.join(ORA, "K8-x2-noML-UCB-SP"),
        "BEATS-noSP": lambda i: os.path.join(ORA, "BEATS-noSP"),
        "BEATS-noUCB": lambda i: os.path.join(ORA, "BEATS-noUCB"),
        "BEATS-noElastic": lambda i: os.path.join(ORA, "BEATS-noElastic"),
        "BEATS-noLists": lambda i: os.path.join(ORA, "BEATS-noLists"),
        "BEATS-learned": lambda i: os.path.join(ORA, "BEATS-learned"),
        # lists, elastic moves and the longer budget, without the bandit and SP: on 01-10 this is
        # K8-x2 (the learned partition is never used below 50 customers), on 11-24 K8-x2-noML
        "Core": lambda i: os.path.join(ORA, "K8-x2" if i in SMALL else "K8-x2-noML"),
        "TS-ML": lambda i: os.path.join(TSML, "TS-ML"),
        "HILS": lambda i: HILSD,
    }
    G = {k: inst_means(f, C.INSTANCES, {i: ref[i]["value"] for i in C.INSTANCES}) for k, f in F.items()}
    R = {k: {i: runs_in(f(i), i) for i in C.INSTANCES} for k, f in F.items()}

    # ---- small instances --------------------------------------------------
    rows = []
    hits = {k: 0 for k in ("BEATS", "TS-ML")}
    nrun = {k: 0 for k in ("BEATS", "TS-ML")}
    for i in SMALL:
        d = C.read_json(C.instance_path(i))
        rv = ref[i]["value"]
        m4 = exact.get(("model4", i), {}); m5 = exact.get(("model5", i), {})
        b = R["BEATS"][i]; t = R["TS-ML"][i]
        gb = gaps(b, rv); gt = gaps(t, rv)
        hb = sum(g <= 0.01 for g in gb); ht = sum(g <= 0.01 for g in gt)
        hits["BEATS"] += hb; hits["TS-ML"] += ht; nrun["BEATS"] += len(gb); nrun["TS-ML"] += len(gt)
        rows.append(f"{i.split('-')[0]} & {d['num_customers']} & {d['num_depots']} & {rv:.2f}{'' if ref[i]['optimal'] else '$^{b}$'} & "
                    f"{m4.get('gurobi_runtime_s', float('nan')):.0f} & "
                    f"{(m5.get('gurobi_runtime_s') if m5.get('status') == 'OPTIMAL' else float('nan')):.0f} & "
                    f"{np.mean(gt):.2f} & {ht} & {min(r['cost'] for r in b):.2f} & {np.mean([r['cost'] for r in b]):.2f} & "
                    f"{np.mean(gb):.2f} & {max(gb):.2f} & {hb} & "
                    f"{np.mean([r['wall_time_s'] for r in b]):.1f}\\\\")
    tab = [r"\begin{tabular}{@{}lrrrrrrrrrrrrr@{}}", r"\toprule",
           r" & & & & \multicolumn{2}{c}{Gurobi time (s)} & \multicolumn{2}{c}{TS-ML} & \multicolumn{6}{c}{BEATS}\\",
           r"\cmidrule(lr){5-6}\cmidrule(lr){7-8}\cmidrule(l){9-14}",
           r" & & & & & & & & \multicolumn{2}{c}{Cost} & \multicolumn{2}{c}{Gap (\%)} & & \\",
           r"\cmidrule(lr){9-10}\cmidrule(lr){11-12}",
           r"Inst. & $n$ & $m$ & Reference & M4 & M5 & Mean & Hits & Best & Mean & Mean & Worst & Hits & Time (s)\\", r"\midrule"]
    tab = tab + [r.replace("nan", "--") for r in rows] + [r"\bottomrule", r"\end{tabular}"]
    open(os.path.join(TAB, "tab_small.tex"), "w").write("\n".join(tab) + "\n")
    mac("valBSmallHits", f"{hits['BEATS']}"); mac("valBSmallRuns", f"{nrun['BEATS']}")
    mac("valBSmallHitsTSML", f"{hits['TS-ML']}")
    mac("valBSmallMean", f"{np.mean([G['BEATS'][i] for i in SMALL]):.2f}")
    mac("valBSmallMeanTSML", f"{np.mean([G['TS-ML'][i] for i in SMALL]):.2f}")
    mac("valBSmallBestAll", "yes" if all(min(gaps(R['BEATS'][i], ref[i]['value'])) <= 0.01 for i in SMALL) else "no")
    summary["small_hits"] = hits

    # ---- large instances --------------------------------------------------
    rows = []; beat_m4 = 0; with_m4 = 0; bound_gaps = []
    for i in LARGE:
        d = C.read_json(C.instance_path(i))
        rv = ref[i]["value"]
        m4 = exact.get(("model4", i), {})
        b = R["BEATS"][i]; t = R["TS-ML"][i]
        gb = gaps(b, rv); gt = gaps(t, rv)
        bestb = min(r["cost"] for r in b)
        if m4.get("objective") is not None:
            with_m4 += 1
            gm4 = 100 * (bestb - m4["objective"]) / m4["objective"]
            beat_m4 += bestb < m4["objective"] - 1e-6
            m4s = f"{m4['objective']:.2f}"; gm4s = f"{gm4:+.2f}"
        else:
            m4s = "--"; gm4s = "--"
        if m4.get("best_bound") is not None:
            gl = 100 * (bestb - m4["best_bound"]) / bestb
            bound_gaps.append(gl); lbs = f"{m4['best_bound']:.1f}"; gls = f"{gl:.2f}"
        else:
            lbs = "--"; gls = "--"
        rows.append(f"{i.split('-')[0]} & {d['num_customers']} & {d['num_depots']} & {m4s} & {lbs} & {rv:.2f} & "
                    f"{np.mean(gt):.2f} & {bestb:.2f} & {np.mean([r['cost'] for r in b]):.2f} & {min(gb):.2f} & {np.mean(gb):.2f} & {gm4s} & {gls} & "
                    f"{np.mean([r['wall_time_s'] for r in b]):.1f}\\\\")
    tab = [r"\begin{tabular}{@{}lrrrrrrrrrrrrr@{}}", r"\toprule",
           r" & & & \multicolumn{2}{c}{Model 4 (1 h)} & & TS-ML & \multicolumn{7}{c}{BEATS}\\",
           r"\cmidrule(lr){4-5}\cmidrule(lr){7-7}\cmidrule(l){8-14}",
           r" & & & & & & gap & \multicolumn{2}{c}{Cost} & \multicolumn{2}{c}{Gap (\%)} & & & \\",
           r"\cmidrule(lr){8-9}\cmidrule(lr){10-11}",
           r"Inst. & $n$ & $m$ & Incumbent & Bound & Best known & Mean & Best & Mean & Best & Mean & vs M4 & vs bound & Time (s)\\",
           r"\midrule"] + rows + [r"\midrule",
           f"Mean & & & & & & {np.mean([G['TS-ML'][i] for i in LARGE]):.2f} & & & "
           f"{np.mean([min(gaps(R['BEATS'][i], ref[i]['value'])) for i in LARGE]):.2f} & "
           f"{np.mean([G['BEATS'][i] for i in LARGE]):.2f} & & & "
           f"{np.mean([np.mean([r['wall_time_s'] for r in R['BEATS'][i]]) for i in LARGE]):.1f}\\\\",
           r"\bottomrule", r"\end{tabular}"]
    open(os.path.join(TAB, "tab_large.tex"), "w").write("\n".join(tab) + "\n")
    mac("valBLargeMean", f"{np.mean([G['BEATS'][i] for i in LARGE]):.2f}")
    mac("valBLargeBestMean", f"{np.mean([min(gaps(R['BEATS'][i], ref[i]['value'])) for i in LARGE]):.2f}")
    mac("valBLargeMeanTSML", f"{np.mean([G['TS-ML'][i] for i in LARGE]):.2f}")
    mac("valBBeatsMFour", str(beat_m4)); mac("valBWithMFour", str(with_m4))
    mac("valBBoundGapMean", f"{np.mean(bound_gaps):.2f}")
    mac("valBBoundGapMin", f"{min(bound_gaps):.2f}"); mac("valBBoundGapMax", f"{max(bound_gaps):.2f}")
    src_counts = {}
    for i in LARGE:
        src_counts[ref[i]["source"]] = src_counts.get(ref[i]["source"], 0) + 1
    summary["large_reference_sources"] = src_counts
    nbk = sum(1 for i in LARGE if any(abs(r["cost"] - ref[i]["value"]) <= 1e-6 * ref[i]["value"] for r in R["BEATS"][i]))
    mac("valBLargeBestKnownByBEATS", str(nbk))
    mac("valBLargeTimeMean", f"{np.mean([np.mean([r['wall_time_s'] for r in R['BEATS'][i]]) for i in LARGE]):.1f}")
    mac("valBLargeTimeMax", f"{max(np.mean([r['wall_time_s'] for r in R['BEATS'][i]]) for i in LARGE):.0f}")

    # ---- ablation on 01-24 ------------------------------------------------
    abl = [("BEATS-noSP", "without set partitioning"), ("BEATS-noUCB", "cyclic diversification instead of the bandit"),
           ("BEATS-noElastic", "without elastic fleet moves"), ("BEATS-noLists", "without granular candidate lists"),
           ("Core", "without the bandit and set partitioning"), ("BEATS-learned", "with the learned depot partition"),
           ("TS-ML", "TS-ML (earlier version, Section~\\ref{sec:earlier})")]
    tests = []
    for k, _ in abl:
        tests.append(paired(G[k], G["BEATS"], LARGE))
    adj = holm([t["p"] for t in tests])
    rows = [r"\begin{tabular}{@{}lrrrrrrr@{}}", r"\toprule",
            r" & \multicolumn{2}{c}{01--10} & \multicolumn{5}{c}{11--24}\\",
            r"\cmidrule(lr){2-3}\cmidrule(l){4-8}",
            r"Variant & Mean gap & Hits & Mean gap & $\Delta$ vs BEATS & Holm $p$ & BEATS better & Time (s)\\", r"\midrule",
            f"BEATS & {np.mean([G['BEATS'][i] for i in SMALL]):.2f} & {hits['BEATS']} & "
            f"{np.mean([G['BEATS'][i] for i in LARGE]):.2f} & & & & "
            f"{np.mean([np.mean([r['wall_time_s'] for r in R['BEATS'][i]]) for i in LARGE]):.1f}\\\\"]
    abl_summary = {}
    for (k, label), t, pa in zip(abl, tests, adj):
        sm = [G[k][i] for i in SMALL if i in G[k]]
        hs = sum(sum(g <= 0.01 for g in gaps(R[k][i], ref[i]["value"])) for i in SMALL if R[k][i])
        smean = f"{np.mean(sm):.2f}" if len(sm) == 10 else "--"
        shits = str(hs) if len(sm) == 10 else "--"
        tl = np.mean([np.mean([r["wall_time_s"] for r in R[k][i]]) for i in LARGE])
        rows.append(f"{label[0].upper() + label[1:]} & {smean} & {shits} & {np.mean([G[k][i] for i in LARGE]):.2f} & "
                    f"{t['delta']:+.2f} & {'$<$0.001' if pa < 1e-3 else f'{pa:.3f}'} & {t['n'] - t['better']}/{t['n']} & {tl:.1f}\\\\")
        abl_summary[k] = dict(t, p_holm=pa, small_mean=smean, small_hits=shits, large_mean=float(np.mean([G[k][i] for i in LARGE])), time=float(tl))
        tag = {"BEATS-noSP": "NoSP", "BEATS-noUCB": "NoUCB", "BEATS-noElastic": "NoEl", "BEATS-noLists": "NoLists",
               "Core": "Core", "BEATS-learned": "Learned", "TS-ML": "TSML"}[k]
        mac(f"valBAbl{tag}Mean", f"{np.mean([G[k][i] for i in LARGE]):.2f}")
        mac(f"valBAbl{tag}D", f"{t['delta']:+.2f}")
        mac(f"valBAbl{tag}P", "< 0.001" if pa < 1e-3 else f"= {pa:.3f}")
        mac(f"valBAbl{tag}B", f"{t['n'] - t['better']}/{t['n']}")
        if smean != "--":
            mac(f"valBAbl{tag}SmallHits", shits)
    rows += [r"\bottomrule", r"\end{tabular}"]
    open(os.path.join(TAB, "tab_ablation.tex"), "w").write("\n".join(rows) + "\n")
    summary["ablation_0124"] = abl_summary
    # the $\Delta$ column is (variant - BEATS); "BEATS better" counts instances where BEATS has the lower mean

    # ---- figure: per-instance ablation ---------------------------------
    fig, ax = plt.subplots(figsize=(7.2, 3.3))
    order = LARGE
    xs = np.arange(len(order))
    show = [("TS-ML", C_TSML, "x"), ("BEATS-noElastic", NOEL, "v"), ("BEATS-noLists", NOLISTS, "s"),
            ("BEATS-noUCB", NOUCB, "^"), ("BEATS-noSP", NOSP, "D"), ("BEATS", INK, "o")]
    for k, col, mk in show:
        ax.plot(xs, [G[k][i] for i in order], linestyle="none", marker=mk, ms=6 if k == "BEATS" else 5,
                color=col, markeredgecolor="white" if mk != "x" else col, markeredgewidth=0.6 if mk != "x" else 1.2,
                label=k, zorder=3 if k == "BEATS" else 2)
    ax.set_xticks(xs); ax.set_xticklabels([i[:2] for i in order])
    ax.set_xlabel("Instance"); ax.set_ylabel("Mean gap to best known (%)")
    ax.set_yscale("symlog", linthresh=1.0)
    ax.set_ylim(0, 25)
    ax.yaxis.set_major_locator(FixedLocator([0, 0.5, 1, 2, 5, 10, 20])); ax.yaxis.set_major_formatter(_PLAIN)
    ax.yaxis.set_minor_locator(NullLocator())
    ax.grid(axis="y", color=GRID, linewidth=0.7)
    ax.legend(ncol=6, fontsize=7.5, frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.0), handletextpad=0.3, columnspacing=1.0)
    fig.savefig(os.path.join(FIG, "fig_ablation.pdf")); fig.savefig(os.path.join(FIG, "fig_ablation.png")); plt.close(fig)

    # ---- figure: convergence on 11-24 ------------------------------------
    grid = np.logspace(-0.5, math.log10(500), 60)

    def curve(rs, refv):
        out = []
        for r in rs:
            pts = [(0.0, r["openings"][0]["initial_cost"])]
            for o in r["openings"]:
                c = o["convergence"]
                pts += list(zip(c["elapsed_s"], c["best_cost"]))
            pts.append((r["wall_time_s"], r["cost"]))
            pts.sort()
            vals, best, j = [], math.inf, 0
            for t in grid:
                while j < len(pts) and pts[j][0] <= t:
                    best = min(best, pts[j][1]); j += 1
                vals.append(100 * (best - refv) / refv if best < math.inf else np.nan)
            out.append(vals)
        return np.array(out, float)

    fig, ax = plt.subplots(figsize=(6.6, 3.2))
    # TS-ML in brick red here: its usual dark gray is too close to the slate blue of BEATS in a line plot
    for k, col, lab in (("TS-ML", "#B23A48", "TS-ML"), ("Core", CORE, "lists + elastic + budget"),
                        ("BEATS-noSP", NOSP, "+ bandit"), ("BEATS", INK, "+ bandit + set partitioning (BEATS)")):
        M = np.vstack([curve(R[k][i], ref[i]["value"]) for i in LARGE])
        ax.plot(grid, np.nanmean(M, axis=0), color=col, lw=2.2 if k == "BEATS" else 1.8, label=lab)
    ax.set_xscale("log"); ax.set_xlabel("Wall time (s, log scale)"); ax.set_ylabel("Mean gap to best known (%)")
    ax.set_ylim(bottom=0); ax.grid(color=GRID, linewidth=0.7); ax.legend(frameon=False, fontsize=8)
    fig.savefig(os.path.join(FIG, "fig_convergence.pdf")); fig.savefig(os.path.join(FIG, "fig_convergence.png")); plt.close(fig)

    # ---- bandit and SP statistics (11-24 runs of BEATS) ------------------
    arms = ["location", "random", "cluster", "depot zone"]
    ch = np.zeros(4); su = np.zeros(4); spr = []
    for i in LARGE + SMALL:
        for r in R["BEATS"][i]:
            st = variant_info(r)["guidance_stats"]
            ch += np.array(st["bandit_choices"]); su += np.array(st["bandit_successes"])
            if st.get("sp"):
                s = st["sp"]
                final = s.get("after_intensify", s["tabu_cost"])
                spr.append({"inst": i, "pool": s["pool_routes"], "gain": 100 * (s["tabu_cost"] - final) / s["tabu_cost"],
                            "sec": s["total_seconds"], "opt": s["status"] == 2})
    shares = ch / ch.sum(); rates = su / np.maximum(ch, 1)
    for a, sh, rt in zip(("Location", "Random", "Cluster", "Zone"), shares, rates):
        mac(f"valBArm{a}Share", f"{100 * sh:.0f}"); mac(f"valBArm{a}Rate", f"{100 * rt:.0f}")
    big = [x for x in spr if x["inst"] in LARGE]
    mac("valBSpImproved", str(sum(x["gain"] > 1e-9 for x in big))); mac("valBSpRuns", str(len(big)))
    mac("valBSpGainMean", f"{np.mean([x['gain'] for x in big]):.2f}"); mac("valBSpGainMax", f"{max(x['gain'] for x in big):.2f}")
    mac("valBSpPoolMean", f"{np.mean([x['pool'] for x in big]):.0f}"); mac("valBSpPoolMax", f"{max(x['pool'] for x in big)}")
    mac("valBSpSecMean", f"{np.mean([x['sec'] for x in big]):.2f}"); mac("valBSpSecMax", f"{max(x['sec'] for x in big):.1f}")
    mac("valBSpOpt", str(sum(x["opt"] for x in big)))
    summary["bandit"] = {"choices": ch.tolist(), "successes": su.tolist()}

    # single panel (Rahma's review, 2026-12-18): the set-partitioning gain against the pool size was not
    # used in the text, whose numbers come from the macros above
    fig, ax = plt.subplots(figsize=(5.0, 3.0))
    ax.bar(["location", "random", "cluster", "depot\nzone"], 100 * shares, color=INK, width=0.6)
    ax.set_ylabel("Share of the choices (%)")
    ax.set_ylim(0, 38)
    ax.grid(axis="y", color=GRID, linewidth=0.7)
    for xpos, rt in enumerate(rates):
        ax.text(xpos, 100 * shares[xpos] + 1, f"reward {100 * rt:.0f}%", ha="center", fontsize=8)
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "fig_bandit_sp.pdf")); fig.savefig(os.path.join(FIG, "fig_bandit_sp.png")); plt.close(fig)

    # ---- new instance sets -------------------------------------------------
    sets = instance_sets()
    man = manifests()
    variants = all_newinst_variants()
    setrows = []
    for key, name, use in (("tuning", "Tuning", "choice of the list length $k$"),
                           ("held_out", "Held-out", "ablation of the learned openings"),
                           ("development", "Development", "tests of every component (rules fixed before the runs)"),
                           ("fresh_a", "Fresh A", "check of the method without bandit and set partitioning"),
                           ("fresh_b", "Fresh B", "final test of BEATS")):
        I = sets[key]
        ncs = [C.n_customers(i) for i in I]; nds = [int(i.split("-nD")[1]) for i in I]
        lat = sum(man[i]["layout"] == "lattice" for i in I)
        setrows.append(f"{name} & {len(I)} & {len(I) - lat} & {lat} & {min(ncs)}--{max(ncs)} & {min(nds)}--{max(nds)} & {use}\\\\")
        mac(f"valBSet{name.replace(' ', '').replace('-', '')}N", str(len(I)))
    tab = [r"\begin{tabularx}{\textwidth}{@{}lrrrrrX@{}}", r"\toprule",
           r"Set & Instances & Random & Lattice & $n$ & $m$ & Use\\", r"\midrule"] + setrows + [r"\bottomrule", r"\end{tabularx}"]
    open(os.path.join(TAB, "tab_newsets.tex"), "w").write("\n".join(tab) + "\n")

    def set_table(key, methods):
        I = sets[key]
        refn = newset_reference(I, variants)
        out = {}
        for m in methods:
            g = {i: float(np.mean(gaps(runs_in(nfolder(m), i), refn[i]))) for i in I}
            w = float(np.mean([r["wall_time_s"] for i in I for r in runs_in(nfolder(m), i)]))
            out[m] = {"gap": g, "all": float(np.mean(list(g.values()))),
                      "random": float(np.mean([g[i] for i in I if man[i]["layout"] == "random"])),
                      "lattice": float(np.mean([g[i] for i in I if man[i]["layout"] == "lattice"])), "time": w}
        return I, out

    # final test on fresh set B and BEATS on the other evaluation sets
    eval_sets = [("fresh_b", "Fresh B", "BEATS" if os.path.isdir(os.path.join(NEW, "BEATS", sets["fresh_b"][0])) else "K8-x2-noML-UCB-SP"),
                 ("fresh_a", "Fresh A", "BEATS"), ("held_out", "Held-out", "BEATS")]
    rows = []; fin = {}; hils_sets = {}
    for key, name, bname in eval_sets:
        if key == "fresh_b":
            bname = "K8-x2-noML-UCB-SP"
        if not all(runs_in(os.path.join(NEW, bname), i) for i in sets[key]):
            continue
        has_h = all(len(runs_in(HILSD, i)) == 10 for i in sets[key])
        meths = [bname, "K8-x2-noML", "G-none"] + (["HILS"] if has_h else [])
        I, res = set_table(key, meths)
        tb = paired(res[bname]["gap"], res["K8-x2-noML"]["gap"], I)
        tt = paired(res[bname]["gap"], res["G-none"]["gap"], I)
        fin[key] = {"res": {m: {k: v for k, v in res[m].items() if k != "gap"} for m in res}, "vs_core": tb, "vs_tsml": tt}
        if has_h:
            th = paired(res[bname]["gap"], res["HILS"]["gap"], I)
            fin[key]["vs_hils"] = th
            hils_sets[key] = (name, I, res[bname]["gap"], res["HILS"]["gap"], res[bname]["time"], res["HILS"]["time"], th)
        for m, lab in ((bname, "BEATS"), ("K8-x2-noML", "Lists + elastic + budget"), ("G-none", "TS-ML"), ("HILS", "HILS-RVRP")):
            if m not in res:
                continue
            x = res[m]
            rows.append(f"{name if m == bname else ''} & {lab} & {x['all']:.2f} & {x['random']:.2f} & {x['lattice']:.2f} & {x['time']:.1f}\\\\")
        rows.append(r"\addlinespace")
        tagn = name.replace(" ", "").replace("-", "")
        mac(f"valBFin{tagn}Beats", f"{res[bname]['all']:.2f}"); mac(f"valBFin{tagn}Core", f"{res['K8-x2-noML']['all']:.2f}")
        mac(f"valBFin{tagn}TSML", f"{res['G-none']['all']:.2f}")
        mac(f"valBFin{tagn}BeatsLatt", f"{res[bname]['lattice']:.2f}"); mac(f"valBFin{tagn}TSMLLatt", f"{res['G-none']['lattice']:.2f}")
        mac(f"valBFin{tagn}VsCoreP", fmt_p(tb["p"])); mac(f"valBFin{tagn}VsCoreB", f"{tb['better']}/{tb['n']}")
        mac(f"valBFin{tagn}VsTSMLP", fmt_p(tt["p"])); mac(f"valBFin{tagn}VsTSMLB", f"{tt['better']}/{tt['n']}")
        mac(f"valBFin{tagn}BeatsTime", f"{res[bname]['time']:.0f}"); mac(f"valBFin{tagn}TSMLTime", f"{res['G-none']['time']:.0f}")
    if rows and rows[-1] == r"\addlinespace":
        rows = rows[:-1]
    tab = [r"\begin{tabular}{@{}llrrrr@{}}", r"\toprule", r"Set & Method & All & Random & Lattice & Time (s)\\", r"\midrule"] + rows + [r"\bottomrule", r"\end{tabular}"]
    open(os.path.join(TAB, "tab_fresh.tex"), "w").write("\n".join(tab) + "\n")
    summary["fresh"] = fin

    # ---- comparison with HILS-RVRP (reimplementation, same time budget) -----------
    hb_rows = []; hpts = []; hils_summary = []
    bench_ok = all(len(R["HILS"][i]) == 10 for i in C.INSTANCES)
    if bench_ok:
        groups = [("01--10", SMALL), ("11--24", LARGE)]
        for gname, I in groups:
            gb_ = {i: G["BEATS"][i] for i in I}; gh_ = {i: G["HILS"][i] for i in I}
            t = paired(gb_, gh_, I)
            tb_ = np.mean([np.mean([r["wall_time_s"] for r in R["BEATS"][i]]) for i in I])
            th_ = np.mean([np.mean([r["wall_time_s"] for r in R["HILS"][i]]) for i in I])
            hb_rows.append((gname, len(I), np.mean(list(gb_.values())), np.mean(list(gh_.values())), t, tb_, th_, I, gb_, gh_))
            for i in I:
                hpts.append((gname, gh_[i], gb_[i]))
        hitsH = sum(g <= 0.01 for i in SMALL for g in gaps(R["HILS"][i], ref[i]["value"]))
        mac("valBHilsSmallHits", str(hitsH))
        mac("valBHilsSmallBestAll", "yes" if all(min(gaps(R["HILS"][i], ref[i]["value"])) <= 0.01 for i in SMALL) else "no")
        mac("valBHilsSmallMean", f"{np.mean([G['HILS'][i] for i in SMALL]):.2f}")
        mac("valBHilsLargeMean", f"{np.mean([G['HILS'][i] for i in LARGE]):.2f}")
        mac("valBHilsLargeBestMean", f"{np.mean([min(gaps(R['HILS'][i], ref[i]['value'])) for i in LARGE]):.2f}")
        nbkH = sum(1 for i in LARGE if any(abs(r["cost"] - ref[i]["value"]) <= 1e-6 * ref[i]["value"] for r in R["HILS"][i]))
        mac("valBHilsLargeBestKnown", str(nbkH))
        rl = [r for i in LARGE for r in R["HILS"][i]]
        mac("valBHilsRestartsLargeMean", f"{np.mean([r['restarts'] for r in rl]):.1f}")
        mac("valBHilsRestartsLargeOne", str(sum(r["restarts"] <= 1 for r in rl)))
        mac("valBHilsRestartsLargeRuns", str(len(rl)))
        mac("valBHilsRestartsSmallFull", str(sum(r["restarts"] >= 30 for i in SMALL for r in R["HILS"][i])))
        big = [i for i in LARGE if C.n_customers(i) >= 150]
        mac("valBHilsRestartsBigMax", str(max(r["restarts"] for i in big for r in R["HILS"][i])))
        mac("valBHilsSpImproved", str(sum(any(st_.get("improved") for st_ in r["sp"]) for r in rl)))
        summary["hils_bench"] = {r[0]: {"beats": r[2], "hils": r[3], "test": r[4]} for r in hb_rows}
    for key in ("fresh_b", "fresh_a", "held_out"):
        if key in hils_sets:
            name, I, gb_, gh_, tb_, th_, t = hils_sets[key]
            hb_rows.append((name, len(I), np.mean(list(gb_.values())), np.mean(list(gh_.values())), t, tb_, th_, I, gb_, gh_))
            for i in I:
                hpts.append((name, gh_[i], gb_[i]))
    # layout of the comparison with HILS-RVRP: lattice against random instances
    bench_lat = [i for i in C.INSTANCES if i[:2] in ("15", "22", "23", "24")]
    lay = {"random": [], "lattice": []}
    for gname, nI, mb, mh, t, tb_, th_, I, gb_, gh_ in hb_rows:
        for i in I:
            L = ("lattice" if i in bench_lat else "random") if gname in ("01--10", "11--24") else man[i]["layout"]
            lay[L].append((gb_[i], gh_[i]))
    for L, v in lay.items():
        if v:
            tag = L.capitalize()
            mac(f"valBHils{tag}N", str(len(v)))
            mac(f"valBHils{tag}BeatsGap", f"{np.mean([a for a, _ in v]):.2f}")
            mac(f"valBHils{tag}HilsGap", f"{np.mean([b for _, b in v]):.2f}")
            mac(f"valBHils{tag}BeatsBetter", str(sum(a < b - 1e-9 for a, b in v)))
            mac(f"valBHils{tag}HilsBetter", str(sum(b < a - 1e-9 for a, b in v)))
            if len(v) >= 6:
                mac(f"valBHils{tag}P", fmt_p(float(wilcoxon([a for a, _ in v], [b for _, b in v]).pvalue)))
    # mean number of routes of BEATS and HILS-RVRP by layout (new instances), and of the best known solutions
    rts = {"random": {"BEATS": [], "HILS": [], "ref": []}, "lattice": {"BEATS": [], "HILS": [], "ref": []}}
    for key in ("fresh_b", "fresh_a", "held_out"):
        if key not in hils_sets:
            continue
        bfold = "K8-x2-noML-UCB-SP" if key == "fresh_b" else "BEATS"
        allv = all_newinst_variants()
        for i in sets[key]:
            L = man[i]["layout"]
            rb = runs_in(nfolder(bfold), i); rh = runs_in(HILSD, i)
            rts[L]["BEATS"].append(np.mean([r["n_routes"] for r in rb])); rts[L]["HILS"].append(np.mean([r["n_routes"] for r in rh]))
            best = min([r for v in allv for r in runs_in(os.path.join(NEW, v), i)] + rh, key=lambda r: r["cost"])
            rts[L]["ref"].append(best["n_routes"])
    for L, d in rts.items():
        if d["BEATS"]:
            tag = L.capitalize()
            mac(f"valBHils{tag}RoutesBeats", f"{np.mean(d['BEATS']):.1f}"); mac(f"valBHils{tag}RoutesHils", f"{np.mean(d['HILS']):.1f}")
            mac(f"valBHils{tag}RoutesRef", f"{np.mean(d['ref']):.1f}")
    summary["hils_routes_by_layout"] = {L: {k: float(np.mean(v)) for k, v in d.items() if v} for L, d in rts.items()}
    if hb_rows:
        ps = holm([r[4]["p"] for r in hb_rows])
        lines = []
        for (gname, nI, mb, mh, t, tb_, th_, I, gb_, gh_), pa in zip(hb_rows, ps):
            hw = sum(gh_[i] < gb_[i] - 1e-9 for i in I)
            lines.append(f"{gname} & {nI} & {mb:.2f} & {mh:.2f} & {mh - mb:+.2f} & {fmt_p(pa).replace('<', '$<$')} & "
                         f"{t['better']} & {hw} & {tb_:.1f} & {th_:.1f}" + r"\\")
            tag = gname.replace("--", "").replace(" ", "").replace("-", "")
            tag = {"0110": "Small", "1124": "Large"}.get(tag, tag)
            mac(f"valBHils{tag}D", f"{mh - mb:+.2f}"); mac(f"valBHils{tag}P", fmt_p(pa))
            mac(f"valBHils{tag}B", f"{t['better']}/{t['n']}"); mac(f"valBHils{tag}HilsBetter", str(hw))
            mac(f"valBHils{tag}Gap", f"{mh:.2f}"); mac(f"valBHils{tag}BeatsGap", f"{mb:.2f}")
            mac(f"valBHils{tag}TimeBeats", f"{tb_:.0f}"); mac(f"valBHils{tag}TimeHils", f"{th_:.0f}")
            hils_summary.append([gname, nI, mb, mh, mh - mb, pa, t["better"], hw, tb_, th_])
        tab = [r"\begin{tabular}{@{}lrrrrrrrrr@{}}", r"\toprule",
               r" & & \multicolumn{2}{c}{Mean gap (\%)} & & & \multicolumn{2}{c}{Instances better} & \multicolumn{2}{c}{Time (s)}\\",
               r"\cmidrule(lr){3-4}\cmidrule(lr){7-8}\cmidrule(l){9-10}",
               r"Instances & $N$ & BEATS & HILS-RVRP & $\Delta$ & Holm $p$ & BEATS & HILS-RVRP & BEATS & HILS-RVRP\\", r"\midrule"]
        tab += lines + [r"\bottomrule", r"\end{tabular}"]
        open(os.path.join(TAB, "tab_hils.tex"), "w").write("\n".join(tab) + "\n")
        summary["hils_groups"] = {r[0]: {"beats": r[2], "hils": r[3], "test": r[4], "time_beats": r[5], "time_hils": r[6]} for r in hb_rows}
        # figure: instance means, HILS-RVRP against BEATS (colour: layout, marker: group of instances)
        bench_lat = ("15", "22", "23", "24")
        def layout_of(g, i):
            return ("lattice" if i[:2] in bench_lat else "random") if g in ("01--10", "11--24") else man[i]["layout"]
        pts_l = []
        for gname, nI, mb, mh, t, tb_, th_, I, gb_, gh_ in hb_rows:
            for i in I:
                pts_l.append((gname, layout_of(gname, i), gh_[i], gb_[i]))
        fig, ax = plt.subplots(figsize=(6.4, 4.6))
        lcol = {"random": RANDOM, "lattice": LATTICE}
        mks = {"01--10": "s", "11--24": "D", "Fresh B": "o", "Fresh A": "^", "Held-out": "v"}
        top = max(max(x, y) for _, _, x, y in pts_l) * 1.05
        ax.plot([0, top], [0, top], color=MUTED, lw=0.9, ls="--", zorder=0)
        for (gname, L, x, y) in pts_l:
            ax.scatter([x], [y], s=30, marker=mks[gname], color=lcol[L], edgecolor="white", linewidth=0.6, zorder=2)
        ax.set_xlim(0, top); ax.set_ylim(0, top)
        ax.set_xlabel("HILS-RVRP: mean gap to the reference (%)")
        ax.set_ylabel("BEATS: mean gap to the reference (%)")
        ax.grid(color=GRID, linewidth=0.7)
        from matplotlib.lines import Line2D
        from matplotlib.patches import Patch
        hand = [Patch(color=lcol[L], label=f"{L} layout") for L in ("random", "lattice")]
        hand += [Line2D([], [], ls="none", marker=mks[g], color=MUTED, label=g.replace("--", "\u2013")) for g in mks]
        ax.legend(handles=hand, frameon=False, fontsize=8, loc="upper left", bbox_to_anchor=(1.01, 1.0))
        fig.tight_layout(); fig.savefig(os.path.join(FIG, "fig_hils.pdf")); fig.savefig(os.path.join(FIG, "fig_hils.png")); plt.close(fig)

    # per-instance figure of fresh set B
    I, res = set_table("fresh_b", ["K8-x2-noML-UCB-SP", "K8-x2-noML", "G-none"])
    I2 = sorted(I, key=lambda i: (man[i]["layout"], C.n_customers(i)))
    fig, ax = plt.subplots(figsize=(7.2, 3.0))
    xs = np.arange(len(I2))
    for m, col, mk, lab in (("G-none", C_TSML, "x", "TS-ML"), ("K8-x2-noML", CORE, "^", "lists + elastic + budget"),
                            ("K8-x2-noML-UCB-SP", INK, "o", "BEATS")):
        ax.plot(xs, [res[m]["gap"][i] for i in I2], linestyle="none", marker=mk, ms=5, color=col, label=lab,
                markeredgecolor="white" if mk != "x" else col, markeredgewidth=0.5 if mk != "x" else 1.1)
    nl = sum(man[i]["layout"] == "lattice" for i in I2)
    ax.axvline(nl - 0.5, color="#8A8A8A", lw=0.8, ls=":")
    ax.text(nl / 2 - 0.5, ax.get_ylim()[1] * 0.92, "lattice", ha="center", fontsize=8, color=MUTED)
    ax.text(nl + (len(I2) - nl) / 2, ax.get_ylim()[1] * 0.92, "random", ha="center", fontsize=8, color=MUTED)
    ax.set_xticks(xs); ax.set_xticklabels([C.n_customers(i) for i in I2], fontsize=6.5, rotation=90)
    ax.set_xlabel("Instances of fresh set B, by layout and number of customers")
    ax.set_ylabel("Mean gap to best run (%)"); ax.grid(axis="y", color=GRID, linewidth=0.7)
    ax.legend(frameon=False, fontsize=8, loc="upper right", bbox_to_anchor=(1.0, 0.85))
    fig.savefig(os.path.join(FIG, "fig_fresh.pdf")); fig.savefig(os.path.join(FIG, "fig_fresh.png")); plt.close(fig)

    # ---- development set: component tests (step E and the combination) ----
    I = sets["development"]
    dev_vars = ["K8-x2-noML", "K8-x2-noML-SP", "K8-x2-noML-UCB", "K8-x2-noML-RND", "K8-x2-noML-UCB-SP"]
    refd = {i: min(r["cost"] for v in dev_vars for r in runs_in(os.path.join(NEW, v), i)) for i in I}
    gd = {v: {i: float(np.mean(gaps(runs_in(os.path.join(NEW, v), i), refd[i]))) for i in I} for v in dev_vars}
    td = {v: float(np.mean([r["wall_time_s"] for i in I for r in runs_in(os.path.join(NEW, v), i)])) for v in dev_vars}
    comps = [("K8-x2-noML-SP", "K8-x2-noML"), ("K8-x2-noML-UCB", "K8-x2-noML"), ("K8-x2-noML-RND", "K8-x2-noML"),
             ("K8-x2-noML-UCB", "K8-x2-noML-RND"), ("K8-x2-noML-UCB-SP", "K8-x2-noML-UCB")]
    pt = [paired(gd[a], gd[b], I) for a, b in comps]
    pa = holm([t["p"] for t in pt])
    lab = {"K8-x2-noML": "Lists + elastic + budget", "K8-x2-noML-SP": "+ set partitioning", "K8-x2-noML-UCB": "+ bandit",
           "K8-x2-noML-RND": "+ random choice (control)", "K8-x2-noML-UCB-SP": "+ bandit + set partitioning (BEATS)"}
    rows = [r"\begin{tabular}{@{}lrr@{}}", r"\toprule", r"Variant & Mean gap (\%) & Time (s)\\", r"\midrule"]
    rows += [f"{lab[v]} & {np.mean(list(gd[v].values())):.2f} & {td[v]:.1f}\\\\" for v in dev_vars]
    rows += [r"\midrule", r"Comparison & $\Delta$ & Holm $p$, better\\", r"\midrule"]
    for (a, b), t, p in zip(comps, pt, pa):
        rows.append(f"{lab[a].lstrip('+ ')} vs {lab[b].lstrip('+ ')} & {t['delta']:+.2f} & {'$<$0.001' if p < 1e-3 else f'{p:.3f}'}, {t['better']}/{t['n']}\\\\")
    rows += [r"\bottomrule", r"\end{tabular}"]
    open(os.path.join(TAB, "tab_development.tex"), "w").write("\n".join(rows) + "\n")
    tg = {"K8-x2-noML-SP": "SP", "K8-x2-noML-UCB": "UCB", "K8-x2-noML-RND": "RND", "K8-x2-noML-UCB-SP": "Beats", "K8-x2-noML": "Core"}
    for v in dev_vars:
        mac(f"valBDev{tg[v]}", f"{np.mean(list(gd[v].values())):.2f}"); mac(f"valBDev{tg[v]}Time", f"{td[v]:.0f}")
    for (a, b), t, p in zip(comps, pt, pa):
        base = f"valBDev{tg[a]}Vs{tg[b]}"
        mac(base + "D", f"{t['delta']:+.2f}"); mac(base + "P", "< 0.001" if p < 1e-3 else f"= {p:.3f}"); mac(base + "B", f"{t['better']}/{t['n']}")
    summary["development"] = {"gap": {v: float(np.mean(list(gd[v].values()))) for v in dev_vars}, "time": td}

    # equal-time check of the bandit on the development set
    def cost_at(r, limit):
        best = r["cost"] if r["wall_time_s"] <= limit else math.inf
        for o in r["openings"]:
            c = o["convergence"]
            best = min([best] + [b for t, b in zip(c["elapsed_s"], c["best_cost"]) if t <= limit])
        return best if best < math.inf else r["openings"][0]["initial_cost"]
    gk, gu = [], []
    for i in I:
        k = {r["seed"]: r for r in runs_in(os.path.join(NEW, "K8-x2-noML"), i)}
        u = {r["seed"]: r for r in runs_in(os.path.join(NEW, "K8-x2-noML-UCB"), i)}
        ss = sorted(set(k) & set(u))
        gk.append(np.mean([100 * (k[s]["cost"] - refd[i]) / refd[i] for s in ss]))
        gu.append(np.mean([100 * (cost_at(u[s], k[s]["wall_time_s"]) - refd[i]) / refd[i] for s in ss]))
    gk, gu = np.array(gk), np.array(gu)
    mac("valBEqtCore", f"{gk.mean():.2f}"); mac("valBEqtUCB", f"{gu.mean():.2f}")
    mac("valBEqtP", fmt_p(float(wilcoxon(gu, gk).pvalue))); mac("valBEqtB", f"{int((gu < gk).sum())}/{len(I)}")

    # ---- learned depot partition: all comparisons --------------------------
    lrows = []; learned_detail = []

    def lcmp(name, setkey, a, b, folder_kind, ref_vars):
        if folder_kind == "new":
            II = sets[setkey]
            rr = {i: min(r["cost"] for v in ref_vars for r in runs_in(os.path.join(NEW, v), i)) for i in II}
            ga = {i: float(np.mean(gaps(runs_in(os.path.join(NEW, a), i), rr[i]))) for i in II}
            gb = {i: float(np.mean(gaps(runs_in(os.path.join(NEW, b), i), rr[i]))) for i in II}
        else:
            II = LARGE
            ga = inst_means(lambda i: os.path.join(ORA, a), II, {i: ref[i]["value"] for i in II})
            gb = inst_means(lambda i: os.path.join(ORA, b), II, {i: ref[i]["value"] for i in II})
        t = paired(ga, gb, II)
        learned_detail.append((name.replace("--", "-"), a, b, II, ga, gb))
        return name, t, float(np.mean(list(ga.values()))), float(np.mean(list(gb.values())))
    comps_l = [
        lcmp("Instances 11--24, learned vs savings opening", None, "K8-x2", "K8-x2-noML", "bench", None),
        lcmp("Held-out set, learned vs savings opening", "held_out", "K8-x2", "K8-x2-noML", "new", ["K8-x2", "K8-x2-noML"]),
        lcmp("Development set, learned vs savings opening", "development", "K8-x2", "K8-x2-noML", "new", ["K8-x2", "K8-x2-noML"]),
        lcmp("Development set, learned openings for every type vs savings", "development", "K8-x2-LT", "K8-x2-noML", "new", ["K8-x2-noML", "K8-x2-LT", "K8-x2-LB"]),
        lcmp("Development set, both openings vs savings", "development", "K8-x2-LB", "K8-x2-noML", "new", ["K8-x2-noML", "K8-x2-LT", "K8-x2-LB"]),
        lcmp("Instances 11--24, BEATS with vs without learned partition", None, "BEATS-learned", "K8-x2-noML-UCB-SP", "bench", None),
    ]
    for (name, t, ma, mb), tag in zip(comps_l, ("Bench", "Hold", "Dev", "LT", "LB", "Beats")):
        lrows.append(f"{name} & {ma:.2f} & {mb:.2f} & {t['delta']:+.2f} & {fmt_p(t['p']).replace('= ', '').replace('< ', '$<$')} & {t['better']}/{t['n']}\\\\")
        mac(f"valBLearn{tag}A", f"{ma:.2f}"); mac(f"valBLearn{tag}B", f"{mb:.2f}"); mac(f"valBLearn{tag}D", f"{t['delta']:+.2f}")
        mac(f"valBLearn{tag}P", fmt_p(t["p"])); mac(f"valBLearn{tag}Better", f"{t['better']}/{t['n']}")
    tab = [r"\begin{tabularx}{\textwidth}{@{}Xrrrrr@{}}", r"\toprule",
           r"Comparison (first variant vs second) & First & Second & $\Delta$ & $p$ & First better\\", r"\midrule"] + lrows + [r"\bottomrule", r"\end{tabularx}"]
    open(os.path.join(TAB, "tab_learned.tex"), "w").write("\n".join(tab) + "\n")

    # classifier evaluation (results/ml_analysis, independent of any solver reference)
    mla = C.read_json(PARTITION_ANALYSIS)
    summary["ml_loo_summary"] = mla.get("loo_summary")

    # route counts: learned vs savings openings on the held-out set
    II = sets["held_out"]
    rr = {i: min((r["cost"], r["n_routes"]) for v in ("K8-x2", "K8-x2-noML") for r in runs_in(os.path.join(NEW, v), i)) for i in II}
    route_rows = {}
    fig, axs = plt.subplots(1, 2, figsize=(7.8, 3.3), sharey=True)
    for ax, v, ttl in ((axs[0], "K8-x2", "(a) Learned opening"), (axs[1], "K8-x2-noML", "(b) Savings opening")):
        for i in II:
            rs = runs_in(os.path.join(NEW, v), i)
            st = np.mean([r["openings"][0]["initial_routes"] for r in rs]); fn = np.mean([r["n_routes"] for r in rs])
            route_rows.setdefault(i, [i, man[i]["layout"], rr[i][1]]).extend([float(st), float(fn)])
            col = LATTICE if man[i]["layout"] == "lattice" else RANDOM
            ax.annotate("", xy=(rr[i][1], fn), xytext=(rr[i][1], st), arrowprops=dict(arrowstyle="->", color=col, lw=1.1))
            ax.plot([rr[i][1]], [fn], "o", ms=3, color=col)
        lim = [0, 50]
        ax.plot(lim, lim, color=MUTED, lw=0.8, ls="--")
        ax.set_xlim(0, 25); ax.set_ylim(0, 50)
        ax.set_title(ttl, fontsize=10, loc="left"); ax.set_xlabel("Routes of the best run")
        ax.grid(color=GRID, linewidth=0.7)
    axs[0].set_ylabel("Routes (opening \u2192 final solution)")
    axs[1].plot([], [], color=LATTICE, label="lattice"); axs[1].plot([], [], color=RANDOM, label="random")
    axs[1].legend(frameon=False, fontsize=8, loc="upper right")
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "fig_learned_routes.pdf")); fig.savefig(os.path.join(FIG, "fig_learned_routes.png")); plt.close(fig)

    # ---- illustrative solutions -----------------------------------------
    fig, axs = plt.subplots(1, 2, figsize=(7.6, 4.3))
    # color = vehicle type (ordinal, from the smallest to the largest vehicle). An edge that would
    # pass over a node it does not visit is drawn as a dashed curve around that node.
    # ttp/ovrp colours of five distinct hue families (Set2 orange, ttp GOOD mint, ovrp LEARN purple,
    # BrickRed, Navy): pairwise OKLab distance at least 10 for normal and simulated colour-blind vision
    TYPE_COLORS = ["#FC8D62", "#80CDB4", "#B482C8", "#B23A48", "#1F3864"]

    def bezier(p0, c, p1, m=40):
        t = np.linspace(0, 1, m)[:, None]
        return (1 - t) ** 2 * np.array(p0) + 2 * (1 - t) * t * np.array(c) + t ** 2 * np.array(p1)

    for ax, inst in zip(axs, ("21-nC100-nD4", "22-nC160-nD4")):
        d = C.read_json(C.instance_path(inst)); nd = d["num_depots"]
        pts = [(p["x"], p["y"]) for p in d["depots"]] + [(c["x"], c["y"]) for c in d["customers"]]
        P = np.array(pts, float)
        span = float(np.ptp(P, axis=0).max())
        eps = 0.012 * span
        best = min(R["BEATS"][inst], key=lambda r: r["cost"])
        dem = [c["demand"] for c in d["customers"]]
        top = max(dem)

        def passes_over(i, j):
            a_, b_ = P[i], P[j]
            v = b_ - a_
            L2 = float(v @ v)
            if L2 == 0:
                return False
            t = ((P - a_) @ v) / L2
            dist = np.linalg.norm(P - (a_ + np.outer(np.clip(t, 0, 1), v)), axis=1)
            mask = (t > 0.02) & (t < 0.98) & (dist < eps)
            mask[[i, j]] = False
            return bool(mask.any())

        def curve(i, j):
            a_, b_ = P[i], P[j]
            v = b_ - a_
            nrm = np.array([-v[1], v[0]]) / np.linalg.norm(v)
            others = np.delete(P, [i, j], axis=0)
            best_c, best_d = None, -1.0
            for h in (0.3, -0.3, 0.4, -0.4, 0.55, -0.55):
                cpt = (a_ + b_) / 2 + h * np.linalg.norm(v) * nrm
                B = bezier(a_, cpt, b_)[3:-3]
                dmin = float(np.min(np.linalg.norm(B[:, None, :] - others[None, :, :], axis=2)))
                if dmin > best_d + 1e-9:
                    best_c, best_d = cpt, dmin
                if dmin > 2.5 * eps:
                    break
            return bezier(a_, best_c, b_)

        for r in best["routes"]:
            col = TYPE_COLORS[r["vehicle_type"]]
            path = [r["depot"]] + list(r["customers"])
            for i, j in zip(path[:-1], path[1:]):
                if passes_over(i, j):
                    B = curve(i, j)
                    ax.plot(B[:, 0], B[:, 1], color=col, lw=1.4, ls=(0, (3, 1.5)), zorder=2.5)
                else:
                    ax.plot([P[i, 0], P[j, 0]], [P[i, 1], P[j, 1]], color=col, lw=1.4, zorder=2)
            # customer marker area proportional to demand, as in instances/plots/
            cs = list(r["customers"])
            ax.scatter(P[cs, 0], P[cs, 1], s=[8 + 40 * dem[j - nd] / top for j in cs], color=col,
                       edgecolors="#333333", linewidths=0.4, zorder=3)
        ax.scatter(P[:nd, 0], P[:nd, 1], s=70, marker="s", color="#000000", edgecolors="white",
                   linewidths=0.8, zorder=4)
        ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([])
        for s in ("left", "bottom"):
            ax.spines[s].set_visible(False)
        ax.set_title(f"Instance {inst[:2]}: {len(best['routes'])} routes, cost {best['cost']:.2f}", fontsize=8.5)
        mac(f"valBSol{'TwentyOne' if inst[:2] == '21' else 'TwentyTwo'}Cost", f"{best['cost']:.2f}")
        mac(f"valBSol{'TwentyOne' if inst[:2] == '21' else 'TwentyTwo'}Routes", str(len(best["routes"])))
    from matplotlib.lines import Line2D
    fig.legend(handles=[Line2D([], [], color=TYPE_COLORS[k], lw=3, label=f"type {k + 1}") for k in range(5)],
               loc="lower center", ncol=5, frameon=False, fontsize=9, bbox_to_anchor=(0.5, -0.01),
               title="Vehicle type (capacity increases from type 1 to type 5)", title_fontsize=9)
    fig.tight_layout(rect=(0, 0.08, 1, 1)); fig.savefig(os.path.join(FIG, "fig_solutions.pdf")); fig.savefig(os.path.join(FIG, "fig_solutions.png")); plt.close(fig)

    # ---- detailed workbooks ---------------------------------------------------
    hils_inst = []
    for i in C.INSTANCES:
        for k, lab_ in (("BEATS", "BEATS"), ("HILS", "HILS-RVRP")):
            if R[k][i]:
                hils_inst.append(["01-24", i, lab_] + _method_stats(R[k][i], ref[i]["value"]))
    for key, sname in (("fresh_b", "Fresh B"), ("fresh_a", "Fresh A"), ("held_out", "Held-out")):
        refn = newset_reference(sets[key], all_newinst_variants())
        bfold = "K8-x2-noML-UCB-SP" if key == "fresh_b" else "BEATS"
        for i in sets[key]:
            for m, lab_ in ((bfold, "BEATS"), ("HILS", "HILS-RVRP")):
                rs = runs_in(nfolder(m), i)
                if rs:
                    hils_inst.append([sname, i, lab_] + _method_stats(rs, refn[i]))
    F_names = {"BEATS": "benchmark/K8-x2-noML-UCB-SP", "BEATS-noSP": "benchmark/BEATS-noSP", "BEATS-noUCB": "benchmark/BEATS-noUCB",
               "BEATS-noElastic": "benchmark/BEATS-noElastic", "BEATS-noLists": "benchmark/BEATS-noLists",
               "BEATS-learned": "benchmark/BEATS-learned", "Core": "benchmark/K8-x2 (01-10), K8-x2-noML (11-24)",
               "TS-ML": "ts_ml_study/TS-ML"}
    detailed_workbooks({"ref": ref, "exact": exact, "R": R, "sets": sets, "man": man, "abl": abl, "F_names": F_names,
                        "dev_vars": dev_vars, "refd": refd, "dev_labels": lab, "hils_summary": hils_summary,
                        "hils_instances": hils_inst, "learned": learned_detail,
                        "learned_routes": [v for v in route_rows.values() if len(v) == 7]})

    # ---- macros and summary -----------------------------------------------
    with open(os.path.join(OUT, "values_beats.tex"), "w") as f:
        f.write(f"% generated by scripts/{os.path.basename(__file__)} -- do not edit\n")
        for k in sorted(MACROS):
            f.write(f"\\newcommand{{\\{k}}}{{{MACROS[k]}}}\n")
    C.write_json_atomic(os.path.join(OUT, "beats_summary.json"), summary)
    print(f"{len(MACROS)} macros; tables and figures in {OUT}")


if __name__ == "__main__":
    main()
