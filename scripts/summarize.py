#!/usr/bin/env python3
"""Build the result tables (CSV) and convergence figures from the raw run records.

Reads results/exact, results/runs/ts_ml_study and results/learning/partition_model only; it can be re-run at any time.

Tables (results/tables/):
    exact_summary.xlsx    per instance: Model 4 and Model 5 status, objective, bound,
                          gap, run time, nodes, model size; reference value
    tabu_runs.xlsx        one row per Tabu run
    tabu_summary.xlsx     per configuration and instance: best/mean/median/worst/std
                          cost, times, gaps to the reference value and to Model 4
    ablation_tests.xlsx   paired comparison of each ablation with TS-ML
                          (per-instance mean differences, Wilcoxon signed-rank test)
    openings_TS-ML.xlsx   savings vs learned opening costs on instances 11-24
Figures (results/figures/):
    convergence_iterations/<instance>.png   best cost vs iteration, all seeds
    convergence_time/<instance>.png         best cost vs time, all seeds, with the
                                            Model 4 incumbent and bound
"""

from __future__ import annotations

import glob
import os
import statistics as st

import common as C

OPT_GAP_PCT = 0.01      # a run "hits" a proven optimum when within 0.01 %
MAIN = "TS-ML"


def load_exact():
    out = {}
    for path in glob.glob(os.path.join(C.EXACT_DIR, "model*", "*.json")):
        rec = C.read_json(path)
        out[(rec["model"], rec["instance"])] = rec
    return out


def load_tabu():
    out = {}
    for path in glob.glob(os.path.join(C.TABU_DIR, "*", "*", "seed_*.json")):
        rec = C.read_json(path)
        out.setdefault((rec["configuration"], rec["instance"]), []).append(rec)
    for runs in out.values():
        runs.sort(key=lambda r: r["seed"])
    return out




def reference_values(exact, tabu):
    """Proven optimum when an exact model closed the gap, otherwise best known value.

    Only Gurobi proves optimality here.
    """
    ref = {}
    for inst in C.INSTANCES:
        opt = [r["objective"] for (m, i), r in exact.items()
               if i == inst and r.get("status") == "OPTIMAL" and r.get("objective") is not None]
        if opt:
            ref[inst] = {"value": min(opt), "type": "optimal"}
            continue
        cands = [(r["objective"], m) for (m, i), r in exact.items()
                 if i == inst and r.get("objective") is not None]
        cands += [(run["cost"], cfg) for (cfg, i), runs in tabu.items() if i == inst for run in runs]
        if cands:
            v = min(c[0] for c in cands)
            # Every source that reaches the value (within 1e-6) is named, in a fixed order.
            srcs = sorted({src for c, src in cands if c <= v + 1e-6})
            ref[inst] = {"value": v, "type": f"best known ({', '.join(srcs)})", "sources": srcs}
    return ref


def pct(a, b):
    return None if a is None or b in (None, 0) else round(100.0 * (a - b) / b, 4)


def write_table(name, header, rows):
    """One formatted workbook per table (results/tables/<name>.xlsx)."""
    import excel_tables as X
    gapc = [h for h in header if "gap" in str(h).lower()]
    X.write_workbook(os.path.join(C.TABLES_DIR, name), name.replace(".xlsx", ""), [
        ("Content", f"Table {name} of scripts/summarize.py (see the docstring of that script for the columns)."),
        ("Source", "results/exact/ and results/runs/ts_ml_study/.")],
        [X.Sheet(name.replace(".xlsx", "")[:31], [(h, None, None) for h in header], [list(r) for r in rows], gap_columns=gapc)])


def run_curve(rec):
    """(elapsed_s, cumulative iteration, best-so-far) over all openings of one run."""
    t_all, it_all, best_all, offset, best = [], [], [], 0, float("inf")
    for op in sorted(rec["openings"], key=lambda o: o["start_s"]):
        conv = op["convergence"]
        for t, it, c in zip(conv["elapsed_s"], conv["iteration"], conv["best_cost"]):
            best = min(best, c)
            t_all.append(t); it_all.append(offset + it); best_all.append(best)
        offset += len(conv["iteration"])
        best = min(best, op["final_cost"])
        t_all.append(op["end_s"]); it_all.append(offset); best_all.append(best)
    return t_all, it_all, best_all


def exact_table(exact, ref):
    rows = []
    for inst in C.INSTANCES:
        row = [inst, C.n_customers(inst), int(inst.split("nD")[1])]
        for m in ("model4", "model5"):
            r = exact.get((m, inst), {})
            ls = r.get("log_stats", {})
            row += [r.get("status"), r.get("objective"), r.get("best_bound"), r.get("gap_pct"),
                    r.get("gurobi_runtime_s"), ls.get("nodes_explored"), ls.get("rows"),
                    ls.get("columns"), ls.get("binary_vars")]
        rf = ref.get(inst, {})
        rows.append(row + [rf.get("value"), rf.get("type")])
    head = ["instance", "customers", "depots"]
    for m in ("m4", "m5"):
        head += [f"{m}_status", f"{m}_objective", f"{m}_bound", f"{m}_gap_pct", f"{m}_time_s",
                 f"{m}_nodes", f"{m}_rows", f"{m}_columns", f"{m}_binaries"]
    write_table("exact_summary.xlsx", head + ["reference_value", "reference_type"], rows)


def tabu_tables(tabu, exact, ref):
    run_rows, sum_rows = [], []
    for (cfg, inst), runs in sorted(tabu.items()):
        for r in runs:
            run_rows.append([cfg, inst, r["seed"], r["cost"], r["feasible"], r["n_routes"],
                             r["wall_time_s"], r["cpu_time_s"], r["time_to_best_s"],
                             r["total_iterations"], r["init_strategy_used"],
                             pct(r["cost"], ref.get(inst, {}).get("value"))])
        costs = [r["cost"] for r in runs]
        rv = ref.get(inst, {})
        m4 = exact.get(("model4", inst), {})
        hits = (sum(pct(c, rv["value"]) <= OPT_GAP_PCT for c in costs)
                if rv.get("type") == "optimal" else None)
        sum_rows.append([
            cfg, inst, len(runs), min(costs), round(st.mean(costs), 6), round(st.median(costs), 6),
            max(costs), round(st.stdev(costs), 6) if len(costs) > 1 else 0.0,
            round(st.mean(r["wall_time_s"] for r in runs), 3),
            round(st.mean(r["cpu_time_s"] for r in runs), 3),
            round(st.mean(r["time_to_best_s"] or 0 for r in runs), 3),
            rv.get("value"), rv.get("type"), pct(min(costs), rv.get("value")),
            pct(st.mean(costs), rv.get("value")), hits,
            m4.get("objective"), m4.get("best_bound"),
            pct(min(costs), m4.get("objective")), pct(min(costs), m4.get("best_bound")),
        ])
    write_table("tabu_runs.xlsx",
              ["configuration", "instance", "seed", "cost", "feasible", "routes", "wall_s", "cpu_s",
               "time_to_best_s", "iterations", "init_strategy", "gap_to_reference_pct"], run_rows)
    write_table("tabu_summary.xlsx",
              ["configuration", "instance", "runs", "best", "mean", "median", "worst", "std",
               "mean_wall_s", "mean_cpu_s", "mean_time_to_best_s", "reference_value",
               "reference_type", "best_gap_pct", "mean_gap_pct", "optimum_hits",
               "m4_objective", "m4_bound", "best_vs_m4_ub_pct", "best_vs_m4_lb_pct"], sum_rows)


def ablation_table(tabu):
    try:
        from scipy.stats import wilcoxon
    except Exception:
        wilcoxon = None
    rows = []
    others = sorted({c for c, _ in tabu} - {MAIN})
    for cfg in others:
        insts = [i for i in C.INSTANCES if (MAIN, i) in tabu and (cfg, i) in tabu]
        diffs, seed_wins, seed_total = [], 0, 0
        for inst in insts:
            a = {r["seed"]: r["cost"] for r in tabu[(MAIN, inst)]}
            b = {r["seed"]: r["cost"] for r in tabu[(cfg, inst)]}
            common_seeds = sorted(set(a) & set(b))
            ma, mb = st.mean(a[s] for s in common_seeds), st.mean(b[s] for s in common_seeds)
            diffs.append(100.0 * (ma - mb) / mb)
            seed_wins += sum(a[s] < b[s] - 1e-6 for s in common_seeds)
            seed_total += len(common_seeds)
            rows.append([MAIN, cfg, inst, len(common_seeds), round(ma, 6), round(mb, 6),
                         round(diffs[-1], 4), "", ""])
        stat = p = None
        if wilcoxon and len(diffs) >= 5 and any(abs(d) > 1e-12 for d in diffs):
            res = wilcoxon(diffs)
            stat, p = float(res.statistic), float(res.pvalue)
        rows.append([MAIN, cfg, "ALL", seed_total, "", "",
                     round(st.mean(diffs), 4) if diffs else None,
                     f"{sum(d < 0 for d in diffs)}/{len(diffs)} instances; {seed_wins}/{seed_total} seeds",
                     f"W={stat}, p={p}"])
    write_table("ablation_tests.xlsx",
              ["main", "compared", "instance", "paired_runs", "main_mean", "compared_mean",
               "mean_diff_pct", "wins_of_main", "wilcoxon"], rows)


def openings_table(tabu):
    rows = []
    for inst in C.LARGE:
        for r in tabu.get((MAIN, inst), []):
            sav = r["savings_openings"][0]["cost"] if r["savings_openings"] else None
            learned = [o["cost"] for o in r["learned_openings"]]
            kept = [c for c in learned if sav is not None and c <= 1.05 * sav]
            chosen = r["openings"][0]["initial_cost"] if r["openings"] else None
            rows.append([inst, r["seed"], sav, ";".join(map(str, learned)), len(kept), chosen,
                         pct(min(learned), sav) if learned else None, r["cost"]])
    write_table("openings_TS-ML.xlsx",
              ["instance", "seed", "savings_cost", "learned_costs", "learned_kept", "chosen_opening",
               "best_learned_vs_savings_pct", "final_cost"], rows)


def convergence_figures(tabu, exact, ref):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    for inst in C.INSTANCES:
        runs = tabu.get((MAIN, inst))
        if not runs:
            continue
        rv = ref.get(inst, {})
        for axis in ("iterations", "time"):
            fig, ax = plt.subplots(figsize=(6.4, 4.0))
            for r in runs:
                t, it, best = run_curve(r)
                ax.step(t if axis == "time" else it, best, where="post", lw=0.9, alpha=0.75,
                        label=f"seed {r['seed']}")
            if axis == "time":
                m4 = exact.get(("model4", inst), {}).get("progress", [])
                inc = [(p["time_s"], p["incumbent"]) for p in m4 if p.get("incumbent")]
                bnd = [(p["time_s"], p["bound"]) for p in m4 if p.get("bound")]
                if inc:
                    ax.step(*zip(*inc), where="post", color="k", lw=1.4, label="Model 4 incumbent")
                if bnd:
                    ax.step(*zip(*bnd), where="post", color="k", lw=1.0, ls=":", label="Model 4 bound")
                ax.set_xscale("log")
                ax.set_xlabel("Elapsed time (s, log scale)")
            else:
                ax.set_xlabel("Iteration (cumulative over openings)")
            if rv.get("value"):
                ax.axhline(rv["value"], color="tab:green", ls="--", lw=1.0,
                           label=f"{'Optimum' if rv['type'] == 'optimal' else 'Best known'} {rv['value']:.2f}")
            ax.set_ylabel("Best cost")
            ax.set_title(f"{inst} ({MAIN}, {len(runs)} seeds)")
            ax.grid(alpha=0.3)
            ax.legend(fontsize=6, ncol=2)
            folder = os.path.join(C.FIGURES_DIR, f"convergence_{axis}")
            os.makedirs(folder, exist_ok=True)
            fig.tight_layout()
            fig.savefig(os.path.join(folder, f"{inst}.png"), dpi=200)
            plt.close(fig)


def main():
    exact, tabu = load_exact(), load_tabu()
    ref = reference_values(exact, tabu)
    exact_table(exact, ref)
    if tabu:
        tabu_tables(tabu, exact, ref)
        ablation_table(tabu)
        openings_table(tabu)
        convergence_figures(tabu, exact, ref)
    print(f"Tables in {C.TABLES_DIR}; figures in {C.FIGURES_DIR}")


if __name__ == "__main__":
    main()
