"""
e10 comparison -- per PDN and arm: mean time per run under early stopping, evaluations, capacitor count where the run stopped and the
best count, best cost; speed-up over cpu_solve (runs with equal evaluation counts only); identity per run against cpu_solve (same evaluation count, best cost to 1e-9 relative).
Also the GPU-resident PSO arms of e10b (out/e10b_fused_patience/runs.csv: torch / fused / fused_screen, own PSO variant
c1 = c2 = 2.0 -- compared only with each other).
Outputs: out/<E10_OUTROOT, default e10_patience>/{per_run.csv, table.csv, table.md, identity.csv (vs cpu_solve), identity_clean.csv (vs cpu_clean)}
"""
import glob
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "common"))
import numpy as np                     # noqa: E402
import pandas as pd                    # noqa: E402
import gp_common as G                  # noqa: E402

OUT = G.outdir(os.environ.get("E10_OUTROOT", "e10_patience"))
rows = []
for f in glob.glob(os.path.join(OUT, "*", "*", "*", "results_long.jsonl")):
    arm, swarm, pdn = f.split(os.sep)[-4:-1]
    for line in open(f):
        if not line.strip():
            continue
        r = json.loads(line)
        rows.append(dict(arm=arm, swarm=swarm, pdn=pdn, run=int(r["run_id"]), wall_s=r["total_wall_time_s"],
                         evals=r["n_fitness_evals"], best=r["best_cost"], best_caps=r["best_n_caps"],
                         stop_caps=(r.get("curve_caps") or [None])[-1], stagnated=r.get("stagnated")))
df = pd.DataFrame(rows)
if df.empty:
    sys.exit("no e10 records")
df.to_csv(os.path.join(OUT, "per_run.csv"), index=False)
t = df.groupby(["pdn", "swarm", "arm"]).agg(runs=("run", "count"), wall_mean_s=("wall_s", "mean"), wall_min_s=("wall_s", "min"),
                                            wall_max_s=("wall_s", "max"), evals=("evals", "mean"), stop_caps=("stop_caps", "mean"),
                                            best_caps=("best_caps", "mean"), best_mean=("best", "mean"), best_min=("best", "min"),
                                            stagnated=("stagnated", "mean")).reset_index()
# speed-up from paired runs only: a run counts if the arm did the same number of evaluations as cpu_solve on it
for base, col, ncol in (("cpu_solve", "speedup_vs_cpu_solve", "paired_runs"), ("cpu_clean", "speedup_vs_cpu_clean", "paired_runs_clean")):
    cpu = df[df.arm == base].set_index(["pdn", "swarm", "run"])
    if cpu.empty:
        continue
    sp, np_ = [], []
    for r in t.itertuples():
        g = df[(df.arm == r.arm) & (df.pdn == r.pdn) & (df.swarm == r.swarm)].set_index(["pdn", "swarm", "run"])
        k = [i for i in g.index.intersection(cpu.index) if g.loc[i].evals == cpu.loc[i].evals]
        sp.append(sum(cpu.loc[i].wall_s for i in k) / sum(g.loc[i].wall_s for i in k) if k else np.nan)
        np_.append(len(k))
    t[ncol], t[col] = np_, sp
t.to_csv(os.path.join(OUT, "table.csv"), index=False)
piv = t.pivot_table(index=["pdn", "swarm"], columns="arm", values=[c for c in ("wall_mean_s", "speedup_vs_cpu_solve", "speedup_vs_cpu_clean") if c in t])
try:
    md = piv.round(3).to_markdown()
except Exception:
    md = piv.round(3).to_string()
open(os.path.join(OUT, "table.md"), "w").write(
    f"e10: early stopping (patience; no target), AllCPU PSO, mean wall time per run (all runs) and speed-up over cpu_solve (runs with the same evaluation count as cpu_solve)\n\n{md}\n")
def identity(base):
    """per run: same evaluation count and best cost within 1e-9 relative, against the CPU arm `base`"""
    rows = []
    c = df[df.arm == base].set_index(["pdn", "swarm", "run"])
    for arm in sorted(set(df.arm) - {base}):
        g = df[df.arm == arm].set_index(["pdn", "swarm", "run"])
        for k in c.index.intersection(g.index):
            a, b = c.loc[k], g.loc[k]
            rows.append(dict(arm=arm, pdn=k[0], swarm=k[1], run=k[2], same_evals=bool(a.evals == b.evals),
                             rel_best=float(abs(a.best - b.best) / max(abs(a.best), 1e-30))))
            rows[-1]["match"] = rows[-1]["same_evals"] and rows[-1]["rel_best"] <= 1e-9
    return pd.DataFrame(rows)


# identity.csv: against cpu_solve, as before (e10). identity_clean.csv: against cpu_clean, the only CPU arm in e13 and for PDN 4 run 5.
idf = identity("cpu_solve")
idf.to_csv(os.path.join(OUT, "identity.csv"), index=False)
idc = identity("cpu_clean")
idc.to_csv(os.path.join(OUT, "identity_clean.csv"), index=False)
print(t.round(4).to_string())
for name, d in (("vs cpu_solve", idf), ("vs cpu_clean", idc)):
    if len(d):
        print(name)
        print(d.groupby(["arm", "pdn"])[["same_evals", "match"]].agg(["sum", "count"]).to_string())
