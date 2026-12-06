"""
e8 comparison -- per (PDN, level): mean time to target of the CPU solve runs (run_cpu_ttt.py) against GPUAll's exact GPU arms on the
same cells (GPUAll/out_5g_murata/<pdn>/<swarm>/<arm>/results_long.jsonl: gpu_numpy, woodbury_batch, fast), plus, labelled
separately, the GPU-resident PSO arms of e7 (torch / fused / fused_prune; different PSO implementation, so not paired).
Paired check: CPU run r and GPUAll gpu_numpy run r follow the same trajectory (same best cost to 1e-9 relative, same evaluations).
Outputs: out/e8_time_to_target/{ttt_table.csv, ttt_identity.csv, ttt_table.md}
"""
import argparse
import glob
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "common"))
import numpy as np                     # noqa: E402
import pandas as pd                    # noqa: E402
import gp_common as G                  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--swarm", default="50x15")
ap.add_argument("--method", default="solve")
ap.add_argument("--gpuall", default=os.path.join(G.ROOT, "GPUAll", "out_5g_murata"))
args = ap.parse_args()
OUT = G.outdir("e8_time_to_target")


def load(path, arm):
    rows = []
    for f in glob.glob(path):
        for line in open(f):
            try:
                r = json.loads(line)
            except Exception:
                continue
            rows.append(dict(arm=arm, band=r.get("rank_band"), level=r.get("threshold_level"), run=int(r.get("run_id", -1)),
                             success=bool(r.get("success")), ttt=r.get("time_to_target_s"), wall=r.get("total_wall_time_s"),
                             evals=r.get("n_fitness_evals"), best=r.get("best_cost"), caps=r.get("caps_at_target")))
    return rows


rows = []
for pdn in G.PDNS:
    cpu = load(os.path.join(G.OUT, "e8_time_to_target", "cpu", args.method, args.swarm, pdn, "results_long.jsonl"), f"cpu_{args.method}")
    if not cpu:
        continue
    band = cpu[0]["band"]
    gpu = []
    for arm in ("gpu_numpy", "woodbury_batch", "fast"):
        gpu += load(os.path.join(args.gpuall, pdn, args.swarm, arm, "results_long.jsonl"), arm)
    for r in cpu + gpu:
        r["pdn"] = pdn
    rows += cpu + [r for r in gpu if r["band"] == band]
df = pd.DataFrame(rows)
e7 = os.path.join(G.OUT, "e7_fused_pso", "runs.csv")
if os.path.exists(e7):
    d7 = pd.read_csv(e7)
    d7 = d7[(d7.swarm == args.swarm) & d7.get("ms_per_eval", pd.Series(dtype=float)).notna()]
    for _, r in d7.iterrows():
        rows.append(dict(pdn=r.pdn, arm="resident_" + r.evaluator, band=r.band, level=r.level, run=int(r.run), success=bool(r.success),
                         ttt=r.time_to_target_s if r.success else np.nan, wall=r.batch_wall_s, evals=r.n_evals, best=r.best_cost,
                         caps=r.caps_at_target))
    df = pd.DataFrame(rows)
if df.empty:
    sys.exit("no records found")
t = df.groupby(["pdn", "level", "arm"]).agg(success=("success", "mean"), ttt_mean_s=("ttt", "mean"), wall_mean_s=("wall", "mean"),
                                            evals=("evals", "mean"), caps=("caps", "mean")).reset_index()
cpu_t = t[t.arm == f"cpu_{args.method}"].set_index(["pdn", "level"])["wall_mean_s"]
t["speedup_vs_cpu"] = [cpu_t.get((a, b), np.nan) / w for a, b, w in zip(t.pdn, t.level, t.wall_mean_s)]
t.to_csv(os.path.join(OUT, "ttt_table.csv"), index=False)
piv = t.pivot_table(index=["pdn", "level"], columns="arm", values="wall_mean_s")
try:
    md = piv.round(3).to_markdown()
except Exception:                                   # tabulate missing
    md = piv.round(3).to_string()
open(os.path.join(OUT, "ttt_table.md"), "w").write("Mean wall time per run (s; = time to target for successful runs)\n\n" + md + "\n")
ident = []
c = df[df.arm == f"cpu_{args.method}"].set_index(["pdn", "level", "run"])
g = df[df.arm == "gpu_numpy"].set_index(["pdn", "level", "run"])
for k in c.index.intersection(g.index):
    a, b = c.loc[k], g.loc[k]
    ident.append(dict(pdn=k[0], level=k[1], run=k[2], same_evals=bool(a.evals == b.evals),
                      rel_best=float(abs(a.best - b.best) / max(abs(b.best), 1e-30)), same_success=bool(a.success == b.success)))
pd.DataFrame(ident).to_csv(os.path.join(OUT, "ttt_identity.csv"), index=False)
print(piv.round(3).to_string())
print("paired CPU vs gpu_numpy runs:", len(ident), "same evaluations:", sum(i["same_evals"] for i in ident))
