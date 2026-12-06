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

# ---- clean estimate (decision 2026-12-06): CPU time = GPUAll evaluation count x clean CPU solve cost per evaluation (e0 summary.csv,
# measured on an idle machine), as ISCAS did for Basic Python. The evaluations of a run are spread over capacitor counts n = 1..K with
# P*I evaluations per full stage (K = ceil(evals / (P*I)); the last stage may stop early), each priced at e0's seconds per evaluation
# at that k (linear interpolation in k, clamped to e0's k range; for the bare solve the cost depends only weakly on k, `c_spread`
# = max/min of e0's values over k says how weakly). The measured CPU column is kept next to it: measured / clean = load factor.
PI = int(args.swarm.split("x")[0]) * int(args.swarm.split("x")[1])
e0_path = os.path.join(G.OUT, "e0_baselines", "summary.csv")
e0_col = "cpu_solve_s" if args.method == "solve" else "cpu_numpy_s"
est = []
if os.path.exists(e0_path):
    e0 = pd.read_csv(e0_path)
    if e0_col in e0.columns:
        for pdn, ge in df[df.arm == "gpu_numpy"].groupby("pdn"):
            sub = e0[e0.pdn == pdn].dropna(subset=[e0_col]).sort_values("k")
            if sub.empty:
                continue
            ks, cs = sub.k.values.astype(float), sub[e0_col].values
            for _, r in ge.iterrows():
                E = int(r.evals)
                K = max(1, int(np.ceil(E / PI)))
                stage = np.full(K, float(PI))
                stage[-1] = E - PI * (K - 1)
                est_s = float(sum(stage[n - 1] * np.interp(n, ks, cs) for n in range(1, K + 1)))
                est.append(dict(pdn=pdn, level=r.level, run=int(r.run), evals=E, stages=K, est_clean_s=est_s, gpu_success=bool(r.success),
                                c_min_s=float(cs.min()), c_max_s=float(cs.max()), c_spread=float(cs.max() / cs.min()),
                                e0_k_max=int(ks.max()), stages_beyond_e0_k=int(max(0, K - ks.max()))))
        if est:
            cm = df[df.arm == f"cpu_{args.method}"].set_index(["pdn", "level", "run"])["wall"]
            for e in est:
                e["cpu_measured_s"] = float(cm.get((e["pdn"], e["level"], e["run"]), np.nan))
                e["measured_over_clean"] = e["cpu_measured_s"] / e["est_clean_s"]
            pd.DataFrame(est).to_csv(os.path.join(OUT, "ttt_clean_estimate.csv"), index=False)
            band_of = {p: b for p, b in zip(df.pdn, df.band)}
            df = pd.concat([df, pd.DataFrame([dict(pdn=e["pdn"], arm=f"cpu_{args.method}_clean_est", band=band_of.get(e["pdn"]),
                                                   level=e["level"], run=e["run"], success=e["gpu_success"],
                                                   ttt=e["est_clean_s"] if e["gpu_success"] else np.nan, wall=e["est_clean_s"],
                                                   evals=e["evals"], best=np.nan, caps=np.nan) for e in est])], ignore_index=True)
    else:
        print(f"e0 summary has no {e0_col}: clean estimate skipped")
else:
    print("no out/e0_baselines/summary.csv yet: clean estimate skipped (run e0, then rerun this script)")

t = df.groupby(["pdn", "level", "arm"]).agg(success=("success", "mean"), ttt_mean_s=("ttt", "mean"), wall_mean_s=("wall", "mean"),
                                            evals=("evals", "mean"), caps=("caps", "mean")).reset_index()
cpu_t = t[t.arm == f"cpu_{args.method}"].set_index(["pdn", "level"])["wall_mean_s"]
t["speedup_vs_cpu"] = [cpu_t.get((a, b), np.nan) / w for a, b, w in zip(t.pdn, t.level, t.wall_mean_s)]
clean_t = t[t.arm == f"cpu_{args.method}_clean_est"].set_index(["pdn", "level"])["wall_mean_s"]
t["speedup_vs_cpu_clean"] = [clean_t.get((a, b), np.nan) / w for a, b, w in zip(t.pdn, t.level, t.wall_mean_s)]
t.to_csv(os.path.join(OUT, "ttt_table.csv"), index=False)


def load_note():
    """mean / max 1-min load average over the monitor log (logs/load_during_run.log), as the 'shared, load X' flag"""
    p = os.path.join(os.path.dirname(OUT), "..", "logs", "load_during_run.log")
    vals, gp = [], []
    if os.path.exists(p):
        for line in open(p):
            try:
                vals.append(float(line.split("load=")[1].split()[0]))
                gp.append(int(line.split("gpu_procs=")[1].split()[0]))
            except Exception:
                pass
    if not vals:
        return "load log not found"
    return (f"load average (1 min) in logs/load_during_run.log: mean {np.mean(vals):.1f}, max {np.max(vals):.1f}, "
            f"{len(vals)} one-minute samples (whole monitor log, not only the e8 window); other-user GPU processes seen: max {max(gp)}")
piv = t.pivot_table(index=["pdn", "level"], columns="arm", values="wall_mean_s")
try:
    md = piv.round(3).to_markdown()
except Exception:                                   # tabulate missing
    md = piv.round(3).to_string()
hdr = ("Mean wall time per run (s; = time to target for successful runs)\n\n"
       f"cpu_{args.method} = MEASURED on the shared server (**shared, {load_note()}**; cores listed in logs/e8_context.txt).\n"
       f"cpu_{args.method}_clean_est = GPUAll gpu_numpy evaluation count x clean CPU cost per evaluation from e0 (out/e0_baselines/summary.csv; "
       "see ttt_clean_estimate.csv for per-run values and the measured/clean load factor). Use the clean estimate for the paper.\n\n")
open(os.path.join(OUT, "ttt_table.md"), "w").write(hdr + md + "\n")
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
