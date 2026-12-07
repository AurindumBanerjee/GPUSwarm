"""
e8 comparison -- per (PDN, level): mean time to target of the CPU LAPACK-solve runs (run_cpu_ttt.py) against GPUAll's exact GPU arms on
the same cells (GPUAll/out_5g_murata/<pdn>/<swarm>/<arm>/results_long.jsonl: gpu_numpy, woodbury_batch, fast), plus, labelled
separately, the GPU-resident PSO arms of e7/e7b (torch / fused / fused_prune / fused_screen; different PSO implementation, so not paired).

Three CPU numbers per run (2026-12-07 decision: the paper uses measured_clean_s):
  measured_clean_s   out/e8_time_to_target/cpu_clean/...  rerun of every job on an idle machine (load < 2 at start), one thread per
                     physical core, no time cap (TIME_LIMIT_S = 1e9)
  measured_loaded_s  out/e8_time_to_target/cpu/...         the first run, on the shared server (load 14-35, 1800 s cap) -- for the record
  estimate_s         GPUAll gpu_numpy evaluation count x clean CPU solve cost per evaluation from e0 (out/e0_baselines/summary.csv)
Paired check per run: CPU run r and GPUAll gpu_numpy run r follow the same trajectory (same evaluations, best cost to 1e-9 relative).
Outputs: out/e8_time_to_target/{ttt_per_run.csv, ttt_table.csv, ttt_table.md, ttt_identity.csv, ttt_clean_estimate.csv}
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
M = args.method
CLEAN, LOADED, EST = f"cpu_{M}_clean", f"cpu_{M}_loaded", f"cpu_{M}_clean_est"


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


def cpu_path(sub, pdn):
    return os.path.join(G.OUT, "e8_time_to_target", sub, M, args.swarm, pdn, "results_long.jsonl")


rows = []
for pdn in G.PDNS:
    cpu = load(cpu_path("cpu_clean", pdn), CLEAN) + load(cpu_path("cpu", pdn), LOADED)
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
for sub, ev_keep in (("e7_fused_pso", None), ("e7b_fused_screen", ("fused_screen",))):     # e7b contributes only the new evaluator
    p7 = os.path.join(G.OUT, sub, "runs.csv")
    if os.path.exists(p7):
        d7 = pd.read_csv(p7)
        d7 = d7[(d7.swarm == args.swarm) & d7.get("ms_per_eval", pd.Series(dtype=float)).notna()]
        if ev_keep:
            d7 = d7[d7.evaluator.isin(ev_keep)]
        for _, r in d7.iterrows():
            rows.append(dict(pdn=r.pdn, arm="resident_" + r.evaluator, band=r.band, level=r.level, run=int(r.run), success=bool(r.success),
                             ttt=r.time_to_target_s if r.success else np.nan, wall=r.batch_wall_s, evals=r.n_evals, best=r.best_cost,
                             caps=r.caps_at_target))
df = pd.DataFrame(rows)
if df.empty:
    sys.exit("no records found")

# ---- estimate_s: CPU time = GPUAll evaluation count x clean CPU solve cost per evaluation (e0 summary.csv, idle machine), as ISCAS did for
# Basic Python. The evaluations of a run are spread over capacitor counts n = 1..K with P*I evaluations per full stage (K = ceil(evals /
# (P*I)); the last stage may stop early), each priced at e0's seconds per evaluation at that k (linear interpolation in k, clamped to e0's
# k range; `c_spread` = max/min of e0's values over k says how weakly the bare solve depends on k).
PI = int(args.swarm.split("x")[0]) * int(args.swarm.split("x")[1])
e0_path = os.path.join(G.OUT, "e0_baselines", "summary.csv")
e0_col = "cpu_solve_s" if M == "solve" else "cpu_numpy_s"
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
            def wall_of(arm):
                return df[df.arm == arm].set_index(["pdn", "level", "run"])["wall"]
            cl, ld = wall_of(CLEAN), wall_of(LOADED)
            for e in est:
                key = (e["pdn"], e["level"], e["run"])
                e["cpu_measured_s"] = float(ld.get(key, np.nan))                       # loaded run (kept: earlier column name)
                e["measured_over_clean"] = e["cpu_measured_s"] / e["est_clean_s"]       # loaded / estimate
                e["measured_clean_s"] = float(cl.get(key, np.nan))
                e["clean_over_estimate"] = e["measured_clean_s"] / e["est_clean_s"]
            pd.DataFrame(est).to_csv(os.path.join(OUT, "ttt_clean_estimate.csv"), index=False)
            band_of = {p: b for p, b in zip(df.pdn, df.band)}
            df = pd.concat([df, pd.DataFrame([dict(pdn=e["pdn"], arm=EST, band=band_of.get(e["pdn"]),
                                                   level=e["level"], run=e["run"], success=e["gpu_success"],
                                                   ttt=e["est_clean_s"] if e["gpu_success"] else np.nan, wall=e["est_clean_s"],
                                                   evals=e["evals"], best=np.nan, caps=np.nan) for e in est])], ignore_index=True)
    else:
        print(f"e0 summary has no {e0_col}: estimate skipped")
else:
    print("no out/e0_baselines/summary.csv yet: estimate skipped (run e0, then rerun this script)")

# ---- per-table means and speed-ups (vs the clean measured CPU time; also vs the loaded one and the estimate)
t = df.groupby(["pdn", "level", "arm"]).agg(success=("success", "mean"), ttt_mean_s=("ttt", "mean"), wall_mean_s=("wall", "mean"),
                                            evals=("evals", "mean"), caps=("caps", "mean")).reset_index()
for col, arm in (("speedup_vs_cpu_clean", CLEAN), ("speedup_vs_cpu_loaded", LOADED), ("speedup_vs_cpu_estimate", EST)):
    ref = t[t.arm == arm].set_index(["pdn", "level"])["wall_mean_s"]
    t[col] = [ref.get((a, b), np.nan) / w for a, b, w in zip(t.pdn, t.level, t.wall_mean_s)]
t.to_csv(os.path.join(OUT, "ttt_table.csv"), index=False)


def load_note(name):
    """mean / max 1-min load average over a monitor log, as the 'shared, load X' flag"""
    p = os.path.join(os.path.dirname(OUT), "..", "logs", name)
    vals, gp = [], []
    if os.path.exists(p):
        for line in open(p):
            try:
                vals.append(float(line.split("load=")[1].split()[0]))
                gp.append(int(line.split("gpu_procs=")[1].split()[0]))
            except Exception:
                pass
    if not vals:
        return f"{name} not found"
    return (f"load average (1 min) in logs/{name}: mean {np.mean(vals):.1f}, max {np.max(vals):.1f}, {len(vals)} one-minute samples "
            f"(whole monitor log); other-user GPU processes seen: max {max(gp)}")


piv = t.pivot_table(index=["pdn", "level"], columns="arm", values="wall_mean_s")
try:
    md = piv.round(3).to_markdown()
except Exception:                                   # tabulate missing
    md = piv.round(3).to_string()
hdr = ("Mean wall time per run (s; = time to target for successful runs)\n\n"
       f"{CLEAN} = MEASURED on the idle server, one thread per physical core, no time cap (clean rerun; {load_note('load_during_clean.log')}). "
       "Use this for the paper.\n"
       f"{LOADED} = first run on the shared server, 1800 s cap (**shared, {load_note('load_during_run.log')}**; cores in logs/e8_context.txt); "
       "kept for the record, capped runs are lower bounds.\n"
       f"{EST} = GPUAll gpu_numpy evaluation count x clean CPU cost per evaluation from e0 (out/e0_baselines/summary.csv); per-run values in "
       "ttt_clean_estimate.csv.\n\n")
open(os.path.join(OUT, "ttt_table.md"), "w").write(hdr + md + "\n")

# ---- identity per run (CPU run vs GPUAll gpu_numpy run), for the clean and the loaded CPU runs
g = df[df.arm == "gpu_numpy"].set_index(["pdn", "level", "run"])
ident = []
for cpu_set, arm in (("clean", CLEAN), ("loaded", LOADED)):
    c = df[df.arm == arm].set_index(["pdn", "level", "run"])
    for k in c.index.intersection(g.index):
        a, b = c.loc[k], g.loc[k]
        ident.append(dict(cpu_run=cpu_set, pdn=k[0], level=k[1], run=k[2], same_evals=bool(a.evals == b.evals),
                          rel_best=float(abs(a.best - b.best) / max(abs(b.best), 1e-30)), same_success=bool(a.success == b.success)))
idf = pd.DataFrame(ident)
idf.to_csv(os.path.join(OUT, "ttt_identity.csv"), index=False)

# ---- one row per (pdn, level, run): the three CPU numbers, the GPUAll arms and the identity of the clean run
pr = []
for (pdn, lv, run) in g.index:
    rec = dict(pdn=pdn, level=lv, run=run, gpuall_evals=int(g.loc[(pdn, lv, run)].evals), gpuall_success=bool(g.loc[(pdn, lv, run)].success))
    for name, arm in (("measured_clean_s", CLEAN), ("measured_loaded_s", LOADED), ("estimate_s", EST),
                      ("gpu_numpy_s", "gpu_numpy"), ("woodbury_batch_s", "woodbury_batch"), ("fast_s", "fast")):
        a = df[(df.arm == arm) & (df.pdn == pdn) & (df.level == lv) & (df.run == run)]
        rec[name] = float(a.wall.iloc[0]) if len(a) else np.nan
    for cpu_set in ("clean", "loaded"):
        i = idf[(idf.cpu_run == cpu_set) & (idf.pdn == pdn) & (idf.level == lv) & (idf.run == run)] if len(idf) else idf
        rec[f"same_evals_{cpu_set}"] = bool(i.same_evals.iloc[0]) if len(i) else np.nan
        rec[f"rel_best_{cpu_set}"] = float(i.rel_best.iloc[0]) if len(i) else np.nan
    pr.append(rec)
prd = pd.DataFrame(pr).sort_values(["pdn", "level", "run"])
prd.to_csv(os.path.join(OUT, "ttt_per_run.csv"), index=False)
print(piv.round(3).to_string())
for cpu_set in ("clean", "loaded"):
    i = idf[idf.cpu_run == cpu_set] if len(idf) else idf
    print(f"paired {cpu_set} CPU vs gpu_numpy runs: {len(i)}, same evaluations: {int(i.same_evals.sum()) if len(i) else 0}")
