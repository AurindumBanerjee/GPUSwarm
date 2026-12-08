"""
make_paper_tables.py -- collect the paper-facing results of e0, e6, e7, e8 into out/paper/ (copy this folder to
PaperWriting/EMCSIPI/supporting/server_runs/ after syncing). Missing inputs are reported, not fatal.
"""
import os
import shutil
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "common"))
import pandas as pd                    # noqa: E402
import gp_common as G                  # noqa: E402

P = G.outdir("paper")
src = {
    "e0_baselines/summary.csv": "e0_baselines_summary.csv", "e0_baselines/speedup.png": "e0_baselines.png",
    "e6_cpu_throughput/throughput.csv": "e6_throughput.csv", "e6_cpu_throughput/throughput.png": "e6_throughput.png",
    "e7_fused_pso/summary.csv": "e7_fused_pso_summary.csv", "e7_fused_pso/identity.csv": "e7_identity.csv",
    "e8_time_to_target/ttt_table.csv": "e8_ttt_table.csv", "e8_time_to_target/ttt_table.md": "e8_ttt_table.md",
    "e8_time_to_target/ttt_identity.csv": "e8_ttt_identity.csv",
    "e8_time_to_target/ttt_clean_estimate.csv": "e8_ttt_clean_estimate.csv",
    "e8_time_to_target/ttt_per_run.csv": "e8_ttt_per_run.csv",
    "e7b_fused_screen/summary.csv": "e7b_fused_screen_summary.csv", "e7b_fused_screen/identity.csv": "e7b_identity.csv",
    "e0_baselines/pdn2_check.csv": "e0_pdn2_check.csv",
}
if os.path.exists(os.path.join(G.OUT, "e10_patience/table.csv")):        # e10 (early stopping), once compare_patience.py has run
    src.update({f"e10_patience/{n}": f"e10_{n}" for n in ("table.csv", "table.md", "identity.csv", "per_run.csv")})
    src.update({f"e10b_fused_patience/{n}.csv": f"e10b_{n}.csv" for n in ("summary", "identity")})
    src.update({"e10_patience/e9_vs_e10.csv": "e10_vs_e9.csv", "e10_trace/pdn4_run3.json": "e10_trace_pdn4_run3.json"})
lines = ["# Paper results collected " + G.env_info()["time"], ""]
for a, b in src.items():
    s = os.path.join(G.OUT, a)
    if os.path.exists(s):
        shutil.copy(s, os.path.join(P, b))
        lines.append(f"- {b}: from out/{a}")
    else:
        lines.append(f"- MISSING out/{a}")
# headline numbers
try:
    e0 = pd.read_csv(os.path.join(G.OUT, "e0_baselines/summary.csv"))
    cols = [c for c in e0.columns if c.endswith("_s") and not c.startswith("x_")]
    lines += ["", "## e0 seconds per evaluation (median over k)", e0.groupby("pdn")[cols].median().to_string()]
    xs = [c for c in e0.columns if c.startswith("x_")]
    lines += ["", "## e0 speed-ups (median over k)", e0.groupby("pdn")[xs].median().round(2).to_string()]
except Exception as e:
    lines.append(f"e0: {e}")
try:
    e6 = pd.read_csv(os.path.join(G.OUT, "e6_cpu_throughput/throughput.csv"))
    lines += ["", "## e6 evaluations / s", e6.pivot_table(index=["device", "method", "workers", "batch"], columns="pdn",
                                                            values="evals_per_s", dropna=False).dropna(how="all").round(1).to_string()]
except Exception as e:
    lines.append(f"e6: {e}")
try:
    e7 = pd.read_csv(os.path.join(G.OUT, "e7_fused_pso/summary.csv"))
    lines += ["", "## e7 ms per evaluation and speed-up vs torch", e7.pivot_table(index=["pdn", "swarm"], columns="evaluator",
                                                                                   values="ms_per_eval").round(4).to_string(),
              e7.groupby(["pdn", "evaluator"])[["speedup_vs_torch", "pruned_frac", "success"]].mean().round(3).to_string()]
except Exception as e:
    lines.append(f"e7: {e}")
try:
    r = pd.read_csv(os.path.join(G.OUT, "e7b_fused_screen/runs.csv"))
    g = r.groupby(["pdn", "evaluator"])[["batch_wall_s", "n_evals"]].sum()
    m = (1e3 * g.batch_wall_s / g.n_evals).unstack()
    m["screen_vs_fused"], m["screen_vs_torch"] = m.fused / m.fused_screen, m.torch / m.fused_screen
    m["screened_frac"] = r[r.evaluator == "fused_screen"].groupby("pdn").screened_frac.mean()
    lines += ["", "## e7b two-pass screening: ms per evaluation (total wall / total evaluations), speed-ups, screened fraction",
              m.round(4).to_string()]
except Exception as e:
    lines.append(f"e7b: {e}")
try:
    pr = pd.read_csv(os.path.join(G.OUT, "e8_time_to_target/ttt_per_run.csv"))
    cols = ["measured_clean_s", "measured_loaded_s", "estimate_s", "gpu_numpy_s", "woodbury_batch_s", "fast_s"]
    t = pr.groupby(["pdn", "level"])[cols].mean()
    for c in ("gpu_numpy", "woodbury_batch", "fast"):
        t["x_" + c] = t.measured_clean_s / t[c + "_s"]
    t["gpu_successes"] = pr.groupby(["pdn", "level"]).gpuall_success.sum()
    t["identical_clean"] = ((pr.same_evals_clean == True) & (pr.rel_best_clean <= 1e-9)).groupby([pr.pdn, pr.level]).sum()  # noqa: E712
    lines += ["", "## e8 time per run (s, mean of 4), clean CPU vs GPUAll arms (paper uses measured_clean_s; measured_loaded_s is capped/shared)",
              t.round(3).to_string()]
except Exception as e:
    lines.append(f"e8: {e}")
# written straight into out/paper by supporting_codes/target_levels.py and e9_plateau/paper_outputs.py
tables = [("target_levels.csv", "## Target levels PDN 3 / 4, band B5G (PDN 3 in ratio units)", None)]
for sw in ("50x15", "200x40"):
    if os.path.exists(os.path.join(P, f"e9_plateau_{sw}.csv")):
        tables += [(f"e9_plateau_{sw}_stops.csv", f"## e9 {sw} run to plateau: stop count and best value per patience rule", None),
                   (f"e9_plateau_{sw}_targets.csv", f"## e9 {sw} target levels reached when every capacitor count is visited", "none"),
                   (f"e9_plateau_{sw}_below_reference.csv", f"## e9 {sw} seeds below their reference level", None)]
for name, title, cols in tables:
    try:
        d = pd.read_csv(os.path.join(P, name), dtype={"patience": str})
        if cols:
            d = d[d.patience == cols]
        lines += ["", title, d.to_string(index=False)]
    except Exception as e:
        lines.append(f"{name}: {e}")
if os.path.exists(os.path.join(G.OUT, "e10_patience/table.csv")):
    t = pd.read_csv(os.path.join(G.OUT, "e10_patience/table.csv"))
    lines += ["", "## e10 early stopping (no target), AllCPU PSO: per PDN and arm (check the runs column before comparing means)",
              t.round(4).to_string(index=False)]
    try:
        r = pd.read_csv(os.path.join(G.OUT, "e10b_fused_patience/runs.csv"))
        g = r.groupby(["pdn", "evaluator"])[["batch_wall_s", "n_evals"]].sum()
        m = (1e3 * g.batch_wall_s / g.n_evals).unstack()
        m["fused_vs_torch"], m["screen_vs_fused"] = m.torch / m.fused, m.fused / m.fused_screen
        m["screened_frac"] = r[r.evaluator == "fused_screen"].groupby("pdn").screened_frac.mean()
        lines += ["", "## e10b GPU-resident PSO (c1 = c2 = 2.0) under early stopping: ms per evaluation, speed-ups, screened fraction",
                  m.round(4).to_string()]
    except Exception as e:
        lines.append(f"e10b: {e}")
open(os.path.join(P, "PAPER_RESULTS.md"), "w").write("\n".join(lines) + "\n")
print("\n".join(lines))
