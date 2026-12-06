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
}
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
open(os.path.join(P, "PAPER_RESULTS.md"), "w").write("\n".join(lines) + "\n")
print("\n".join(lines))
