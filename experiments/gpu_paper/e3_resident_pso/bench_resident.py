"""
e3 -- Idea 3: persistent GPU-resident PSO, eager vs CUDA Graphs, against a host-driven loop.

Per PDN, target level (--level, default T2) on the canonical band, swarm --swarms, --runs seeds (paired across modes: same seed per run):
  host         GpuPSO(mode='host')   decode + port resolution on the CPU, copy to GPU, evaluate   (host-loop baseline)
  eager        GpuPSO(mode='eager')  all state on the GPU, one sync / iteration
  graph        GpuPSO(mode='graph')  one iteration per CUDA-graph replay
  graph_c5     graph with the stop flag read every 5 iterations
  eager_fused  eager with the fused CuPy kernel (Idea 1) as evaluator; kernel='auto' (thread kernel k<=16, warp kernel above)
  eager_prune  eager with the fused kernel + early exit against pbest (exact for the PSO)
Each record: success, time to target, caps, best cost, evaluations, ms per iteration. host/eager/graph use the same RNG so their
trajectories are identical (equal best cost and caps is checked and reported) -- any time difference is overhead only.
Outputs: out/e3_resident_pso/{results.jsonl, summary.csv}
"""
import argparse
import os
import sys
import traceback

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "common"))
import numpy as np                     # noqa: E402
import torch                           # noqa: E402
import gp_common as G                  # noqa: E402
from gpu_pso import GpuPSO             # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--pdns", default="pdn1,pdn2,pdn3,pdn4")
ap.add_argument("--swarms", default="50x15,100x40")
ap.add_argument("--level", default="T2")
ap.add_argument("--runs", type=int, default=4)
ap.add_argument("--modes", default="host,eager,graph,graph_c5,eager_fused,eager_prune")
ap.add_argument("--max-caps", type=int, default=40)
args = ap.parse_args()
OUT = G.outdir("e3_resident_pso")
JL = os.path.join(OUT, "results.jsonl")
G.write_jsonl(JL, {"env": G.env_info(), "args": vars(args)})

MODES = {"host": dict(mode="host"), "eager": dict(mode="eager"), "graph": dict(mode="graph"),
         "graph_c5": dict(mode="graph", check_every=5), "eager_fused": dict(mode="eager", evaluator="fused"),
         "eager_prune": dict(mode="eager", evaluator="fused_prune")}
rows = []
for key in args.pdns.split(","):
    S = G.Setup(key)
    lv = args.level if args.level in S.levels else (sorted(S.levels)[0] if S.levels else "half_bare")
    thr = float(S.levels[lv]) if S.levels else S.bare * 0.5
    print(f"\n== {key} {S.band} {lv} thr={thr:.5g}: {S.describe()}", flush=True)
    for sw in args.swarms.split(","):
        P, I = (int(x) for x in sw.split("x"))
        for mode in args.modes.split(","):
            for run in range(1, args.runs + 1):
                try:
                    pso = GpuPSO(S, P=P, I=I, R=1, max_caps=args.max_caps, seed=12345 + run * 10000, **MODES[mode])
                    r = pso.run(thr)[0]
                except Exception as e:
                    traceback.print_exc()
                    r = dict(error=f"{type(e).__name__}: {str(e)[:300]}")
                r.update(pdn=key, band=S.band, level=lv, thr=thr, swarm=sw, mode=mode, run=run)
                if "n_evals" in r:
                    r["ms_per_iter"] = 1e3 * r["batch_wall_s"] / max(1, r["n_evals"] / P)
                rows.append(r)
                G.write_jsonl(JL, r)
                print(f"  {sw:7s} {mode:12s} run {run}: " + (r.get("error") or
                      f"success={r['success']} t={r['batch_wall_s']:.2f}s caps={r['caps_at_target'] or r['last_caps']} "
                      f"best={r['best_cost']:.5g} evals={r['n_evals']} {r['ms_per_iter']:.2f} ms/it graph={r['graph']}"), flush=True)
    del S
    if G.DEV.type == "cuda":
        torch.cuda.empty_cache()

import pandas as pd                    # noqa: E402
df = pd.DataFrame(rows)
df.to_csv(os.path.join(OUT, "runs.csv"), index=False)
if "ms_per_iter" in df:
    s = df.groupby(["pdn", "swarm", "mode"]).agg(success=("success", "mean"), wall_s=("batch_wall_s", "median"),
                                                 ms_per_iter=("ms_per_iter", "median"), best=("best_cost", "median")).reset_index()
    base = s[s["mode"] == "host"].set_index(["pdn", "swarm"])["ms_per_iter"]
    s["speedup_vs_host"] = [base.get((a, b), np.nan) / c for a, b, c in zip(s.pdn, s.swarm, s.ms_per_iter)]
    s.to_csv(os.path.join(OUT, "summary.csv"), index=False)
    print(s.to_string())
    # identical trajectories for host / eager / graph (same RNG, same evaluator)
    ident = []
    for (pdn, sw, run), g in df[df["mode"].isin(["host", "eager", "graph"])].groupby(["pdn", "swarm", "run"]):
        ident.append(dict(pdn=pdn, swarm=sw, run=run, identical=bool(g.best_cost.nunique() == 1 and g.n_evals.nunique() == 1)))
    pd.DataFrame(ident).to_csv(os.path.join(OUT, "identity.csv"), index=False)
print("\nwrote", OUT)
