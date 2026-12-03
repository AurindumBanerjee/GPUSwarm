"""
e4 -- Idea 4: batch independent searches to fill the GPU; report throughput (runs per second), not single-run latency.

Part A, seeds: for R in --Rs, one GpuPSO with R runs in one (R*P)-particle batch (lockstep over capacitor counts; runs that already met
  the target keep computing but are not counted -- the measured 'efficiency' = useful evaluations / computed evaluations) versus
  R sequential single runs. Same seeds in both, so success rates are comparable.
Part B, PDNs: the four PDNs at once, each on its own CUDA stream in its own Python thread, versus one after another.
Outputs: out/e4_batching/{results.jsonl, seeds.csv, pdns.csv, throughput.png}
"""
import argparse
import os
import sys
import threading
import time
import traceback

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "common"))
import numpy as np                     # noqa: E402
import torch                           # noqa: E402
import gp_common as G                  # noqa: E402
from gpu_pso import GpuPSO             # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--pdns", default="pdn1,pdn2,pdn3,pdn4")
ap.add_argument("--Rs", default="1,2,4,8,16,32")
ap.add_argument("--swarm", default="50x15")
ap.add_argument("--level", default="T2")
ap.add_argument("--evaluator", default="torch", help="torch | fused | fused_prune")
ap.add_argument("--max-caps", type=int, default=40)
ap.add_argument("--skip-streams", action="store_true")
args = ap.parse_args()
OUT = G.outdir("e4_batching")
JL = os.path.join(OUT, "results.jsonl")
G.write_jsonl(JL, {"env": G.env_info(), "args": vars(args)})
P, I = (int(x) for x in args.swarm.split("x"))


def thr_of(S):
    lv = args.level if args.level in S.levels else (sorted(S.levels)[0] if S.levels else "half_bare")
    return float(S.levels[lv]) if S.levels else S.bare * 0.5


seed_rows = []
setups = {}
for key in args.pdns.split(","):
    S = G.Setup(key)
    setups[key] = S
    thr = thr_of(S)
    print(f"\n== {key} thr={thr:.5g}", flush=True)
    for R in G.parse_list(args.Rs):
        try:
            pso = GpuPSO(S, P=P, I=I, R=R, max_caps=args.max_caps, evaluator=args.evaluator, seed=777)
            recs = pso.run(thr)
            wall_b = recs[0]["batch_wall_s"]
            useful = sum(r["n_evals"] for r in recs)
            computed = R * P * I * recs[0]["last_caps"]
            # sequential reference: same per-run seeds -> run r of the batch uses the same RNG draws only when R == 1,
            # so the sequential arm is R independent single runs with seeds 777 + 1000*r
            G.sync()
            t0 = time.perf_counter()
            seq = []
            for r in range(R):
                seq += GpuPSO(S, P=P, I=I, R=1, max_caps=args.max_caps, evaluator=args.evaluator, seed=777 + 1000 * r).run(thr)
            G.sync()
            wall_s = time.perf_counter() - t0
            rec = dict(pdn=key, R=R, swarm=args.swarm, evaluator=args.evaluator, batch_wall_s=wall_b, seq_wall_s=wall_s,
                       batch_runs_per_s=R / wall_b, seq_runs_per_s=R / wall_s, speedup=wall_s / wall_b,
                       batch_success=float(np.mean([r["success"] for r in recs])), seq_success=float(np.mean([r["success"] for r in seq])),
                       efficiency=useful / max(1, computed))
        except Exception as e:
            traceback.print_exc()
            rec = dict(pdn=key, R=R, error=f"{type(e).__name__}: {str(e)[:300]}")
        seed_rows.append(rec)
        G.write_jsonl(JL, dict(part="seeds", **rec))
        print("  ", {a: (round(b, 3) if isinstance(b, float) else b) for a, b in rec.items()}, flush=True)

# ---------------- Part B: PDNs on concurrent streams
pdn_rows = []
if not args.skip_streams and G.DEV.type == "cuda":
    def one(key, out, stream):
        S = setups[key]
        with torch.cuda.stream(stream):
            out[key] = GpuPSO(S, P=P, I=I, R=1, max_caps=args.max_caps, evaluator=args.evaluator, seed=999).run(thr_of(S))[0]
        stream.synchronize()

    G.sync()
    t0 = time.perf_counter()
    seq = {}
    for key in setups:
        one(key, seq, torch.cuda.current_stream())
    t_seq = time.perf_counter() - t0
    par, ths = {}, []
    G.sync()
    t0 = time.perf_counter()
    for key in setups:
        th = threading.Thread(target=one, args=(key, par, torch.cuda.Stream()))
        th.start()
        ths.append(th)
    for th in ths:
        th.join()
    G.sync()
    t_par = time.perf_counter() - t0
    rec = dict(pdns=",".join(setups), seq_wall_s=t_seq, streams_wall_s=t_par, speedup=t_seq / t_par,
               same_results=all(abs(seq[k]["best_cost"] - par[k]["best_cost"]) <= 1e-12 * seq[k]["best_cost"] for k in setups))
    pdn_rows.append(rec)
    G.write_jsonl(JL, dict(part="pdns", **rec))
    print("\nstreams", rec, flush=True)

import pandas as pd                    # noqa: E402
df = pd.DataFrame(seed_rows)
df.to_csv(os.path.join(OUT, "seeds.csv"), index=False)
pd.DataFrame(pdn_rows).to_csv(os.path.join(OUT, "pdns.csv"), index=False)
try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(5.5, 3.8))
    for key, d in df.dropna(subset=["batch_runs_per_s"]).groupby("pdn"):
        ax.plot(d.R, d.batch_runs_per_s, marker="o", label=f"{key} batched")
        ax.plot(d.R, d.seq_runs_per_s, ls="--", marker="x", label=f"{key} sequential")
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xlabel("runs R")
    ax.set_ylabel("runs / s")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "throughput.png"), dpi=150)
except Exception:
    traceback.print_exc()
print("\nwrote", OUT)
