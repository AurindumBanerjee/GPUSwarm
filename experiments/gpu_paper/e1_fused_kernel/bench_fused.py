"""
e1 -- Idea 1: fused tiny-solve kernel (complex-symmetric unpivoted LDL^T in registers) with warp-level early exit.

For every PDN and k in --ks, on B random placements (distinct pads, random parts):
  accuracy   max / median relative deviation of each kernel from torch_cost (pivoted batched solve, the GPUAll reference);
             this is also the stability check of the unpivoted LDL^T on real PDNs (PDN 2 is ill-conditioned)
  speed      median ms per batch for
               torch        gp_common.torch_cost (what GPUAll's woodbury_batch does)
               fused_L0     CuPy fused kernel, Z0 as stored (F,N,N)           -- uncoalesced reads
               fused_L1     CuPy fused kernel, frequency-major (N,N,F)       -- coalesced (Idea 2 layout)
               fused_warp   large-k kernel: one warp per (frequency, placement), matrix in shared memory (added 2026-12-03)
               fused_auto   dispatcher: fused_L1 for k <= FUSED_KSWITCH (16), fused_warp above -- the crossover is read off this table
               fused_prune  fused_auto with early exit; thr = the q-quantile of the exact costs (--prune-q), i.e. ~(1-q) of the
                            placements cannot beat their pbest and stop early
               triton       Triton prototype (k <= TRITON_KMAX)
  prune check  every pruned entry must be >= thr and every kept entry must equal the exact value.
Outputs: out/e1_fused_kernel/results.jsonl, summary.csv, speed_vs_k.png
"""
import argparse
import os
import sys
import traceback

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "common"))
import numpy as np                     # noqa: E402
import torch                           # noqa: E402
import gp_common as G                  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--pdns", default="pdn1,pdn2,pdn3,pdn4")
ap.add_argument("--ks", default="1,2,4,8,12,16,20,24,32,40,48")
ap.add_argument("--B", type=int, default=200, help="placements per batch (= swarm size)")
ap.add_argument("--reps", type=int, default=10)
ap.add_argument("--prune-q", type=float, default=0.3)
ap.add_argument("--methods", default="torch,fused_L0,fused_L1,fused_warp,fused_auto,fused_prune,triton")
args = ap.parse_args()

OUT = G.outdir("e1_fused_kernel")
JL = os.path.join(OUT, "results.jsonl")
G.write_jsonl(JL, {"env": G.env_info(), "args": vars(args)})
methods = args.methods.split(",")

from fused import Fused, HAVE_CUPY              # noqa: E402
from fused_triton import FusedTriton, HAVE_TRITON, TRITON_KMAX   # noqa: E402

rows = []
for key in args.pdns.split(","):
    S = G.Setup(key)
    print(f"\n== {key}: {S.describe()}", flush=True)
    kers = {}
    if HAVE_CUPY:
        kers["fused_L0"] = Fused(S, layout=0, kernel="thread")
        kers["fused_L1"] = Fused(S, layout=1, kernel="thread")
        kers["fused_warp"] = Fused(S, layout=1, kernel="warp")
        kers["fused_auto"] = Fused(S, layout=1, kernel="auto")
    if HAVE_TRITON and "triton" in methods:
        try:
            kers["triton"] = FusedTriton(S)
        except Exception as e:
            print("  triton unavailable:", e)
    for k in G.parse_list(args.ks):
        if k > S.npads:
            continue
        m, p = G.random_placements(S, args.B, k, seed=1000 + k)
        ref = G.torch_cost(S, m, p)
        thr = torch.quantile(ref, args.prune_q).expand(args.B).contiguous()
        rec = dict(pdn=key, k=k, B=args.B, nf=S.nf, N=S.N, n_obs=S.n_obs)
        for meth in methods:
            try:
                if meth == "torch":
                    fn = lambda: G.torch_cost(S, m, p)               # noqa: E731
                elif meth in ("fused_L0", "fused_L1", "fused_warp", "fused_auto"):
                    if meth not in kers:
                        continue
                    K = kers[meth]
                    fn = lambda K=K: K.cost(m, p)                    # noqa: E731
                elif meth == "fused_prune":
                    if "fused_L1" not in kers:
                        continue
                    K = kers["fused_auto"]
                    fn = lambda K=K: K.cost(m, p, thr=thr)           # noqa: E731
                elif meth == "triton":
                    if "triton" not in kers or k > TRITON_KMAX:
                        continue
                    K = kers["triton"]
                    fn = lambda K=K: K.cost(m, p)                    # noqa: E731
                else:
                    continue
                got = fn()
                if meth == "fused_prune":
                    kept = got < thr
                    pr_ok = bool(((got >= thr * (1 - 1e-12)) | kept).all())
                    rel = ((got[kept] - ref[kept]).abs() / ref[kept]) if kept.any() else torch.zeros(1, device=G.DEV)
                    rec["prune_frac"] = float((~kept).double().mean())
                    rec["prune_contract_ok"] = pr_ok and bool((ref[~kept] >= thr[~kept] * (1 - 1e-9)).all())
                else:
                    rel = (got - ref).abs() / ref
                rec[f"{meth}_ms"] = G.gpu_time(fn, reps=args.reps)
                rec[f"{meth}_maxrel"] = float(rel.max())
                rec[f"{meth}_medrel"] = float(rel.median())
            except Exception as e:
                rec[f"{meth}_error"] = f"{type(e).__name__}: {str(e)[:300]}"
                traceback.print_exc()
        rows.append(rec)
        G.write_jsonl(JL, rec)
        msg = "  ".join(f"{mm}={rec[mm + '_ms']:.2f}ms(err {rec[mm + '_maxrel']:.1e})" for mm in methods if mm + "_ms" in rec)
        print(f"  k={k:2d}  {msg}" + (f"  pruned={rec['prune_frac']:.0%} ok={rec['prune_contract_ok']}" if "prune_frac" in rec else ""),
              flush=True)
    del S, kers
    torch.cuda.empty_cache() if G.DEV.type == "cuda" else None

# ---------------------------------------------------------------- summary
import pandas as pd                    # noqa: E402
df = pd.DataFrame(rows)
for mth in methods:
    if f"{mth}_ms" in df and mth != "torch":
        df[f"{mth}_speedup"] = df["torch_ms"] / df[f"{mth}_ms"]
df.to_csv(os.path.join(OUT, "summary.csv"), index=False)
try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    pd_ = df.pdn.unique()
    fig, axs = plt.subplots(1, len(pd_), figsize=(4.2 * len(pd_), 3.6), squeeze=False)
    for ax, key in zip(axs[0], pd_):
        d = df[df.pdn == key]
        for mth in methods:
            if f"{mth}_ms" in d:
                ax.plot(d.k, d[f"{mth}_ms"], marker="o", ms=3, label=mth)
        ax.set_yscale("log")
        ax.set_title(f"{key} (B={args.B}, nf={int(d.nf.iloc[0])})")
        ax.set_xlabel("k (decaps)")
        ax.set_ylabel("ms per batch")
        ax.grid(alpha=0.3)
    axs[0][0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "speed_vs_k.png"), dpi=150)
except Exception:
    traceback.print_exc()
print("\nwrote", OUT)
