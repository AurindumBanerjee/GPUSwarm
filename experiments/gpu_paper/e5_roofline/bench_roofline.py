"""
e5 -- Idea 5: roofline and cost model for the evaluation kernels.

1. Machine ceilings, measured: FP64 peak (large float64 and complex128 matmul) and DRAM bandwidth (large device copy).
2. Kernels on every PDN (or synthetic grids with --synthetic), k in --ks, B placements:
     torch        batched Woodbury (gp_common.torch_cost)
     fused        fused LDL^T kernel, layout 1 (CuPy)
     gpu_numpy    full N x N inverse per placement (GPUAll's reference), timed on a few placements and scaled to B
   with an analytic count per (placement, frequency):
     torch   flops 8(k^3/3 + k^2 n_obs + k n_obs) + gather;  bytes 16(3k^2 + 2k n_obs + k)  (gather written + LU read/write)
     fused   flops 8(k^3/6 + k^2/2 n_obs) ;                  bytes 16(k(k+1)/2 + k n_obs + n_obs + k)  (reads only)
     numpy   flops 8 N^3 ;                                    bytes 16 * 3 N^2
   -> achieved GFLOP/s, arithmetic intensity, fraction of the roof.
3. Cost model: per kernel, t = c0 + c1*flops + c2*bytes fitted by NNLS on the measurements (relative weighting), leave-one-PDN-out
   error, and the fastest kernel per (PDN, k) -- the decision table a dispatcher would use.
Outputs: out/e5_roofline/{ceilings.json, kernels.csv, model.csv, decision.csv, roofline.png}
"""
import argparse
import json
import os
import sys
import traceback

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "common"))
import numpy as np                     # noqa: E402
import torch                           # noqa: E402
import gp_common as G                  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--pdns", default="pdn1,pdn2,pdn3,pdn4")
ap.add_argument("--synthetic", default="", help="extra synthetic sizes N:F:n_obs, e.g. '41:1500:1,121:3000:5'")
ap.add_argument("--ks", default="1,2,4,8,16,24,32,40,48")
ap.add_argument("--B", type=int, default=200)
ap.add_argument("--reps", type=int, default=7)
ap.add_argument("--numpy-samples", type=int, default=4)
args = ap.parse_args()
OUT = G.outdir("e5_roofline")
G.write_jsonl(os.path.join(OUT, "results.jsonl"), {"env": G.env_info(), "args": vars(args)})

# ---------------- 1. ceilings
ceil = {}
n = 4096 if G.DEV.type == "cuda" else 512
a = torch.randn(n, n, dtype=torch.float64, device=G.DEV)
ceil["fp64_gflops"] = 2 * n ** 3 / (G.gpu_time(lambda: a @ a, 5) * 1e-3) / 1e9
ac = torch.randn(n // 2, n // 2, dtype=torch.complex128, device=G.DEV)
ceil["c128_gflops"] = 8 * (n // 2) ** 3 / (G.gpu_time(lambda: ac @ ac, 5) * 1e-3) / 1e9
x = torch.empty(int(2.5e8 if G.DEV.type == "cuda" else 2e7), dtype=torch.float64, device=G.DEV)
y = torch.empty_like(x)
ceil["dram_gbs"] = 2 * x.numel() * 8 / (G.gpu_time(lambda: y.copy_(x), 5) * 1e-3) / 1e9
ceil.update(G.env_info())
del a, ac, x, y
json.dump(ceil, open(os.path.join(OUT, "ceilings.json"), "w"), indent=2, default=str)
print("ceilings", ceil, flush=True)

try:
    from fused import Fused, HAVE_CUPY
except Exception:
    HAVE_CUPY = False


def counts(kern, k, N, no):
    if kern == "torch":
        return 8 * (k ** 3 / 3 + k * k * no + k * no), 16 * (3 * k * k + 2 * k * no + k)
    if kern in ("fused", "fused_warp"):
        return 8 * (k ** 3 / 6 + k * k * no / 2), 16 * (k * (k + 1) / 2 + k * no + no + k)
    return 8 * N ** 3, 16 * 3 * N * N


rows = []
targets = [(k, {}) for k in args.pdns.split(",") if k]
for spec in [s for s in args.synthetic.split(",") if s]:
    N_, F_, no_ = (int(v) for v in spec.split(":"))
    targets.append(("synthetic", dict(N=N_, F=F_, n_obs=no_)))
for key, kw in targets:
    S = G.Setup(key, **kw)
    name = key if key != "synthetic" else f"syn_N{S.N}_F{S.F}_o{S.n_obs}"
    print(f"\n== {name}", flush=True)
    KS = {"fused": Fused(S, layout=1, kernel="thread"), "fused_warp": Fused(S, layout=1, kernel="warp")} if HAVE_CUPY else {}
    # gpu_numpy: k-independent, time once on a few placements
    m1, p1 = G.random_placements(S, args.numpy_samples, 8, seed=5)
    Y = torch.linalg.inv(S.Z0)

    def gpu_numpy():
        for i in range(m1.shape[0]):
            A = Y.clone()
            A[:, p1[i], p1[i]] += 1.0 / S.DINV[m1[i]].T
            torch.linalg.inv_ex(A.index_select(0, S.fidx))
    t_np = G.gpu_time(gpu_numpy, 3, 1) / m1.shape[0] * args.B
    for k in G.parse_list(args.ks):
        if k > S.npads:
            continue
        m, p = G.random_placements(S, args.B, k, seed=k)
        meas = {"torch": G.gpu_time(lambda: G.torch_cost(S, m, p), args.reps), "gpu_numpy": t_np}
        for kn, K in KS.items():
            try:
                meas[kn] = G.gpu_time(lambda K=K: K.cost(m, p), args.reps)
            except Exception:
                traceback.print_exc()
        for kern, ms in meas.items():
            fl, by = counts(kern, k, S.N, S.n_obs)
            tot_f, tot_b = fl * args.B * S.nf, by * args.B * S.nf
            rows.append(dict(target=name, N=S.N, nf=S.nf, n_obs=S.n_obs, k=k, kernel=kern, ms=ms, flops=tot_f, bytes=tot_b,
                             gflops=tot_f / (ms * 1e-3) / 1e9, intensity=tot_f / tot_b,
                             roof_frac=(tot_f / (ms * 1e-3) / 1e9) / min(ceil["fp64_gflops"], ceil["dram_gbs"] * tot_f / tot_b)))
        print("  k=%2d " % k + "  ".join(f"{a}={b:.2f}ms" for a, b in meas.items()), flush=True)
    del S, KS
    if G.DEV.type == "cuda":
        torch.cuda.empty_cache()

import pandas as pd                    # noqa: E402
from scipy.optimize import nnls        # noqa: E402
df = pd.DataFrame(rows)
df.to_csv(os.path.join(OUT, "kernels.csv"), index=False)

# ---------------- 3. cost model
mod_rows, pred = [], []
for kern, d in df.groupby("kernel"):
    X = np.stack([np.ones(len(d)), d.flops.values / 1e9, d.bytes.values / 1e9], 1)
    yv = d.ms.values
    wts = 1.0 / yv
    coef = nnls(X * wts[:, None], yv * wts)[0]
    errs = []
    for t in d.target.unique():                                   # leave one target out
        tr, te = d.target.values != t, d.target.values == t
        if tr.sum() < 3:
            continue
        c = nnls(X[tr] * wts[tr, None], yv[tr] * wts[tr])[0]
        errs += list(np.abs(X[te] @ c - yv[te]) / yv[te])
    mod_rows.append(dict(kernel=kern, c0_ms=coef[0], ms_per_gflop=coef[1], ms_per_gb=coef[2],
                         loo_median_err=float(np.median(errs)) if errs else np.nan, loo_max_err=float(np.max(errs)) if errs else np.nan))
pd.DataFrame(mod_rows).to_csv(os.path.join(OUT, "model.csv"), index=False)
dec = df.loc[df.groupby(["target", "k"]).ms.idxmin(), ["target", "k", "kernel", "ms"]]
dec.to_csv(os.path.join(OUT, "decision.csv"), index=False)
print(pd.DataFrame(mod_rows).to_string())
print(dec.to_string())

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6, 4.2))
    I_ = np.logspace(-2, 3, 200)
    ax.plot(I_, np.minimum(ceil["fp64_gflops"], ceil["dram_gbs"] * I_), "k-", lw=1.5, label="roof (FP64, DRAM)")
    for kern, d in df.groupby("kernel"):
        ax.scatter(d.intensity, d.gflops, s=12, label=kern)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("arithmetic intensity (flop / byte)")
    ax.set_ylabel("GFLOP/s")
    ax.grid(alpha=0.3, which="both")
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "roofline.png"), dpi=150)
except Exception:
    traceback.print_exc()
print("\nwrote", OUT)
