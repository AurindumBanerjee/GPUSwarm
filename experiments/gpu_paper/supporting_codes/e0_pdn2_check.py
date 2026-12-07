"""
e0_pdn2_check.py -- quick check of the e0 PDN 2 deviation (gpu_numpy vs cpu_numpy 7.5e-6 at k=1, recorded 2026-12-07).

Same placements as e0 (G.random_placements(S, 50, k, seed=500+k), first 5) on the same ranking band. For every placement it prints the
weighted peak from cpu_numpy (np.linalg.inv), cpu_solve (np.linalg.solve with one right-hand side per observation port) and gpu_numpy
(torch.linalg.inv_ex), the three pairwise relative differences, and the condition number of the matrix at the peak frequency.
If the CPU-vs-CPU difference is of the same size as GPU-vs-CPU, the deviation belongs to the board's conditioning, not to the GPU arm.
Run: PYTHONUTF8=1 taskset -c 0 python e0_pdn2_check.py [--pdn pdn2] [--ks 1,4]   (output: out/e0_baselines/pdn2_check.csv)
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "common"))
import numpy as np                     # noqa: E402
import pandas as pd                    # noqa: E402
import torch                           # noqa: E402
import gp_common as G                  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--pdn", default="pdn2")
ap.add_argument("--ks", default="1,4,8,16")
ap.add_argument("--n", type=int, default=5)
args = ap.parse_args()

S = G.Setup(args.pdn)
core, prob = S.core, S.prob
d = core.library()["d"]
fband = S.fidx.cpu().numpy()
w = S.w.cpu().numpy()
Ycu = torch.from_numpy(np.ascontiguousarray(prob.y)).to(G.DEV, G.CD)
Dcu = torch.from_numpy(np.ascontiguousarray(d, dtype=np.complex128)).to(G.DEV, G.CD)


def assemble(cfg):
    A = prob.y[fband].copy()
    for c, p in cfg:
        A[:, p, p] += d[c][fband]
    return A


def peak_numpy(A):
    zd = core._diag_obs(np.linalg.inv(A), prob)
    pf = (zd * w).max(axis=-1)
    return float(pf.max()), int(pf.argmax())


def peak_solve(A):
    E = np.zeros((len(fband), prob.N, prob.n_obs), np.complex128)
    for k in range(prob.n_obs):
        E[:, k, k] = 1.0
    X = np.linalg.solve(A, E)
    zd = np.abs(np.stack([X[:, k, k] for k in range(prob.n_obs)], axis=1))
    return float((zd * w).max())


def peak_gpu(m, p):
    Y = Ycu.index_select(0, S.fidx)
    D = Dcu.index_select(1, S.fidx)
    A = Y.clone()
    for j in range(p.shape[1]):
        A[:, p[0, j], p[0, j]] += D[m[0, j]]
    Z, info = torch.linalg.inv_ex(A)
    zd = torch.diagonal(Z[..., :S.n_obs, :S.n_obs], dim1=-2, dim2=-1).abs()
    return float((zd * S.w).amax(-1).amax(-1))


def peak_mp(A, ipk):
    """weighted diagonal-observation peak at band index ipk in 50-digit arithmetic (mpmath), the independent reference"""
    import mpmath as mp
    mp.mp.dps = 50
    M = mp.matrix(A.shape[1], A.shape[1])
    for i in range(A.shape[1]):
        for j in range(A.shape[1]):
            M[i, j] = mp.mpc(float(A[ipk, i, j].real), float(A[ipk, i, j].imag))
    Z = mp.inverse(M)
    return float(max(w[o] * abs(Z[o, o]) for o in range(prob.n_obs)))


rows = []
for k in G.parse_list(args.ks):
    if k > S.npads:
        continue
    m, p = G.random_placements(S, 50, k, seed=500 + k)
    for i in range(args.n):
        cfg = list(zip(m[i].tolist(), p[i].tolist()))
        A = assemble(cfg)
        pn, ipk = peak_numpy(A)
        ps = peak_solve(A)
        pg = peak_gpu(m[i:i + 1], p[i:i + 1])
        cond = float(np.linalg.cond(A[ipk]))
        pm = peak_mp(A, ipk)       # reference at the CPU peak frequency (the GPU peak is at the same frequency when the values agree to < 1e-3)
        rows.append(dict(pdn=args.pdn, k=k, placement=i, cpu_numpy=pn, cpu_solve=ps, gpu_numpy=pg, mp50=pm,
                         rel_cpu_vs_mp=abs(pn - pm) / pm, rel_gpu_vs_mp=abs(pg - pm) / pm,
                         rel_solve_vs_numpy=abs(ps - pn) / pn, rel_gpu_vs_numpy=abs(pg - pn) / pn,
                         rel_gpu_vs_solve=abs(pg - ps) / ps, cond_at_peak=cond, peak_freq_index=int(fband[ipk])))
df = pd.DataFrame(rows)
pd.set_option("display.width", 250)
pd.set_option("display.max_columns", 30)
print(df.to_string(index=False, float_format=lambda x: f"{x:.3e}"))
print("\nper k, max over placements:")
print(df.groupby("k")[["rel_solve_vs_numpy", "rel_gpu_vs_numpy", "rel_gpu_vs_solve", "rel_cpu_vs_mp", "rel_gpu_vs_mp", "cond_at_peak"]].max().to_string(float_format=lambda x: f"{x:.3e}"))
out = os.path.join(G.OUT, "e0_baselines", f"{args.pdn}_check.csv")
df.to_csv(out, index=False)
print("wrote", out)
