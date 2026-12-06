"""
e0 -- baselines: bare CPU vs bare GPU, no Woodbury, no cache, no pruning.

"Bare" = assemble Y + diag(decaps) and invert the full N x N matrix at every frequency, as AllCPU's `numpy` and `pure_python`
methods do. Four evaluators, all scoring the same random placements (distinct pads, random parts) per PDN and k:

  cpu_pure_python  AllCPU core.inv_pure_python: Gauss-Jordan with partial pivoting in plain Python lists (no numpy).
                   Hours per placement on PDN 3/4, so it is timed on --pp-freqs evenly spaced frequencies of the ranking band
                   and on --pp-placements placements, then scaled to the full band (column `extrapolated` = True).
  cpu_solve        AllCPU "solve" (LAPACK LU solve, one right-hand side per observation port; the MAPCON/ISCAS method), added 2026-12-07.
  cpu_numpy        AllCPU core.peaks_all_bands(..., "numpy"): np.linalg.inv over the (F,N,N) stack, one placement at a time.
                   BLAS threads from the environment (run_all.sh pins 1, as in the CPU studies; E0_BLAS_THREADS overrides).
  gpu_numpy        GPUAll's gpu_numpy arm: torch.linalg.inv_ex on the GPU, one placement at a time (the GPUAll reference).
  gpu_numpy_batch  the same full inverses, but B placements per call (chunked to fit memory): bare GPU with batching only.
  gpu_gauss_jordan the pure_python algorithm on the GPU: Gauss-Jordan with partial pivoting written in elementwise torch ops,
                   vectorised over placements and frequencies, no cuBLAS/cuSOLVER -- the GPU counterpart of pure_python.

Per (PDN, k): seconds per placement evaluation, evaluations/s, speed-up of each GPU arm over its CPU counterpart
(gpu_numpy and gpu_numpy_batch vs cpu_numpy; gpu_gauss_jordan vs cpu_pure_python; cpu_numpy vs cpu_pure_python), and the max
relative deviation of every arm's cost from cpu_numpy (same frequencies).
Outputs: out/e0_baselines/{results.jsonl, summary.csv, speedup.png}
"""
import argparse
import os
import sys
import time
import traceback

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "common"))
import numpy as np                     # noqa: E402
import torch                           # noqa: E402
import gp_common as G                  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--pdns", default="pdn1,pdn2,pdn3,pdn4")
ap.add_argument("--ks", default="1,4,8,16")
ap.add_argument("--B", type=int, default=50, help="placements for the batched GPU arms (= a 50-particle swarm iteration)")
ap.add_argument("--cpu-placements", type=int, default=5, help="placements timed with cpu_numpy and gpu_numpy")
ap.add_argument("--pp-placements", type=int, default=1, help="placements timed with cpu_pure_python")
ap.add_argument("--pp-freqs", type=int, default=12, help="ranking-band frequencies timed with cpu_pure_python (then scaled)")
ap.add_argument("--reps", type=int, default=3)
ap.add_argument("--methods", default="cpu_pure_python,cpu_numpy,cpu_solve,gpu_numpy,gpu_numpy_batch,gpu_gauss_jordan")
args = ap.parse_args()
OUT = G.outdir("e0_baselines")
JL = os.path.join(OUT, "results.jsonl")
info = G.env_info()
info["blas_threads"] = os.environ.get("OMP_NUM_THREADS")
G.write_jsonl(JL, {"env": info, "args": vars(args)})
methods = args.methods.split(",")
MAX_ELEMS = float(os.environ.get("E0_MAX_ELEMS", "6e7"))


def cost_from_diag(S, zd, fsel):
    """zd (..., F', n_obs) |Z_kk| on frequencies fsel (subset of the ranking band) -> weighted peak."""
    w = S.w.cpu().numpy() if isinstance(zd, np.ndarray) else S.w
    return (zd * w).max(axis=-1).max(axis=-1) if isinstance(zd, np.ndarray) else (zd * w).amax(-1).amax(-1)


# ---------------------------------------------------------------- evaluators
def cpu_numpy(S, cfg, fsel):
    core, prob = S.core, S.prob
    d = core.library()["d"]
    A = prob.y[fsel].copy()
    for c, p in cfg:
        A[:, p, p] += d[c][fsel]
    try:
        zd = core._diag_obs(np.linalg.inv(A), prob)
    except np.linalg.LinAlgError:
        return G.BIG
    return float(cost_from_diag(S, zd, fsel))


def cpu_solve(S, cfg, fsel):
    """AllCPU 'solve' (the LAPACK solve of the MAPCON/ISCAS papers): one LU per frequency, one right-hand side per observation port."""
    core, prob = S.core, S.prob
    d = core.library()["d"]
    A = prob.y[fsel].copy()
    for c, p in cfg:
        A[:, p, p] += d[c][fsel]
    E = np.zeros((len(fsel), prob.N, prob.n_obs), np.complex128)
    for k in range(prob.n_obs):
        E[:, k, k] = 1.0
    try:
        X = np.linalg.solve(A, E)
    except np.linalg.LinAlgError:
        return G.BIG
    zd = np.abs(np.stack([X[:, k, k] for k in range(prob.n_obs)], axis=1))
    return float(cost_from_diag(S, zd, fsel))


def cpu_pure_python(S, cfg, fsel):
    core, prob = S.core, S.prob
    try:
        zd = np.array([core.inv_pure_python(prob, cfg, int(f)) for f in fsel])
    except ZeroDivisionError:
        return G.BIG
    return float(cost_from_diag(S, zd, fsel))


def _assemble(S, m, p, ft):
    """(b,F',N,N) Y + diag(d) on the GPU for placements m,p (b,k)."""
    Y = S.Y.index_select(0, ft)
    D = S.D.index_select(1, ft)
    b = m.shape[0]
    A = Y.unsqueeze(0).repeat(b, 1, 1, 1)
    bi = torch.arange(b, device=G.DEV)[:, None].expand_as(p)
    for j in range(p.shape[1]):
        A[bi[:, j], :, p[:, j], p[:, j]] += D[m[:, j]]
    return A


def gpu_numpy_batch(S, m, p, ft):
    N, Fp = S.N, ft.numel()
    ch = max(1, int(MAX_ELEMS // (Fp * N * N)))
    out = []
    for s in range(0, m.shape[0], ch):
        A = _assemble(S, m[s:s + ch], p[s:s + ch], ft)
        Z, info = torch.linalg.inv_ex(A)
        zd = torch.diagonal(Z[..., :S.n_obs, :S.n_obs], dim1=-2, dim2=-1).abs()
        c = (zd * S.w).amax(-1).amax(-1)
        bad = (info != 0).any(-1) | ~torch.isfinite(c)
        out.append(torch.where(bad, torch.full_like(c, G.BIG), c))
    return torch.cat(out)


def gpu_numpy_single(S, m, p, ft):
    return torch.cat([gpu_numpy_batch(S, m[i:i + 1], p[i:i + 1], ft) for i in range(m.shape[0])])


def gpu_gauss_jordan(S, m, p, ft):
    """partial-pivot Gauss-Jordan on [A | I] with elementwise torch ops only (no linalg library), batched (b, F')."""
    N, Fp = S.N, ft.numel()
    ch = max(1, int(MAX_ELEMS // (Fp * N * 2 * N)))
    out = []
    for s in range(0, m.shape[0], ch):
        A = _assemble(S, m[s:s + ch], p[s:s + ch], ft)
        b = A.shape[0]
        M = torch.cat([A, torch.eye(N, dtype=A.dtype, device=G.DEV).expand(b, Fp, N, N)], dim=-1)   # (b,F',N,2N)
        bad = torch.zeros(b, Fp, dtype=torch.bool, device=G.DEV)
        rows = torch.arange(N, device=G.DEV)
        for col in range(N):
            piv = col + M[..., col:, col].abs().argmax(-1)                                   # (b,F')
            bad |= M[..., col, col].abs() < 1e-300
            idx = piv[..., None, None].expand(b, Fp, 1, 2 * N)
            prow = M.gather(2, idx)
            crow = M[..., col:col + 1, :].clone()
            M.scatter_(2, idx, crow)                                                         # swap rows col <-> piv
            M[..., col:col + 1, :] = prow
            pr = M[..., col, :] / M[..., col, col:col + 1]
            M[..., col, :] = pr
            fac = M[..., :, col].clone()
            fac[..., col] = 0
            M -= fac[..., :, None] * pr[..., None, :]
        Zi = M[..., N:]
        zd = torch.stack([Zi[..., k, k] for k in range(S.n_obs)], -1).abs()
        c = (zd * S.w).amax(-1).amax(-1)
        c = torch.where(bad.any(-1) | ~torch.isfinite(c), torch.full_like(c, G.BIG), c)
        out.append(c)
    return torch.cat(out)


def timed_cpu(fn):
    t = time.perf_counter()
    r = fn()
    return r, time.perf_counter() - t


# ---------------------------------------------------------------- main loop
rows = []
for key in args.pdns.split(","):
    S = G.Setup(key)
    S.Y = torch.from_numpy(np.ascontiguousarray(S.prob.y)).to(G.DEV, G.CD)
    S.D = torch.from_numpy(np.ascontiguousarray(S.core.library()["d"], dtype=np.complex128)).to(G.DEV, G.CD)
    fband = S.fidx.cpu().numpy()
    fpp = fband[np.linspace(0, len(fband) - 1, min(args.pp_freqs, len(fband))).round().astype(int)]
    ft_band, ft_pp = S.fidx, torch.from_numpy(fpp).to(G.DEV)
    print(f"\n== {key}: {S.describe()}  pure_python on {len(fpp)} of {len(fband)} band frequencies", flush=True)
    for k in G.parse_list(args.ks):
        if k > S.npads:
            continue
        m, p = G.random_placements(S, max(args.B, args.cpu_placements), k, seed=500 + k)
        cfgs = [list(zip(m[i].tolist(), p[i].tolist())) for i in range(m.shape[0])]
        nc, npp = args.cpu_placements, args.pp_placements
        rec = dict(pdn=key, k=k, N=S.N, nf=len(fband), n_obs=S.n_obs, B=args.B, pp_freqs=len(fpp))
        try:
            # references on the full band and on the pure_python subset
            ref = np.array([cpu_numpy(S, c, fband) for c in cfgs[:nc]])
            ref_pp = np.array([cpu_numpy(S, c, fpp) for c in cfgs[:npp]])
            if "cpu_numpy" in methods:
                ts = [timed_cpu(lambda: [cpu_numpy(S, c, fband) for c in cfgs[:nc]])[1] for _ in range(args.reps)]
                rec["cpu_numpy_s"] = float(np.median(ts)) / nc
                rec["cpu_numpy_maxrel"] = 0.0
            if "cpu_solve" in methods:
                got = np.array([cpu_solve(S, c, fband) for c in cfgs[:nc]])
                ts = [timed_cpu(lambda: [cpu_solve(S, c, fband) for c in cfgs[:nc]])[1] for _ in range(args.reps)]
                rec["cpu_solve_s"] = float(np.median(ts)) / nc
                rec["cpu_solve_maxrel"] = float(np.max(np.abs(got - ref) / ref))
            if "cpu_pure_python" in methods:
                got, t = timed_cpu(lambda: np.array([cpu_pure_python(S, c, fpp) for c in cfgs[:npp]]))
                rec["cpu_pure_python_s"] = t / npp * len(fband) / len(fpp)
                rec["cpu_pure_python_maxrel"] = float(np.max(np.abs(got - ref_pp) / ref_pp))
                rec["extrapolated"] = len(fpp) < len(fband)
            if "gpu_numpy" in methods:
                fn = lambda: gpu_numpy_single(S, m[:nc], p[:nc], ft_band)       # noqa: E731
                got = fn().cpu().numpy()
                rec["gpu_numpy_s"] = G.gpu_time(fn, args.reps, 1) * 1e-3 / nc
                rec["gpu_numpy_maxrel"] = float(np.max(np.abs(got - ref) / ref))
            if "gpu_numpy_batch" in methods:
                fn = lambda: gpu_numpy_batch(S, m[:args.B], p[:args.B], ft_band)  # noqa: E731
                got = fn()[:nc].cpu().numpy()
                rec["gpu_numpy_batch_s"] = G.gpu_time(fn, args.reps, 1) * 1e-3 / args.B
                rec["gpu_numpy_batch_maxrel"] = float(np.max(np.abs(got - ref) / ref))
            if "gpu_gauss_jordan" in methods:
                fn = lambda: gpu_gauss_jordan(S, m[:args.B], p[:args.B], ft_band)  # noqa: E731
                got = fn()[:nc].cpu().numpy()
                rec["gpu_gauss_jordan_s"] = G.gpu_time(fn, args.reps, 1) * 1e-3 / args.B
                rec["gpu_gauss_jordan_maxrel"] = float(np.max(np.abs(got - ref) / ref))
        except Exception as e:
            traceback.print_exc()
            rec["error"] = f"{type(e).__name__}: {str(e)[:300]}"
        for a, b in (("gpu_numpy", "cpu_numpy"), ("gpu_numpy_batch", "cpu_numpy"), ("gpu_gauss_jordan", "cpu_pure_python"),
                     ("cpu_numpy", "cpu_pure_python"), ("gpu_numpy_batch", "cpu_pure_python"),
                     ("cpu_solve", "cpu_pure_python"), ("gpu_numpy", "cpu_solve"), ("gpu_numpy_batch", "cpu_solve")):
            if f"{a}_s" in rec and f"{b}_s" in rec:
                rec[f"x_{a}_vs_{b}"] = rec[f"{b}_s"] / rec[f"{a}_s"]
        rows.append(rec)
        G.write_jsonl(JL, rec)
        print(f"  k={k:2d}  " + "  ".join(f"{mm}={rec[mm + '_s']:.3g}s(err {rec.get(mm + '_maxrel', 0):.0e})"
                                          for mm in methods if mm + "_s" in rec)
              + "  | " + "  ".join(f"{a[2:]}={v:.1f}x" for a, v in rec.items() if a.startswith("x_")), flush=True)
    del S
    if G.DEV.type == "cuda":
        torch.cuda.empty_cache()

import pandas as pd                    # noqa: E402
df = pd.DataFrame(rows)
df.to_csv(os.path.join(OUT, "summary.csv"), index=False)
try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6.5, 4))
    agg = df.groupby("pdn")[[f"{m}_s" for m in methods if f"{m}_s" in df]].median()
    agg.plot(kind="bar", logy=True, ax=ax)
    ax.set_ylabel("seconds per placement evaluation (median over k)")
    ax.grid(alpha=0.3, axis="y")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "speedup.png"), dpi=150)
except Exception:
    traceback.print_exc()
print("\nwrote", OUT)
