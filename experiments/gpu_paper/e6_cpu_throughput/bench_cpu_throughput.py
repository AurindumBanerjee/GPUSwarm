"""
e6 -- multi-core CPU throughput vs GPU throughput (EMC+SIPI draft, Sec. V-B: "a 32-core server would beat a GPU full inverse").

CPU side: for each PDN and each worker count W in --workers, W processes are started together, each pinned to its own physical core
(cores from --cores, default 0..31), BLAS = 1 thread, each repeatedly scoring random placements (k decaps) with AllCPU's
core.peaks_all_bands(prob, cfg, method) for --seconds after a barrier. Throughput = total evaluations / wall time, for
method = solve (LAPACK solve, ours) and numpy (full inverse).
GPU side (same process run, same PDN, same k): evaluations/s of gpu_numpy (one placement per call), the batched Woodbury solve and
the fused thread kernel (B = 50 and 200 placements per call), with and without early exit (thr = median cost, i.e. ~half pruned).
Outputs: out/e6_cpu_throughput/{results.jsonl, throughput.csv, throughput.png}
"""
import argparse
import multiprocessing as mp
import os
import sys
import time
import traceback

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "common"))

ap = argparse.ArgumentParser()
ap.add_argument("--pdns", default="pdn1,pdn2,pdn3,pdn4")
ap.add_argument("--workers", default="1,2,4,8,16,32")
ap.add_argument("--cores", default="", help="comma list of logical CPUs, one per physical core (default 0..31)")
ap.add_argument("--methods", default="solve,numpy")
ap.add_argument("--k", type=int, default=8)
ap.add_argument("--seconds", type=float, default=60.0)
ap.add_argument("--gpu-reps", type=int, default=10)
args = ap.parse_args()


def worker(key, method, k, seconds, core, seed, barrier, q):
    for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[v] = "1"
    try:
        os.sched_setaffinity(0, {core})
    except Exception:
        pass
    import numpy as np
    import gp_common as G  # sets sys.path for AllCPU
    import allcpu_pdns as AP
    cell = AP.Cell(key)
    core_m = cell.core
    cell.select_band(G.default_band(core_m.BANDS))
    prob = cell.prob
    g = np.random.default_rng(seed)
    pads = np.asarray(prob.pads)
    C = core_m.library()["d"].shape[0]
    cfgs = [list(zip(g.integers(0, C, k).tolist(), g.choice(pads, k, replace=False).tolist())) for _ in range(64)]
    core_m.peaks_all_bands(prob, cfgs[0], method)                    # warm-up
    barrier.wait()
    t0 = time.perf_counter()
    n = 0
    while time.perf_counter() - t0 < seconds:
        core_m.peaks_all_bands(prob, cfgs[n % 64], method)
        n += 1
    q.put((n, time.perf_counter() - t0))


def cpu_throughput(key, method, W, cores):
    ctx = mp.get_context("spawn")
    bar = ctx.Barrier(W)
    q = ctx.Queue()
    ps = [ctx.Process(target=worker, args=(key, method, args.k, args.seconds, cores[i % len(cores)], 100 + i, bar, q)) for i in range(W)]
    for p in ps:
        p.start()
    res = [q.get() for _ in range(W)]
    for p in ps:
        p.join()
    n = sum(r[0] for r in res)
    wall = max(r[1] for r in res)
    return n / wall, n


if __name__ == "__main__":
    import numpy as np
    import torch
    import gp_common as G
    OUT = G.outdir("e6_cpu_throughput")
    JL = os.path.join(OUT, "results.jsonl")
    G.write_jsonl(JL, {"env": G.env_info(), "args": vars(args)})
    cores = [int(c) for c in args.cores.split(",")] if args.cores else list(range(32))
    rows = []
    for key in args.pdns.split(","):
        # ---- CPU
        for method in args.methods.split(","):
            for W in G.parse_list(args.workers):
                try:
                    tp, n = cpu_throughput(key, method, W, cores)
                    rec = dict(pdn=key, device="cpu", method=method, workers=W, k=args.k, evals_per_s=tp, evals=n)
                except Exception as e:
                    traceback.print_exc()
                    rec = dict(pdn=key, device="cpu", method=method, workers=W, error=str(e)[:300])
                rows.append(rec)
                G.write_jsonl(JL, rec)
                print(rec, flush=True)
        # ---- GPU
        S = G.Setup(key)
        S.Y = torch.from_numpy(np.ascontiguousarray(S.prob.y)).to(G.DEV, G.CD)
        S.D = torch.from_numpy(np.ascontiguousarray(S.core.library()["d"], dtype=np.complex128)).to(G.DEV, G.CD)
        try:
            from fused import Fused
            K = Fused(S, layout=1, kernel="thread")
        except Exception:
            K = None
        for B in (1, 50, 200):
            m, p = G.random_placements(S, B, args.k, seed=9)
            arms = {}
            if B == 1:
                def gnp(m=m, p=p):
                    A = S.Y.clone()                              # all F frequencies, as the CPU methods
                    for j in range(p.shape[1]):
                        A[:, p[0, j], p[0, j]] += S.D[m[0, j]]
                    torch.linalg.inv_ex(A)
                arms["gpu_numpy"] = gnp
            fall = torch.arange(S.F, device=G.DEV)                  # all frequencies (canonical bands are the whole grid)
            arms["gpu_woodbury"] = lambda m=m, p=p: G.torch_cost(S, m, p, fidx=fall)
            if K is not None:
                ref = G.torch_cost(S, m, p)
                thr = ref.median().expand(B).contiguous()
                arms["gpu_fused"] = lambda m=m, p=p: K.cost(m, p)
                arms["gpu_fused_prune"] = lambda m=m, p=p, thr=thr: K.cost(m, p, thr=thr)
            for name, fn in arms.items():
                ms = G.gpu_time(fn, args.gpu_reps, 2)
                rec = dict(pdn=key, device="gpu", method=name, batch=B, k=args.k, evals_per_s=B / (ms * 1e-3))
                rows.append(rec)
                G.write_jsonl(JL, rec)
                print(rec, flush=True)
        del S, K
        torch.cuda.empty_cache()

    import pandas as pd
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(OUT, "throughput.csv"), index=False)
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        pdns = df.pdn.unique()
        fig, axs = plt.subplots(1, len(pdns), figsize=(3.6 * len(pdns), 3), squeeze=False)
        for ax, key in zip(axs[0], pdns):
            d = df[(df.pdn == key) & (df.device == "cpu")].dropna(subset=["evals_per_s"])
            for mth, dd in d.groupby("method"):
                ax.plot(dd.workers, dd.evals_per_s, marker="o", label=f"CPU {mth}")
            gg = df[(df.pdn == key) & (df.device == "gpu")]
            for _, r in gg.iterrows():
                if r.method == "gpu_numpy" or r.batch == 200:
                    ax.axhline(r.evals_per_s, ls="--", lw=0.8, label=f"{r.method} (B={int(r.batch)})", color=None)
            ax.set_xscale("log", base=2)
            ax.set_yscale("log")
            ax.set_title(key)
            ax.set_xlabel("CPU cores")
            ax.set_ylabel("evaluations / s")
        axs[0][0].legend(fontsize=6)
        fig.tight_layout()
        fig.savefig(os.path.join(OUT, "throughput.png"), dpi=150)
    except Exception:
        traceback.print_exc()
    print("wrote", OUT)
