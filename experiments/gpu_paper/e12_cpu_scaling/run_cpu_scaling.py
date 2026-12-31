"""
e12 -- multi-core CPU scaling of one PSO run (LAPACK solve), W = 1, 2, 4, 8, 16, 32 cores.

Each job is one complete early-stopping PSO run (AllCPU run_pso, same seeds/swarm/band/patience as the clean CPU times).
W = 1: serial, no pool (the clean single-core reference). W > 1: each iteration's swarm is split into W contiguous
chunks and scored by W persistent worker processes, each pinned to its own physical core with BLAS = 1 thread.
Results are consumed in particle order, so the trajectory, best cost and evaluation count must match W = 1 exactly
(checked and reported as same_trajectory). Speedup = search time(W=1) / search time(W), without the plots written afterwards.

  python run_cpu_scaling.py --pdns pdn1,pdn2,pdn3,pdn4 --workers 1,2,4,8,16,32 --runs 1
  python run_cpu_scaling.py --swarm 200x40 --pdns pdn1,pdn2                       # bigger swarm, full searches
  python run_cpu_scaling.py --swarm 200x40 --pdns pdn3,pdn4 --max-caps 6          # bigger swarm, first 6 capacitor counts
Each (swarm, max-caps) setting is a "tag" (50x15, 200x40, 200x40_c6); W = 1 of the same tag is the speed-up reference.
With 200 particles the speed-up ceiling is 200 / ceil(200 / W) (28.6x on 32 cores), against 25x for 50 particles.
Resumable: (tag, pdn, run, W) already in results.jsonl is skipped (old records without a tag count as 50x15).
Outputs: out/e12_cpu_scaling/{results.jsonl, scaling.csv, speedup.png, runs/...}
"""
import argparse
import json
import multiprocessing as mp
import os
import sys
import time
import traceback

for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[v] = "1"

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "common"))

ap = argparse.ArgumentParser()
ap.add_argument("--pdns", default="pdn1,pdn2,pdn3,pdn4")
ap.add_argument("--workers", default="1,2,4,8,16,32")
ap.add_argument("--runs", type=int, default=1, help="run ids 1..runs")
ap.add_argument("--swarm", default="50x15")
ap.add_argument("--method", default="solve")
ap.add_argument("--max-caps", type=int, default=None, help="stop after this many capacitor counts (bounds the 200x40 runs on PDN 3/4)")
ap.add_argument("--cores", default="", help="comma list of logical CPUs, one per physical core (default 0..31)")
args = ap.parse_args()


def _pin(core):
    try:
        os.sched_setaffinity(0, {core})
    except Exception:
        pass


def _setup(pdn, swarm):
    import gp_common as G  # sets sys.path for AllCPU
    import allcpu_pdns as AP
    P, I = (int(x) for x in swarm.split("x"))
    cell = AP.Cell(pdn, n_particles=P, n_iters=I)
    if hasattr(cell.core, "_mask_cache"):
        cell.core._mask_cache.clear()
    # the e10 stop rule (run_patience.prep): AllCPU defaults are no patience and a 1800 s limit, which would truncate the serial runs
    cell.core.PATIENCE, cell.core.PATIENCE_TOL, cell.core.TIME_LIMIT_S = 6, 1e-3, 1e9
    band = G.default_band(cell.core.BANDS)
    cell.select_band(band)
    return G, cell, band


def _worker(conn, pdn, swarm, method, core):
    _pin(core)
    _, cell, _ = _setup(pdn, swarm)
    prob, peaks = cell.prob, cell.core.peaks_all_bands
    conn.send("ready")
    while True:
        msg = conn.recv()
        if msg is None:
            break
        conn.send([peaks(prob, c, method) for c in msg])


class ProcPool:
    """run_pso-compatible pool: map(fn, configs) ignores fn and scores configs on W pinned processes."""

    def __init__(self, W, pdn, swarm, method, cores):
        ctx = mp.get_context("spawn")
        self.conns, self.procs = [], []
        for i in range(W):
            a, b = ctx.Pipe()
            p = ctx.Process(target=_worker, args=(b, pdn, swarm, method, cores[i]), daemon=True)
            p.start()
            self.conns.append(a)
            self.procs.append(p)
        for c in self.conns:
            assert c.recv() == "ready"

    def map(self, fn, configs):
        configs = list(configs)
        W = len(self.conns)
        n = len(configs)
        cuts = [round(i * n / W) for i in range(W + 1)]
        used = []
        for i, c in enumerate(self.conns):
            if cuts[i + 1] > cuts[i]:
                c.send(configs[cuts[i]:cuts[i + 1]])
                used.append(c)
        out = []
        for c in used:
            out.extend(c.recv())
        return out

    def shutdown(self):
        for c in self.conns:
            try:
                c.send(None)
            except Exception:
                pass
        for p in self.procs:
            p.join(timeout=10)


def done(path):
    ks = set()
    if os.path.exists(path):
        for line in open(path):
            try:
                r = json.loads(line)
                if "workers" in r and "error" not in r:
                    ks.add((r.get("tag", "50x15"), r["pdn"], r["run"], r["workers"]))
            except Exception:
                pass
    return ks


if __name__ == "__main__":
    cores = [int(c) for c in args.cores.split(",")] if args.cores else list(range(32))
    Ws = [int(w) for w in args.workers.split(",")]
    G0, _, _ = _setup(args.pdns.split(",")[0], args.swarm)
    OUT = G0.outdir("e12_cpu_scaling")
    JL = os.path.join(OUT, "results.jsonl")
    if not os.path.exists(JL):
        G0.write_jsonl(JL, {"env": G0.env_info(), "args": vars(args)})
    have = done(JL)
    TAG = args.swarm + (f"_c{args.max_caps}" if args.max_caps else "")
    _pin(cores[0])
    for pdn in args.pdns.split(","):
        for run in range(1, args.runs + 1):
            for W in Ws:
                if (TAG, pdn, run, W) in have:
                    print(f"[e12] skip {TAG} {pdn} run {run} W={W}", flush=True)
                    continue
                G, cell, band = _setup(pdn, args.swarm)
                pool = None
                try:
                    if W > 1:
                        pool = ProcPool(W, pdn, args.swarm, args.method, cores)
                    rd = os.path.join(OUT, "runs", pdn, f"W{W}") if TAG == "50x15" else os.path.join(OUT, "runs", TAG, pdn, f"W{W}")
                    t0 = time.perf_counter()
                    r = cell.core.run_pso(cell.prob, args.method, run, os.path.join(rd, f"run_{run}"),
                                          os.path.join(rd, "results_long.jsonl"), pool=pool, out_root=rd, level="patience",
                                          max_caps=args.max_caps)
                    wall = time.perf_counter() - t0
                    rec = dict(tag=TAG, pdn=pdn, run=run, workers=W, method=args.method, swarm=args.swarm,
                               max_caps=args.max_caps, wall_s=wall,
                               pso_wall_s=r.get("total_wall_time_s"), best_cost=r.get("best_cost"),
                               best_n_caps=r.get("best_n_caps"), evals=r.get("n_fitness_evals"))
                except Exception as e:
                    traceback.print_exc()
                    rec = dict(tag=TAG, pdn=pdn, run=run, workers=W, error=str(e)[:300])
                finally:
                    if pool:
                        pool.shutdown()
                G.write_jsonl(JL, rec)
                print("[e12]", rec, flush=True)

    # ---- summary
    import pandas as pd
    rows = [json.loads(l) for l in open(JL)]
    df = pd.DataFrame([r for r in rows if "workers" in r and "error" not in r])
    if df.empty:
        sys.exit(0)
    if "tag" not in df:
        df["tag"] = "50x15"
    df["tag"] = df["tag"].fillna("50x15")
    base = df[df.workers == 1].set_index(["tag", "pdn", "run"])
    def ref(r, col):
        k = (r.tag, r.pdn, r.run)
        return base.loc[k, col] if k in base.index else float("nan")
    # search time only: wall_s also contains the plots run_pso writes after the search (1.3-5.7 s, found 2026-12-31)
    df["speedup"] = df.apply(lambda r: ref(r, "pso_wall_s") / r.pso_wall_s, axis=1)
    df["efficiency"] = df.speedup / df.workers
    df["same_trajectory"] = df.apply(lambda r: ref(r, "evals") == r.evals and ref(r, "best_cost") == r.best_cost, axis=1)
    P = df.tag.str.split("x").str[0].astype(int)
    df["ceiling"] = P / -(-P // df.workers)                     # particles / particles on the busiest worker
    df.sort_values(["tag", "pdn", "run", "workers"]).to_csv(os.path.join(OUT, "scaling.csv"), index=False)
    print(df.groupby(["tag", "pdn", "workers"])[["pso_wall_s", "speedup", "efficiency", "same_trajectory"]]
          .agg({"pso_wall_s": "mean", "speedup": "mean", "efficiency": "mean", "same_trajectory": "all"}).to_string())
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        Wall = sorted(df.workers.unique())
        tags = sorted(df.tag.unique())
        fig, axs = plt.subplots(1, len(tags), figsize=(4.2 * len(tags), 3.2), squeeze=False)
        for ax, tag in zip(axs[0], tags):
            dt = df[df.tag == tag]
            ax.plot(Wall, Wall, "k--", lw=0.8, label="ideal")
            c = dt.groupby("workers").ceiling.first()
            ax.plot(c.index, c.values, "k:", lw=0.8, label="particle ceiling")
            for pdn, d in dt.groupby("pdn"):
                s = d.groupby("workers").speedup.mean()
                ax.plot(s.index, s.values, marker="o", label=pdn.upper().replace("PDN", "PDN "))
            ax.set_xscale("log", base=2)
            ax.set_yscale("log", base=2)
            ax.set_xticks(Wall)
            ax.set_xticklabels([str(w) for w in Wall])
            ax.set_title(tag)
            ax.set_xlabel("CPU cores")
            ax.set_ylabel("speedup over 1 core")
            ax.legend(fontsize=7)
            ax.grid(alpha=0.3)
        fig.tight_layout()
        fig.savefig(os.path.join(OUT, "speedup.png"), dpi=200)
    except Exception:
        traceback.print_exc()
    print("wrote", OUT)
