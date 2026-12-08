"""Find where a GPU e10 run and the CPU-solve run of the same seed first take a different PSO decision.

  --phase gpu    rerun the seed with GPUAll `woodbury_batch` up to --max-caps and record every placement and cost
  --phase cpu    evaluate the same placements with CPU solve (--jobs processes), replay the PSO comparisons with both cost sets,
                 report the first comparison with a different outcome
Until that comparison both searches visit the same particles, so the recorded placements are the CPU run's too.
Outputs in out/e10_trace/: <pdn>_run<k>_gpu.pkl, <pdn>_run<k>.json
"""
import argparse
import json
import multiprocessing as mp
import os
import pickle
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "common"))
os.environ.setdefault("WARM_START_PCT", "20")
import numpy as np                     # noqa: E402
import gp_common as G                  # noqa: E402
import allcpu_pdns as AP               # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--phase", choices=["gpu", "cpu"], required=True)
ap.add_argument("--pdn", default="pdn4")
ap.add_argument("--run", type=int, default=3)
ap.add_argument("--max-caps", type=int, default=26)
ap.add_argument("--jobs", type=int, default=28)
args = ap.parse_args()

OUT = G.outdir("e10_trace")
PKL = os.path.join(OUT, f"{args.pdn}_run{args.run}_gpu.pkl")

cell = AP.Cell(args.pdn, 50, 15)                       # same set-up as e10_patience/run_patience.py prep()
core = cell.core
if hasattr(core, "_mask_cache"):
    core._mask_cache.clear()
core.N_PARTICLES, core.N_ITERATIONS = 50, 15
core.PATIENCE, core.PATIENCE_TOL, core.TIME_LIMIT_S = 6, 1e-3, 1e9
cell.select_band(G.default_band(core.BANDS))


def gpu_phase():
    import gpuall_eval as GE

    class Recorder(GE.GpuPool):
        batches = []

        def map(self, fn, configs):
            out = list(super().map(fn, configs))
            self.batches.append(([list(c) for c in configs], [float(core.cost_of(pk, core.RANK_BAND)) for pk in out]))
            return out

    ev = GE.register(core, cell.prob)
    od = os.path.join(OUT, f"{args.pdn}_run{args.run}")
    os.makedirs(od, exist_ok=True)
    core.run_pso(cell.prob, "woodbury_batch", args.run, od, os.path.join(od, "results_long.jsonl"),
                 pool=Recorder(ev, "woodbury_batch"), out_root=od, threshold=None, level="trace", max_caps=args.max_caps)
    with open(PKL, "wb") as fh:
        pickle.dump(Recorder.batches, fh)
    print(f"recorded {len(Recorder.batches)} iterations")


def cpu_cost(cfg):
    return float(core.cost_of(core.peaks_all_bands(cell.prob, list(cfg), "solve"), core.RANK_BAND))


def cpu_phase():
    with open(PKL, "rb") as fh:
        batches = pickle.load(fh)
    uniq = sorted({tuple(c) for cfgs, _ in batches for c in cfgs})          # ordered tuples: no assumption about permutations
    core.library()                                                          # load before forking
    with mp.get_context("fork").Pool(args.jobs) as pool:
        cost = dict(zip(uniq, pool.map(cpu_cost, uniq, chunksize=4)))
    rel = lambda a, b: abs(a - b) / abs(b)
    G_, C_ = {}, {}                                                         # state per evaluator: pbest, gbest and their placements
    stage, it, first, worst, cpu_curve, gpu_curve = None, 0, None, 0.0, {}, {}
    for cfgs, gvals in batches:
        n = len(cfgs[0])
        if n != stage:
            stage, it = n, 0
            for S in (G_, C_):
                S.update(pbest=[(np.inf, None)] * len(cfgs), gbest=(np.inf, None))
        for i, (c, gv) in enumerate(zip(cfgs, gvals)):
            cv = cost[tuple(c)]
            worst = max(worst, rel(gv, cv))
            for what in ("pbest", "gbest"):
                g0 = G_[what][i] if what == "pbest" else G_[what]
                c0 = C_[what][i] if what == "pbest" else C_[what]
                gdec, cdec = gv < g0[0], cv < c0[0]
                if gdec != cdec and first is None:
                    inc = c0[1]
                    first = dict(n_caps=n, iteration=it + 1, particle=i, comparison=what,
                                 cpu_takes_new=bool(cdec), gpu_takes_new=bool(gdec),
                                 cpu_new=cv, cpu_incumbent=c0[0], cpu_signed_rel=(cv - c0[0]) / c0[0],
                                 gpu_new=gv, gpu_incumbent=g0[0], gpu_signed_rel=(gv - g0[0]) / g0[0],
                                 same_ordered_placement=list(c) == list(inc or []),
                                 same_placement_set=sorted(c) == sorted(inc or []),
                                 new_cpu_vs_gpu_rel=rel(gv, cv), incumbent_cpu_vs_gpu_rel=rel(g0[0], c0[0]))
                if gdec:
                    if what == "pbest":
                        G_[what][i] = (gv, c)
                    else:
                        G_[what] = (gv, c)
                if cdec:
                    if what == "pbest":
                        C_[what][i] = (cv, c)
                    else:
                        C_[what] = (cv, c)
        if first is not None:
            break
        gpu_curve[n], cpu_curve[n] = G_["gbest"][0], C_["gbest"][0]
        it += 1
    # check of the replay itself: the CPU stage bests must equal the stored CPU run's curve for the counts finished before the split
    stored = {}
    with open(os.path.join(G.OUT, "e10_patience", "cpu_solve", "50x15", args.pdn, "results_long.jsonl")) as fh:
        for line in fh:
            r = json.loads(line)
            if int(r["run_id"]) == args.run:
                stored = dict(zip(r["curve_caps"], r["curve_peak_ohm"]))
    done = [n for n in cpu_curve if first is None or n < first["n_caps"]]
    res = dict(pdn=args.pdn, run=args.run, unique_placements=len(uniq), first_difference=first,
               max_cpu_vs_gpu_rel_up_to_split=worst, counts_checked_against_cpu_run=len(done),
               max_rel_replay_vs_stored_cpu_curve=max((rel(cpu_curve[n], stored[n]) for n in done), default=None))
    with open(os.path.join(OUT, f"{args.pdn}_run{args.run}.json"), "w") as fh:
        json.dump(res, fh, indent=1)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    gpu_phase() if args.phase == "gpu" else cpu_phase()
