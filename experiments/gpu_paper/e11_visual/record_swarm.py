"""
e11 -- record a PSO search for visualisation (GIF / MP4 made by render_swarm.py).

Runs AllCPU's own PSO (allcpu_core.run_pso: c1 = c2 = 1.5, inertia 0.9 -> 0.4, 20 % warm start, same seeds as the studies) on one PDN
with GPUAll's batched Woodbury evaluator, and records at EVERY swarm evaluation (one PSO iteration):
  capacitor count, iteration index, each particle's placement (ports, models) and cost, each particle's personal best,
  the global best, and each particle's impedance curve on a decimated frequency grid (cost curve max_o w_o |Z_oo(f)|).
Stop rule: early stopping (patience 6 counts, 0.1 %) by default, or --target T1/T2/... for a target run.
Output: out/e11_visual/<pdn>_<swarm>_run<k>_<mode>.pkl  (meta + list of frames; ~10-40 MB for PDN 1, 50x15)

  python record_swarm.py [--pdn pdn1] [--swarm 50x15] [--run 1] [--target none|T2] [--nfreq 300]
"""
import argparse
import os
import pickle
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "common"))
os.environ.setdefault("WARM_START_PCT", "20")

ap = argparse.ArgumentParser()
ap.add_argument("--pdn", default="pdn1")
ap.add_argument("--swarm", default="50x15")
ap.add_argument("--run", type=int, default=1)
ap.add_argument("--target", default="none", help="none = early stopping; or a level name such as T2")
ap.add_argument("--nfreq", type=int, default=300, help="frequency points kept per curve (log-spaced subset of the band)")
ap.add_argument("--max-caps", type=int, default=40)
args = ap.parse_args()

import numpy as np                     # noqa: E402
import torch                           # noqa: E402
import gp_common as G                  # noqa: E402
import allcpu_pdns as AP               # noqa: E402
import gpuall_eval as GE               # noqa: E402

P, I = (int(x) for x in args.swarm.split("x"))
cell = AP.Cell(args.pdn, P, I)
core = cell.core
if hasattr(core, "_mask_cache"):
    core._mask_cache.clear()
core.N_PARTICLES, core.N_ITERATIONS = P, I
core.TIME_LIMIT_S = 1e9
band = G.default_band(core.BANDS)
levels, info = cell.select_band(band)
thr = None
if args.target.lower() != "none":
    thr = float(levels[args.target])
    core.PATIENCE = 6 if args.pdn in ("pdn3", "pdn4") else None
else:
    core.PATIENCE, core.PATIENCE_TOL = 6, 1e-3
ev = GE.register(core, cell.prob)

# decimated frequency subset of the ranking band (log-spaced indices) + the bare curve on it
bidx = np.nonzero(core.band_mask(band))[0]
freq_all = np.asarray(ev.freq, float)
pick = np.unique(np.round(np.geomspace(1, len(bidx), args.nfreq)).astype(int) - 1)
fsub = bidx[pick]
fsub_t = torch.as_tensor(fsub, device=GE.DEV)
bare_curve = ev.cost_curve(ev.zoo.abs().unsqueeze(0).index_select(1, fsub_t))[0].cpu().numpy()


class RecordingPool(GE.GpuPool):
    """batched Woodbury pool that also records one frame per swarm evaluation"""

    def __init__(self, ev):
        super().__init__(ev, "woodbury_batch")
        self.frames = []
        self._stage, self._it = None, 0

    def map(self, fn, configs):
        configs = list(configs)
        out = super().map(fn, configs)                                   # exact peaks, same as the study
        k = len(configs[0])
        m = torch.tensor([[c for c, _ in cf] for cf in configs], device=GE.DEV, dtype=torch.long).reshape(len(configs), k)
        p = torch.tensor([[q for _, q in cf] for cf in configs], device=GE.DEV, dtype=torch.long).reshape(len(configs), k)
        a, bad = self.ev.obs_abs(m, p, fsub_t)
        curves = self.ev.cost_curve(a).cpu().numpy().astype(np.float32)   # (P, nfreq)
        cost = np.array([core.cost_of(r, band) for r in out])
        fr = sys._getframe(1)
        pbest = gbest = None
        while fr is not None:
            if fr.f_code.co_name == "run_pso":
                pbest = fr.f_locals.get("pbest_val")
                gbest = fr.f_locals.get("gbest")
                break
            fr = fr.f_back
        if k != self._stage:
            self._stage, self._it = k, 0
        self.frames.append(dict(n_caps=k, it=self._it, ports=p.cpu().numpy().astype(np.int16), models=m.cpu().numpy().astype(np.int32),
                                cost=cost.astype(np.float64), curves=curves,
                                pbest_before=None if pbest is None else np.array(pbest, float),
                                gbest_before=None if gbest is None else float(gbest)))
        self._it += 1
        return out


pool = RecordingPool(ev)
od = G.outdir("e11_visual")
mode = "patience" if thr is None else args.target
t0 = time.time()
rec = core.run_pso(cell.prob, "woodbury_batch", args.run, os.path.join(od, f"run_{args.pdn}_{args.swarm}_{args.run}_{mode}"),
                   os.path.join(od, "results_long.jsonl"), pool=pool, out_root=od, threshold=thr, level=mode, max_caps=args.max_caps)
meta = dict(pdn=args.pdn, swarm=args.swarm, run=args.run, mode=mode, band=band, threshold=thr, unit=info.get("unit"),
            freq=freq_all[fsub], bare=bare_curve, pads=np.asarray(cell.prob.pads), n_ports=cell.prob.N, n_obs=cell.prob.n_obs,
            best_cost=rec["best_cost"], best_n_caps=rec["best_n_caps"], placement=rec["placement"], evals=rec["n_fitness_evals"],
            wall_s=rec["total_wall_time_s"], seconds_recording=time.time() - t0)
path = os.path.join(od, f"{args.pdn}_{args.swarm}_run{args.run}_{mode}.pkl")
pickle.dump(dict(meta=meta, frames=pool.frames), open(path, "wb"), protocol=4)
print(f"wrote {path}: {len(pool.frames)} frames, best {rec['best_cost']:.6g} @ {rec['best_n_caps']} caps, {meta['seconds_recording']:.0f}s")
