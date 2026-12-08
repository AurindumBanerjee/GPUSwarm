"""
e7 -- the fused kernel inside the complete search (EMC+SIPI draft, Sec. V-D TODO): end-to-end time per evaluation and time to target.

Same GPU-resident PSO (common/gpu_pso.py, eager mode) and the same seeds for every evaluator, so the trajectories are identical
(checked: equal best cost, capacitor count and evaluation count per run) and only the evaluation cost differs:
  torch         batched Woodbury solve (PyTorch)            -- the 'GPU Woodbury' arm
  fused         fused complex-symmetric LDL^T kernel, thread variant for every k (FUSED_KSWITCH is ignored: kernel='thread')
  fused_prune   fused + in-kernel early exit against each particle's personal best (exact for the PSO)
  fused_screen  (e7b) two-pass screening: fused kernel on a frequency subset gives a lower bound; the full fused kernel runs only for
                placements whose bound is below the personal best (common/fused.py screened_cost). Its `pruned_frac` column is the
                screened fraction (placements that skipped the full-band pass). Run as
                `bench_fused_pso.py --evaluators torch,fused,fused_screen --outname e7b_fused_screen`.
Per PDN (canonical band), target levels --levels, swarms --swarms, --runs seeds. Also records the pruned fraction (evaluations whose
returned value is >= the particle's personal best) -- the quantity that explains when pruning pays off (draft Sec. V-D).
Outputs: out/e7_fused_pso/{results.jsonl, runs.csv, summary.csv, identity.csv}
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
ap.add_argument("--levels", default="all", help="comma list (T1,T2,...) or 'all'")
ap.add_argument("--runs", type=int, default=4)
ap.add_argument("--evaluators", default="torch,fused,fused_prune")
ap.add_argument("--max-caps", type=int, default=40)
ap.add_argument("--no-target", action="store_true",
                help="early-stopping mode (e10b): no target, stop after --patience capacitor counts without a --patience-tol relative gain")
ap.add_argument("--patience", type=int, default=6)
ap.add_argument("--patience-tol", type=float, default=1e-12, help="1e-3 = AllCPU's rule; 1e-12 = the original e7/e7b behaviour")
ap.add_argument("--outname", default="e7_fused_pso", help="output folder under out/ (e7b uses e7b_fused_screen)")
args = ap.parse_args()
OUT = G.outdir(args.outname)
JL = os.path.join(OUT, "results.jsonl")
G.write_jsonl(JL, {"env": G.env_info(), "args": vars(args)})


class CountingPSO(GpuPSO):
    """GpuPSO that uses the thread kernel and counts pruned evaluations."""

    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        if self.fused is not None:
            self.fused = FUSED[self.S.key]                       # one warmed-up instance per PDN: no kernel compile/load inside a timed run
            self.fused.reset_screen()                             # every run starts from the initial screening subset
        self.n_seen = 0
        self.n_pruned = torch.zeros((), dtype=torch.long, device=G.DEV)

    def _eval(self, m, p, pbest_flat):
        c = super()._eval(m, p, pbest_flat)
        if pbest_flat is not None and self.evaluator != "fused_screen":
            self.n_pruned += (c >= pbest_flat).sum()          # for fused_prune these are the early exits
            self.n_seen += c.numel()
        return c


FUSED = {}


def warm_up(S):
    """compile / load the fused kernel for every capacitor count and call both solvers once per swarm size before anything is timed"""
    from fused import Fused
    FUSED[S.key] = Fused(S, layout=1, kernel="thread")
    for k in range(1, min(args.max_caps, S.npads) + 1):
        for P in sorted({int(sw.split("x")[0]) for sw in args.swarms.split(",")}):
            m, p = G.random_placements(S, P, k, seed=k)
            FUSED[S.key].cost(m, p)
            G.torch_cost(S, m, p)
    G.sync()


rows = []
for key in args.pdns.split(","):
    S = G.Setup(key)
    warm_up(S)
    levels = sorted(S.levels) if args.levels == "all" else [l for l in args.levels.split(",") if l in S.levels]
    if args.no_target:
        levels = ["patience"]
    print(f"\n== {key} {S.band} levels {levels}", flush=True)
    for sw in args.swarms.split(","):
        P, I = (int(x) for x in sw.split("x"))
        for lv in levels:
            thr = float("-inf") if args.no_target else float(S.levels[lv])
            for ev in args.evaluators.split(","):
                for run in range(1, args.runs + 1):
                    try:
                        pso = CountingPSO(S, P=P, I=I, R=1, max_caps=args.max_caps, evaluator=ev, mode="eager", seed=12345 + run * 10000,
                                          patience=args.patience, patience_tol=args.patience_tol)
                        r = pso.run(thr)[0]
                        if ev == "fused_screen":      # screened fraction = placements that never reached the full-band pass (pass 1 bound >= pbest)
                            r.update(pso.fused.screen_stats())
                            r["pruned_frac"] = r["screened_frac"]
                        else:
                            r["pruned_frac"] = float(pso.n_pruned) / max(1, pso.n_seen)
                        r["ms_per_eval"] = 1e3 * r["batch_wall_s"] / max(1, r["n_evals"])
                    except Exception as e:
                        traceback.print_exc()
                        r = dict(error=f"{type(e).__name__}: {str(e)[:300]}")
                    r.update(pdn=key, band=S.band, level=lv, thr=thr, swarm=sw, evaluator=ev, run=run)
                    rows.append(r)
                    G.write_jsonl(JL, r)
                    print(f"  {sw:7s} {lv} {ev:12s} run {run}: " + (r.get("error") or
                          f"success={r['success']} t={r['batch_wall_s']:.2f}s ttt={r['time_to_target_s']} caps={r['caps_at_target'] or r['last_caps']} "
                          f"best={r['best_cost']:.5g} evals={r['n_evals']} {r['ms_per_eval']:.4f} ms/eval pruned={r['pruned_frac']:.0%}"), flush=True)
    del S
    FUSED.clear()
    if G.DEV.type == "cuda":
        torch.cuda.empty_cache()

import pandas as pd                    # noqa: E402
df = pd.DataFrame(rows)
df.to_csv(os.path.join(OUT, "runs.csv"), index=False)
ok = df.dropna(subset=["ms_per_eval"]) if "ms_per_eval" in df else df
if len(ok):
    s = ok.groupby(["pdn", "swarm", "level", "evaluator"]).agg(
        success=("success", "mean"), ttt_mean_s=("time_to_target_s", "mean"), wall_mean_s=("batch_wall_s", "mean"),
        evals=("n_evals", "sum"), wall_sum=("batch_wall_s", "sum"), pruned_frac=("pruned_frac", "mean"),
        caps=("caps_at_target", "mean")).reset_index()
    s["ms_per_eval"] = 1e3 * s.wall_sum / s.evals
    base = s[s.evaluator == "torch"].set_index(["pdn", "swarm", "level"])["ms_per_eval"]
    s["speedup_vs_torch"] = [base.get((a, b, c), np.nan) / m for a, b, c, m in zip(s.pdn, s.swarm, s.level, s.ms_per_eval)]
    basef = s[s.evaluator == "fused"].set_index(["pdn", "swarm", "level"])["ms_per_eval"]
    s["speedup_vs_fused"] = [basef.get((a, b, c), np.nan) / m for a, b, c, m in zip(s.pdn, s.swarm, s.level, s.ms_per_eval)]
    s.to_csv(os.path.join(OUT, "summary.csv"), index=False)
    print(s.to_string())
    ident = []
    for (pdn, sw, lv, run), g in ok.groupby(["pdn", "swarm", "level", "run"]):
        ident.append(dict(pdn=pdn, swarm=sw, level=lv, run=run,
                          identical=bool(g.n_evals.nunique() == 1 and (g.best_cost.max() - g.best_cost.min()) <= 1e-9 * g.best_cost.abs().max())))
    idf = pd.DataFrame(ident)
    idf.to_csv(os.path.join(OUT, "identity.csv"), index=False)
    print("identical trajectories:", int(idf.identical.sum()), "/", len(idf))
print("\nwrote", OUT)
