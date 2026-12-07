"""
test_screened_cost.py -- unit check of Fused.screened_cost (e7b) against the exact fused cost.
For random placements and random personal bests pbest = exact * U(0.6, 1.4) it requires
  (1) out <= exact                                   (a lower bound)
  (2) (out < pbest) == (exact < pbest)               (the PSO's improvement test is unchanged)
  (3) out == exact where exact < pbest               (every placement that can improve is exact, bitwise)
  (4) the same on a second call (the subset has grown) and with pbest = inf (everything exact)
Run: PYTHONUTF8=1 taskset -c 0 python test_screened_cost.py [--pdns pdn1,pdn2,pdn3,pdn4] [--ks 1,4,8,16]
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "common"))
import torch                           # noqa: E402
import gp_common as G                  # noqa: E402
from fused import Fused                # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--pdns", default="pdn1,pdn2,pdn3,pdn4")
ap.add_argument("--ks", default="1,4,8,16")
ap.add_argument("--B", type=int, default=50)
args = ap.parse_args()
bad = 0
for key in args.pdns.split(","):
    S = G.Setup(key)
    F = Fused(S, layout=1, kernel="thread")
    for k in G.parse_list(args.ks):
        if k > S.npads:
            continue
        for rep in range(3):
            m, p = G.random_placements(S, args.B, k, seed=900 + 10 * k + rep)
            ex = F.cost(m, p)
            g = torch.Generator(device="cpu").manual_seed(rep)
            pb = (ex.cpu() * (0.6 + 0.8 * torch.rand(args.B, generator=g, dtype=torch.float64))).to(G.DEV)
            if rep == 2:
                pb = torch.full_like(ex, float("inf"))
            out = F.screened_cost(m, p, pb)
            c1 = bool((out <= ex).all())
            c2 = bool(((out < pb) == (ex < pb)).all())
            c3 = bool((out[ex < pb] == ex[ex < pb]).all())
            ok = c1 and c2 and c3
            bad += (not ok)
            print(f"{key} k={k:2d} rep={rep} lower_bound={c1} improve_test_same={c2} exact_where_improving={c3} "
                  f"pass2 {F.n_pass2}/{F.n_seen} subset={len(F._sub_pos)} {'OK' if ok else 'FAIL'}", flush=True)
    del S, F
    torch.cuda.empty_cache()
print("FAILURES:", bad)
sys.exit(1 if bad else 0)
