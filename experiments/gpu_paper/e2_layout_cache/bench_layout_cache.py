"""
e2 -- Idea 2: GPU-friendly data layout and a GPU hash-table cache.

Part A, layout (per PDN, k in --ks, B placements):
  gather_FNN   time to gather the Woodbury operands from Z0 stored (F,N,N)      (what torch_cost does)
  gather_NNF   same gather from a frequency-major copy (N,N,F) followed by the permute torch needs
  fused_L0/L1  the fused kernel on both layouts (needs CuPy) -- reads dominate at small k, so this isolates coalescing
Part B, cache (per PDN): record the placements a real GPU-resident PSO evaluates (trace of --trace-iters iterations from
  GpuPSO, eager mode), then replay the trace through
  dict_cache   GPUAll's scheme: copy placements to the host, build sorted tuples, Python dict lookups/inserts
  gpu_hash     common/gpu_hash.py: hash on the GPU, vectorised probe/insert
  and report hit rate (must be identical), ms per iteration for the cache logic alone, and false-hit check (values agree).
Outputs: out/e2_layout_cache/{layout.csv, cache.csv, results.jsonl}
"""
import argparse
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "common"))
import numpy as np                     # noqa: E402
import torch                           # noqa: E402
import gp_common as G                  # noqa: E402
from gpu_hash import GpuHash, placement_keys   # noqa: E402
from gpu_pso import GpuPSO             # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--pdns", default="pdn1,pdn2,pdn3,pdn4")
ap.add_argument("--ks", default="2,8,16,32")
ap.add_argument("--B", type=int, default=200)
ap.add_argument("--reps", type=int, default=10)
ap.add_argument("--swarm", default="100x40")
ap.add_argument("--trace-caps", type=int, default=12, help="capacitor counts recorded for the cache trace")
args = ap.parse_args()
OUT = G.outdir("e2_layout_cache")
JL = os.path.join(OUT, "results.jsonl")
G.write_jsonl(JL, {"env": G.env_info(), "args": vars(args)})

try:
    from fused import Fused, HAVE_CUPY
except Exception:
    HAVE_CUPY = False

lay_rows, cache_rows = [], []
for key in args.pdns.split(","):
    S = G.Setup(key)
    print(f"\n== {key}: {S.describe()}", flush=True)
    Z_fnn = S.Z0
    Z_nnf = S.Z0.permute(1, 2, 0).contiguous()
    fidx = S.fidx
    kers = {L: Fused(S, layout=L, kernel="thread") for L in (0, 1)} if HAVE_CUPY else {}
    # ---------------- Part A
    for k in G.parse_list(args.ks):
        if k > S.npads:
            continue
        Bk = min(args.B, max(8, int(2.5e9 // (S.nf * k * k * 16))))      # cap one gathered tensor at ~2.5 GB (k = 32 on PDN 3 ran out of memory at B = 200)
        m, p = G.random_placements(S, Bk, k, seed=7 + k)

        def g_fnn():
            Zf = Z_fnn.index_select(0, fidx)
            return Zf[:, p.unsqueeze(2), p.unsqueeze(1)].permute(1, 0, 2, 3).contiguous()

        def g_nnf():
            Zs = Z_nnf.index_select(2, fidx)
            return Zs[p.unsqueeze(2), p.unsqueeze(1)].permute(0, 3, 1, 2).contiguous()

        assert torch.equal(g_fnn(), g_nnf())
        rec = dict(pdn=key, k=k, B=Bk, nf=S.nf, gather_FNN_ms=G.gpu_time(g_fnn, args.reps), gather_NNF_ms=G.gpu_time(g_nnf, args.reps),
                   bytes_gathered=Bk * S.nf * k * k * 16)
        for L, K in kers.items():
            rec[f"fused_L{L}_ms"] = G.gpu_time(lambda K=K: K.cost(m, p), args.reps)
        lay_rows.append(rec)
        G.write_jsonl(JL, dict(part="layout", **rec))
        print("  layout", {a: (round(b, 3) if isinstance(b, float) else b) for a, b in rec.items()}, flush=True)
    # ---------------- Part B
    P, I = (int(x) for x in args.swarm.split("x"))
    pso = GpuPSO(S, P=P, I=I, R=1, max_caps=args.trace_caps, patience=10 ** 6, mode="eager", record_trace=True)
    pso.run(thr=-1.0)                                     # unreachable target: records every capacitor count up to trace-caps
    trace = pso.trace
    vals = [G.torch_cost(S, m, p) for m, p in trace]     # exact values, so the caches can be checked
    G.sync()
    # dict cache (GPUAll scheme)
    d, hits_d = {}, 0
    t0 = time.perf_counter()
    for (m, p), v in zip(trace, vals):
        mm, pp = m.cpu().numpy(), p.cpu().numpy()
        vv = v.cpu().numpy()
        for i in range(mm.shape[0]):
            kk = tuple(sorted(zip(pp[i].tolist(), mm[i].tolist())))
            if kk in d:
                hits_d += 1
            else:
                d[kk] = vv[i]
    t_dict = time.perf_counter() - t0
    # GPU hash
    H = GpuHash(cap_log2=22)
    hits_h, bad = 0, 0
    G.sync()
    t0 = time.perf_counter()
    for (m, p), v in zip(trace, vals):
        h1, h2 = placement_keys(m, p, S.C)
        got, found = H.lookup(h1, h2)
        hits_h += int(found.sum())
        bad += int(((got - v).abs() > 1e-12 * v.abs()).logical_and(found).sum())
        miss = ~found
        if bool(miss.any()):
            hits_h += int(miss.sum()) - int(torch.unique(h1[miss]).numel())     # repeats inside the batch count as hits (as in the dict)
            H.insert(h1[miss], h2[miss], v[miss])
    G.sync()
    t_hash = time.perf_counter() - t0
    n_eval = sum(m.shape[0] for m, _ in trace)
    rec = dict(pdn=key, swarm=args.swarm, iters=len(trace), evals=n_eval, hits_dict=hits_d, hits_gpu=hits_h,
               hit_rate=hits_d / n_eval, dict_ms_per_iter=1e3 * t_dict / len(trace), gpu_ms_per_iter=1e3 * t_hash / len(trace),
               gpu_value_mismatch=bad, gpu_dropped=H.dropped, gpu_load=H.load(),
               eval_ms_per_iter=G.gpu_time(lambda: G.torch_cost(S, *trace[len(trace) // 2]), 5))
    cache_rows.append(rec)
    G.write_jsonl(JL, dict(part="cache", **rec))
    print("  cache", rec, flush=True)
    del S, kers, pso, trace, vals
    if G.DEV.type == "cuda":
        torch.cuda.empty_cache()

import pandas as pd                    # noqa: E402
pd.DataFrame(lay_rows).to_csv(os.path.join(OUT, "layout.csv"), index=False)
pd.DataFrame(cache_rows).to_csv(os.path.join(OUT, "cache.csv"), index=False)
print("\nwrote", OUT)
