"""
gpu_pso.py -- Ideas 3 and 4: a GPU-resident PSO that runs R independent runs (seeds) of one PDN as one batched swarm.

Same algorithm family as AllCPU's PSO (capacitor count n = 1, 2, ...; one PSO per n; warm start of WARM_PCT % of the particles from the
previous count's best, with the new decap's genes random; inertia W_MAX -> W_MIN; stop at the target, on stagnation (PATIENCE counts
without improvement) or at MAX_CAPS). Differences from AllCPU, stated so results are compared on time/success, not trajectories:
  * RNG is torch (per stage: torch.manual_seed(seed + n)), not AllCPU's numpy stream;
  * the stop test is applied after the whole iteration (AllCPU stops at the first particle that meets the target);
  * duplicate pads are resolved on the GPU with the candidate order [i, i+1, i-1, i+2, ...] over the pad list.
State is (R, P, 2n): genes [models(n) | pads(n)] in [0,1].

Modes
  host    decode on the CPU and copy placements to the GPU each iteration (what a host-driven loop costs)
  eager   everything on the GPU, one host sync per iteration (the stop test)
  graph   one iteration captured as a CUDA graph per capacitor count and replayed; one sync per iteration
          (`check_every` > 1 tests the stop flag less often: fewer syncs, up to check_every-1 extra iterations)
Evaluators: 'torch' (gp_common.torch_cost), 'fused' (common/fused.py, CuPy), 'fused_prune' (fused with early exit vs pbest),
'fused_screen' (two-pass screening: fused kernel on a frequency subset, full fused kernel only where the bound is below pbest; eager only).
Optional GPU hash cache (common/gpu_hash.py) in eager mode: cache=True.
"""
import os
import time

import numpy as np
import torch

from gp_common import DEV, BIG, sync, torch_cost

W_MAX, W_MIN = 0.9, 0.4
C1 = float(os.environ.get("GPU_PSO_C1", "2.0"))     # e13: env override; default 2.0 = e7/e10b behaviour
C2 = float(os.environ.get("GPU_PSO_C2", "2.0"))
GRAPH_KMAX_TORCH = 16          # largest capacitor count whose torch-evaluator step can be captured in a CUDA graph (k = 17 fails)


class GpuPSO:
    def __init__(self, S, P=50, I=15, R=1, max_caps=40, patience=6, warm_pct=20, evaluator="torch", mode="eager",
                 seed=12345, check_every=1, cache=False, record_trace=False, patience_tol=1e-12):
        self.S, self.P, self.I, self.R = S, P, I, R
        self.max_caps = min(max_caps, S.npads)
        self.patience, self.nw = patience, int(round(P * warm_pct / 100.0))
        self.patience_tol = patience_tol          # relative gain needed to reset the stall counter (AllCPU uses 1e-3)
        self.mode, self.seed, self.check_every = mode, seed, max(1, check_every)
        self.evaluator = evaluator
        self.fused = None
        if evaluator.startswith("fused"):
            from fused import Fused
            self.fused = Fused(S, layout=1)
        self.cache = None
        if cache:
            from gpu_hash import GpuHash, placement_keys
            self.cache, self._keys = GpuHash(), placement_keys
            self.cache_hits = 0
        self.trace = [] if record_trace else None
        if mode == "graph" and (cache or record_trace):
            raise ValueError("cache / trace need host syncs: use mode='eager'")
        if mode == "graph" and evaluator == "fused_screen":
            raise ValueError("fused_screen needs host syncs (survivor count): use mode='eager'")
        npd = S.npads
        cand = np.full((npd, 2 * npd - 1), -1, np.int64)
        for i in range(npd):
            seq = [i]
            for o in range(1, npd):
                seq += [i + o, i - o]
            cand[i] = [c if 0 <= c < npd else -1 for c in seq]
        self.CAND = torch.from_numpy(cand).to(DEV)
        self.n_evals = 0

    # ------------------------------------------------------------------ decode
    def _resolve(self, idx):
        Bp, k = idx.shape
        used = torch.zeros(Bp, self.S.npads, dtype=torch.bool, device=DEV)
        out = idx.clone()
        ar = torch.arange(Bp, device=DEV)
        for i in range(k):
            c = self.CAND[out[:, i]]
            free = (c >= 0) & ~used.gather(1, c.clamp(min=0))
            first = free.to(torch.int8).argmax(1)
            new = torch.where(free.any(1), c[ar, first], out[:, i])
            out[:, i] = new
            used.scatter_(1, new.unsqueeze(1), True)
        return out

    def decode(self, x, n):
        S = self.S
        xf = x.reshape(-1, 2 * n)
        m = (xf[:, :n] * S.C).floor().long().clamp(0, S.C - 1)
        pi = (xf[:, n:] * S.npads).floor().long().clamp(0, S.npads - 1)
        return m, S.pads[self._resolve(pi)]

    def decode_host(self, x, n):
        S = self.S
        xf = x.reshape(-1, 2 * n).cpu().numpy()
        m = np.clip(np.floor(xf[:, :n] * S.C), 0, S.C - 1).astype(np.int64)
        pi = np.clip(np.floor(xf[:, n:] * S.npads), 0, S.npads - 1).astype(np.int64)
        pads = S.pads.cpu().numpy()
        for r in range(pi.shape[0]):
            used = set()
            for i in range(n):
                q = pi[r, i]
                for c in self._cand_host[q]:
                    if c >= 0 and c not in used:
                        q = c
                        break
                pi[r, i] = q
                used.add(q)
        return torch.from_numpy(m).to(DEV), torch.from_numpy(pads[pi]).to(DEV)

    # ------------------------------------------------------------------ evaluate
    def evaluate(self, m, p, pbest_flat=None):
        if self.cache is not None:
            h1, h2 = self._keys(m, p, self.S.C)
            val, found = self.cache.lookup(h1, h2)
            miss = ~found
            nm = int(miss.sum())
            self.cache_hits += m.shape[0] - nm
            if nm:
                sel = miss.nonzero(as_tuple=True)[0]
                v = self._eval(m[sel], p[sel], None)
                val[sel] = v
                self.cache.insert(h1[sel], h2[sel], v)
            return val
        return self._eval(m, p, pbest_flat)

    def _eval(self, m, p, pbest_flat):
        if self.evaluator == "torch":
            return torch_cost(self.S, m, p)
        if self.evaluator == "fused":
            return self.fused.cost(m, p)
        if self.evaluator == "fused_screen":
            return self.fused.screened_cost(m, p, pbest_flat)              # two-pass screening (e7b), host syncs: eager mode only
        return self.fused.cost(m, p, thr=pbest_flat)                       # fused_prune

    # ------------------------------------------------------------------ one iteration (capture-safe in eager/graph modes)
    def _step(self):
        n, R, P = self.n, self.R, self.P
        if self.mode == "host":
            m, p = self.decode_host(self.x, n)
        else:
            m, p = self.decode(self.x, n)
        if self.trace is not None:
            self.trace.append((m.clone(), p.clone()))
        c = self.evaluate(m, p, self.pbest_val.reshape(-1)).reshape(R, P)
        imp = c < self.pbest_val
        self.pbest_val.copy_(torch.where(imp, c, self.pbest_val))
        self.pbest.copy_(torch.where(imp.unsqueeze(-1), self.x, self.pbest))
        mv, mi = c.min(dim=1)
        better = mv < self.gbest
        self.gbest.copy_(torch.where(better, mv, self.gbest))
        cand = self.x[torch.arange(R, device=DEV), mi]
        self.gpos.copy_(torch.where(better.unsqueeze(-1), cand, self.gpos))
        w = W_MAX - (W_MAX - W_MIN) * (self.it / self.I)
        r1 = torch.rand(self.x.shape, device=DEV, dtype=torch.float64)
        r2 = torch.rand(self.x.shape, device=DEV, dtype=torch.float64)
        v = w * self.v + C1 * r1 * (self.pbest - self.x) + C2 * r2 * (self.gpos.unsqueeze(1) - self.x)
        self.v.copy_(v)
        self.x.copy_((self.x + v).clamp(0.0, 1.0))
        self.it += 1

    def _init_stage(self, n, prev):
        R, P = self.R, self.P
        torch.manual_seed(self.seed + n)
        x = torch.rand(R, P, 2 * n, device=DEV, dtype=torch.float64)
        if prev is not None and self.nw > 0:
            nw = min(self.nw, P)
            x[:, :nw, :n - 1] = prev[:, None, :n - 1]
            x[:, :nw, n:2 * n - 1] = prev[:, None, n - 1:]
        self.n = n
        self.x = x
        self.v = torch.zeros_like(x)
        self.pbest = x.clone()
        self.pbest_val = torch.full((R, P), np.inf, dtype=torch.float64, device=DEV)
        self.gbest = torch.full((R,), np.inf, dtype=torch.float64, device=DEV)
        self.gpos = x[:, 0].clone()
        self.it = torch.zeros((), dtype=torch.float64, device=DEV)

    def _capture(self):
        """capture one _step as a CUDA graph; the warm-up steps run on copies of the state, which is then restored."""
        names = ("x", "v", "pbest", "pbest_val", "gbest", "gpos", "it")
        saved = {k: getattr(self, k).clone() for k in names}
        rng = torch.cuda.get_rng_state()
        st = torch.cuda.Stream()
        st.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(st):
            for _ in range(2):
                self._step()
        torch.cuda.current_stream().wait_stream(st)
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            self._step()
        for k in names:
            getattr(self, k).copy_(saved[k])
        torch.cuda.set_rng_state(rng)
        return g

    # ------------------------------------------------------------------ full search
    def run(self, thr):
        """thr: float threshold (cost units), same for all R runs. Returns list of R records."""
        R = self.R
        thr_t = torch.full((R,), float(thr), dtype=torch.float64, device=DEV)
        if self.mode == "host":
            self._cand_host = self.CAND.cpu().numpy()
        sync()
        t0 = time.perf_counter()
        hit_time = [None] * R
        hit_caps = [None] * R
        best = torch.full((R,), np.inf, dtype=torch.float64, device=DEV)
        stall = np.zeros(R, int)
        active = np.ones(R, bool)
        prev = None
        evals = np.zeros(R, np.int64)
        graph_ok = None
        n = 0
        for n in range(1, self.max_caps + 1):
            self._init_stage(n, prev)
            g = None
            if self.mode == "graph" and self.evaluator == "torch" and n > GRAPH_KMAX_TORCH:
                # torch.linalg.solve_ex is not capturable above k = 16 (measured on the A5000, torch 2.6): run this stage eagerly.
                graph_ok = f"eager for k>{GRAPH_KMAX_TORCH} (torch solve not capturable)"
            elif self.mode == "graph":
                try:
                    g = self._capture()
                    graph_ok = True if graph_ok is None else graph_ok
                except Exception as e:                                  # pragma: no cover
                    graph_ok = f"capture failed: {type(e).__name__}: {str(e)[:200]}"
                    self.mode = "eager"
            for it in range(self.I):
                if g is not None:
                    g.replay()
                else:
                    self._step()
                evals[active] += self.P
                if (it + 1) % self.check_every == 0 or it == self.I - 1:
                    done = (self.gbest <= thr_t).cpu().numpy()
                    now = time.perf_counter() - t0
                    for r in np.nonzero(done & active)[0]:
                        hit_time[r], hit_caps[r] = now, n
                        active[r] = False
                    if not active.any():
                        break
            prev = self.gpos.clone()
            gb = self.gbest.clone()
            impr = (gb < best * (1 - self.patience_tol)).cpu().numpy()
            best = torch.minimum(best, gb)
            stall = np.where(impr, 0, stall + 1)
            active &= stall < self.patience
            if not active.any():
                break
        sync()
        total = time.perf_counter() - t0
        bst = best.cpu().numpy()
        recs = []
        for r in range(R):
            recs.append(dict(run=r, success=hit_time[r] is not None, time_to_target_s=hit_time[r], caps_at_target=hit_caps[r],
                             best_cost=float(bst[r]), n_evals=int(evals[r]), stagnated=bool(hit_time[r] is None and stall[r] >= self.patience),
                             last_caps=n, batch_wall_s=total, graph=graph_ok))
        return recs
