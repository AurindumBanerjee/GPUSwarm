"""
gp_common.py -- shared setup for the GPU-paper experiments (experiments/gpu_paper/e1..e5).

Setup(key, band) loads one PDN through AllCPU's registry (AllCPU/common/allcpu_pdns.py) and GPUAll's GpuEval, then caches on the GPU
everything a kernel needs, so the experiments never touch AllCPU's module-level globals again (several PDNs can live in one process):

    Z0 (F,N,N)   bare impedance, complex128          DINV (C,F)  1/admittance of every library part
    fidx (nf,)   frequency indices of the ranking band
    w (n_obs,)   objective weights (MPHY ratio objective: 1/floor per rail; others: ones)
    pads (np,)   pad ports (decap sites); observation ports are 0..n_obs-1
    levels       {T1: thr, ...} thresholds in cost units for this band

Setup("synthetic", N=.., F=.., n_obs=.., C=..) builds a random reciprocal PDN with the same shapes, for smoke tests and for grids
that do not exist in the data (roofline / cost-model sweeps).

Cost of a placement (models m (B,k), ports p (B,k)) = max over ranking-band frequencies of max_o w_o |Z_oo(f)|  (AllCPU's cost_of).
"""
import os
import sys
import json
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
GP = os.path.dirname(HERE)                                       # experiments/gpu_paper
ROOT = os.environ.get("GPUSWARM_ROOT", os.path.dirname(os.path.dirname(GP)))
for sub in (("AllCPU", "common"), ("GPUAll",)):
    p = os.path.join(ROOT, *sub)
    if p not in sys.path:
        sys.path.insert(0, p)
os.environ.setdefault("ALLCPU_TARGETS", os.path.join(ROOT, "GPUAll", "targets_gpuall.json"))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
CD = torch.complex128
OUT = os.environ.get("GP_OUT", os.path.join(GP, "out"))
PDNS = ["pdn1", "pdn2", "pdn3", "pdn4"]
BIG = 1e200


def sync():
    if DEV.type == "cuda":
        torch.cuda.synchronize()


def default_band(bands):
    for b in ("B5G", "B3G", "BFULL"):
        if b in bands:
            return b
    return list(bands)[-1]


class Setup:
    def __init__(self, key, band=None, **syn):
        self.key = key
        if key == "synthetic":
            self._synthetic(**syn)
            return
        import allcpu_pdns as AP
        import gpuall_eval as GE
        cell = AP.Cell(key)
        core = cell.core
        self.band = band or default_band(core.BANDS)
        self.levels, self.info = cell.select_band(self.band)
        ev = GE.register(core, cell.prob)
        self.prob = cell.prob
        self.N, self.F, self.n_obs, self.C = ev.N, ev.F, ev.n_obs, ev.C
        self.Z0, self.DINV = ev.Z0, ev.DINV
        self.fidx = torch.from_numpy(np.nonzero(core.band_mask(self.band))[0]).to(DEV)
        w = ev.weights()
        self.w = torch.ones(self.n_obs, dtype=torch.float64, device=DEV) if w is None else w.to(torch.float64)
        self.pads = torch.as_tensor(np.asarray(cell.prob.pads), device=DEV, dtype=torch.long)
        self.core = core
        self._finish()

    def _synthetic(self, N=79, F=1500, n_obs=1, C=2000, nf=None, seed=0):
        g = np.random.default_rng(seed)
        self.band, self.info = "SYN", {}
        self.N, self.F, self.n_obs, self.C = N, F, n_obs, C
        f = np.logspace(2, 9.7, F)
        s = 2j * np.pi * f
        # reciprocal lossy RLC-ish network: symmetric Y = G + sC + 1/(sL) on a random sparse graph, made diagonally dominant
        A = g.random((N, N)) * (g.random((N, N)) < 0.15)
        A = np.triu(A, 1)
        A = A + A.T
        Gm = np.diag(A.sum(1) + 0.1) - A
        Y = (Gm[None] * 1.0 + s[:, None, None] * 1e-9 * (np.eye(N) + 0.1 * A)[None]
             + (1.0 / (s[:, None, None] * 1e-9)) * (np.diag(A.sum(1) + 1) - A)[None] * 1e-3)
        self.Z0 = torch.linalg.inv(torch.from_numpy(Y).to(DEV, CD))
        R = 10 ** g.uniform(-3, -1, C)
        L = 10 ** g.uniform(-10, -9, C)
        Cc = 10 ** g.uniform(-9, -4, C)
        zc = R[:, None] + s[None] * L[:, None] + 1.0 / (s[None] * Cc[:, None])
        self.DINV = torch.from_numpy(zc).to(DEV, CD)                     # 1/d = Z_cap
        nf = nf or F
        self.fidx = torch.arange(F - nf, F, device=DEV)
        self.w = torch.ones(n_obs, dtype=torch.float64, device=DEV)
        self.pads = torch.arange(n_obs, N, device=DEV)
        self.levels = {}
        self.prob = None
        self._finish()

    def _finish(self):
        self.nf = int(self.fidx.numel())
        self.npads = int(self.pads.numel())
        self.zoo = torch.diagonal(self.Z0[:, :self.n_obs, :self.n_obs], dim1=1, dim2=2)
        self.bare = float((self.zoo.abs()[self.fidx] * self.w).amax())
        sync()

    def describe(self):
        return dict(pdn=self.key, band=self.band, N=self.N, F=self.F, nf=self.nf, n_obs=self.n_obs, C=self.C, pads=self.npads,
                    bare=self.bare, levels={k: float(v) for k, v in self.levels.items()})


# ------------------------------------------------------------------ reference evaluator (exact batched Woodbury, torch)
MAX_ELEMS = float(os.environ.get("GP_MAX_ELEMS", "4e7"))


def torch_cost(S, m, p, fidx=None):
    """exact cost (B,) of placements m,p (B,k) -- multi-port Woodbury with torch.linalg.solve_ex, chunked."""
    fidx = S.fidx if fidx is None else fidx
    B, k = p.shape
    no = S.n_obs
    Z0f = S.Z0.index_select(0, fidx)
    if k == 0:
        return (S.zoo.index_select(0, fidx).abs() * S.w).amax().expand(B).clone()
    Dv = S.DINV.index_select(1, fidx)
    zoo = S.zoo.index_select(0, fidx)
    Fp = Z0f.shape[0]
    ch = max(1, int(MAX_ELEMS // max(1, Fp * k * max(k, no))))
    out = []
    for s in range(0, B, ch):
        pp, mm = p[s:s + ch], m[s:s + ch]
        M = Z0f[:, pp.unsqueeze(2), pp.unsqueeze(1)].permute(1, 0, 2, 3) + torch.diag_embed(Dv[mm].transpose(1, 2))
        R = Z0f[:, pp, :no].permute(1, 0, 2, 3)
        L = Z0f[:, :no, pp].permute(2, 0, 1, 3)
        X, info = torch.linalg.solve_ex(M, R)
        val = zoo.unsqueeze(0) - (L * X.transpose(-1, -2)).sum(-1)
        c = (val.abs() * S.w).amax(-1).amax(-1)
        bad = (info != 0).any(dim=1) | ~torch.isfinite(c)
        out.append(torch.where(bad, torch.full_like(c, BIG), c))
    return torch.cat(out)


def random_placements(S, B, k, seed=0):
    """B placements of k decaps on distinct pads; models uniform over the library."""
    g = np.random.default_rng(seed)
    k = min(k, S.npads)
    pads = S.pads.cpu().numpy()
    P = np.stack([g.choice(pads, k, replace=False) for _ in range(B)]) if k else np.zeros((B, 0), np.int64)
    M = g.integers(0, S.C, (B, k))
    return torch.from_numpy(M).to(DEV), torch.from_numpy(P.astype(np.int64)).to(DEV)


# ------------------------------------------------------------------ timing / output
def gpu_time(fn, reps=10, warm=2):
    """median milliseconds of fn() (CUDA events on GPU, perf_counter on CPU)."""
    for _ in range(warm):
        fn()
    sync()
    ts = []
    for _ in range(reps):
        if DEV.type == "cuda":
            a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            a.record()
            fn()
            b.record()
            b.synchronize()
            ts.append(a.elapsed_time(b))
        else:
            t = time.perf_counter()
            fn()
            ts.append(1e3 * (time.perf_counter() - t))
    return float(np.median(ts))


def outdir(name):
    d = os.path.join(OUT, name)
    os.makedirs(d, exist_ok=True)
    return d


def write_jsonl(path, rec):
    with open(path, "a") as f:
        f.write(json.dumps(rec, default=float) + "\n")


def env_info():
    d = dict(torch=torch.__version__, device=str(DEV), time=time.strftime("%Y-%m-%d %H:%M:%S"))
    if DEV.type == "cuda":
        d["gpu"] = torch.cuda.get_device_name(0)
    for mod in ("cupy", "triton"):
        try:
            d[mod] = __import__(mod).__version__
        except Exception:
            d[mod] = None
    return d


def parse_list(s, typ=int):
    return [typ(x) for x in str(s).split(",") if str(x).strip()]
