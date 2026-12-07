"""
fused.py -- Idea 1 (+ the layout half of Idea 2): one fused CUDA kernel per batch of placements, via CuPy RawModule.

Thread (t, b) = (ranking-band frequency t, placement b). Each thread, entirely in registers / local memory:
  1. gathers the k x k Woodbury core  M = Z0[f][P,P] + diag(1/d_P(f))      (complex symmetric: Z0 is reciprocal)
  2. factors M = L D L^T, unpivoted, complex-symmetric (transpose, not conjugate) -- half the work of LU, no pivot search
  3. for each observation port o: y = L^-1 Z0[f][P,o],  Z_oo = Z0_oo - sum_i y_i^2 / D_i
  4. cost(f) = max_o w_o |Z_oo|  and  atomicMax into the placement's peak (positive doubles order like their bit patterns)
Early exit (warp-level pruning): a thread first reads its placement's running peak; if it already reaches thr[b] (the particle's personal
best), the exact value can no longer matter to the PSO, so the thread returns. The stored peak is then a value >= thr (a lower bound
of the true peak), which is exactly the contract of GPUAll's `fast` arm. With thr = +inf the kernel is exact.

Large k (added 2026-12-03): the per-thread kernel keeps k(k+1)/2 complex entries per thread (13 KB at k=40) and spills to local
memory. fused_peak_warp gives each (frequency, placement) to one warp with the matrix in shared memory; the lanes share the assembly,
each column's trailing update, the scaling and the forward substitution. kernel='auto' switches at FUSED_KSWITCH (default 1000, i.e. the thread kernel at every k; e1: the warp kernel is never faster, so it is opt-in).

K (decaps) is a compile-time constant: one module per k, cached. Layout 0 = Z0 as stored (F,N,N); layout 1 = frequency-major (N,N,F),
where neighbouring threads (neighbouring frequencies) read neighbouring addresses (coalesced) -- Idea 2's layout comparison.

Unpivoted LDL^T can be unstable in principle; e1 measures the deviation from the pivoted torch solve on every PDN.
"""
import os

import numpy as np
import torch

from gp_common import DEV, BIG

try:
    import cupy as cp
    HAVE_CUPY = True
except Exception:                                    # pragma: no cover
    cp = None
    HAVE_CUPY = False

SRC = r'''
__device__ __forceinline__ double2 cmul(double2 a, double2 b){ return make_double2(a.x*b.x - a.y*b.y, a.x*b.y + a.y*b.x); }
__device__ __forceinline__ double2 cadd(double2 a, double2 b){ return make_double2(a.x + b.x, a.y + b.y); }
__device__ __forceinline__ double2 csub(double2 a, double2 b){ return make_double2(a.x - b.x, a.y - b.y); }
__device__ __forceinline__ double2 cdiv(double2 a, double2 b){ double d = b.x*b.x + b.y*b.y;
    return make_double2((a.x*b.x + a.y*b.y)/d, (a.y*b.x - a.x*b.y)/d); }
#define IDX(i,j) ((i)*((i)+1)/2 + (j))

__device__ __forceinline__ double2 zat(const double2* __restrict__ Z, int layout, int N, int F, int f, int i, int j){
    return layout == 0 ? Z[((long long)f*N + i)*N + j] : Z[((long long)i*N + j)*F + f];
}

extern "C" __global__ void fused_peak(const double2* __restrict__ Z, const int layout, const int N, const int F,
                                      const double2* __restrict__ DINV,
                                      const long long* __restrict__ models, const long long* __restrict__ ports, const int B,
                                      const long long* __restrict__ fidx, const int nf,
                                      const double* __restrict__ w, const int no,
                                      const double* __restrict__ thr, unsigned long long* pk, const int early,
                                      double* curve, const int wc)
{
    const int t = blockIdx.x*blockDim.x + threadIdx.x;
    const int b = blockIdx.y;
    if (t >= nf || b >= B) return;
    if (early) {
        double cur = __longlong_as_double(((volatile long long*)pk)[b]);
        if (cur >= thr[b]) return;
    }
    const int f = (int)fidx[t];
    int P[K];
    double2 A[K*(K+1)/2];
    for (int i = 0; i < K; i++) P[i] = (int)ports[(long long)b*K + i];
    for (int i = 0; i < K; i++) {
        for (int j = 0; j <= i; j++) A[IDX(i,j)] = zat(Z, layout, N, F, f, P[i], P[j]);
        A[IDX(i,i)] = cadd(A[IDX(i,i)], DINV[models[(long long)b*K + i]*(long long)F + f]);
    }
    bool bad = false;
    for (int j = 0; j < K; j++) {                       // right-looking LDL^T, column j
        double2 d = A[IDX(j,j)];
        if (!(d.x*d.x + d.y*d.y > 1e-300)) { bad = true; break; }
        for (int i = j+1; i < K; i++) {
            double2 lij = cdiv(A[IDX(i,j)], d);
            for (int m = j+1; m <= i; m++) A[IDX(i,m)] = csub(A[IDX(i,m)], cmul(lij, A[IDX(m,j)]));
        }
        for (int i = j+1; i < K; i++) A[IDX(i,j)] = cdiv(A[IDX(i,j)], d);
    }
    double c = 0.0;
    if (!bad) {
        double2 y[K];
        for (int o = 0; o < no; o++) {
            double2 s = make_double2(0.0, 0.0);
            for (int i = 0; i < K; i++) {
                double2 v = zat(Z, layout, N, F, f, P[i], o);
                for (int m = 0; m < i; m++) v = csub(v, cmul(A[IDX(i,m)], y[m]));
                y[i] = v;
                s = cadd(s, cdiv(cmul(v, v), A[IDX(i,i)]));
            }
            double2 val = csub(zat(Z, layout, N, F, f, o, o), s);
            double a = w[o]*sqrt(val.x*val.x + val.y*val.y);
            if (!(a == a) || a > 1e199) { c = 1e200; break; }
            c = fmax(c, a);
        }
    } else c = 1e200;
    if (wc) curve[(long long)b*nf + t] = c;             // optional per-frequency cost (argmax frequency for the screening subset)
    atomicMax(pk + b, (unsigned long long)__double_as_longlong(c));
}

// ---------------------------------------------------------------- large k: one WARP per (frequency, placement), matrix in shared memory
// The packed k(k+1)/2 matrix and the forward-substitution vector live in shared memory (no register spill); the 32 lanes split
// the assembly, every trailing update of column j, the column scaling and the forward-substitution updates. WPB warps per block.
extern "C" __global__ void fused_peak_warp(const double2* __restrict__ Z, const int layout, const int N, const int F,
                                      const double2* __restrict__ DINV,
                                      const long long* __restrict__ models, const long long* __restrict__ ports, const int B,
                                      const long long* __restrict__ fidx, const int nf,
                                      const double* __restrict__ w, const int no,
                                      const double* __restrict__ thr, unsigned long long* pk, const int early,
                                      double* curve, const int wc)
{
    extern __shared__ double2 sh[];
    const int lane = threadIdx.x, wib = threadIdx.y;
    const int t = blockIdx.x*blockDim.y + wib;
    const int b = blockIdx.y;
    if (t >= nf || b >= B) return;                     // whole warp leaves together (t is per warp)
    if (early) {                                       // lane 0 reads, the decision is broadcast: the warp exits as one
        int stop = 0;
        if (lane == 0) stop = __longlong_as_double(((volatile long long*)pk)[b]) >= thr[b];
        if (__shfl_sync(0xffffffffu, stop, 0)) return;
    }
    const int KK = K*(K+1)/2;
    double2* A = sh + wib*(KK + K);
    double2* y = A + KK;
    __shared__ int Psh[WPB][K];
    int* P = Psh[wib];
    const int f = (int)fidx[t];
    for (int i = lane; i < K; i += 32) P[i] = (int)ports[(long long)b*K + i];
    __syncwarp();
    for (int e = lane; e < KK; e += 32) {
        int i = (int)((sqrt(8.0*e + 1.0) - 1.0)/2.0);
        while (i*(i+1)/2 > e) i--;
        while ((i+1)*(i+2)/2 <= e) i++;
        int j = e - i*(i+1)/2;
        double2 v = zat(Z, layout, N, F, f, P[i], P[j]);
        if (i == j) v = cadd(v, DINV[models[(long long)b*K + i]*(long long)F + f]);
        A[e] = v;
    }
    __syncwarp();
    bool bad = false;
    for (int j = 0; j < K; j++) {
        double2 d = A[IDX(j,j)];
        if (!(d.x*d.x + d.y*d.y > 1e-300)) { bad = true; break; }
        // trailing entries (i, m), j < m <= i < K, flattened over lanes
        const int r = K - j - 1, cnt = r*(r+1)/2;
        for (int e = lane; e < cnt; e += 32) {
            int ii = (int)((sqrt(8.0*e + 1.0) - 1.0)/2.0);
            while (ii*(ii+1)/2 > e) ii--;
            while ((ii+1)*(ii+2)/2 <= e) ii++;
            int mm = e - ii*(ii+1)/2;
            int i = j + 1 + ii, m = j + 1 + mm;
            A[IDX(i,m)] = csub(A[IDX(i,m)], cdiv(cmul(A[IDX(i,j)], A[IDX(m,j)]), d));
        }
        __syncwarp();
        for (int i = j + 1 + lane; i < K; i += 32) A[IDX(i,j)] = cdiv(A[IDX(i,j)], d);
        __syncwarp();
    }
    double c = 0.0;
    if (!bad) {
        for (int o = 0; o < no; o++) {
            for (int i = lane; i < K; i += 32) y[i] = zat(Z, layout, N, F, f, P[i], o);
            __syncwarp();
            double2 s = make_double2(0.0, 0.0);
            for (int i = 0; i < K; i++) {                  // column-oriented forward substitution
                double2 yi = y[i];
                s = cadd(s, cdiv(cmul(yi, yi), A[IDX(i,i)]));
                for (int q = i + 1 + lane; q < K; q += 32) y[q] = csub(y[q], cmul(A[IDX(q,i)], yi));
                __syncwarp();
            }
            double2 val = csub(zat(Z, layout, N, F, f, o, o), s);
            double a = w[o]*sqrt(val.x*val.x + val.y*val.y);
            if (!(a == a) || a > 1e199) { c = 1e200; break; }
            c = fmax(c, a);
            __syncwarp();
        }
    } else c = 1e200;
    if (lane == 0 && wc) curve[(long long)b*nf + t] = c;
    if (lane == 0) atomicMax(pk + b, (unsigned long long)__double_as_longlong(c));
}
'''


def _cp(t):
    try:
        return cp.from_dlpack(t)
    except Exception:
        return cp.asarray(t)


# kernel='auto': thread kernel for k <= KSWITCH, warp kernel above. Default 1000 = thread kernel at every k (changed from 16 on 2026-12-07):
# e1 (out/e1_fused_kernel) found the warp kernel slower than the thread kernel at every k <= 48 (no crossover), so auto must not leave
# the thread kernel; the warp kernel stays available as kernel='warp' or FUSED_KSWITCH=<k> (opt-in).
KSWITCH = int(os.environ.get("FUSED_KSWITCH", "1000"))
SHMEM_MAX = 48 * 1024


class Fused:
    """cost(m, p, thr=None) -> (B,) float64. thr given => early exit against thr (pruned entries are >= thr).
    kernel = 'thread' (one thread per (f, placement), registers/local memory), 'warp' (one warp, shared memory) or 'auto'."""

    def __init__(self, S, layout=1, threads=128, kmax=64, kernel="auto"):
        if not HAVE_CUPY:
            raise RuntimeError("cupy is not installed (pip install cupy-cuda12x in env gpuwork)")
        self.S, self.layout, self.threads, self.kmax, self.kernel = S, int(layout), int(threads), kmax, kernel
        Z = S.Z0.contiguous() if layout == 0 else S.Z0.permute(1, 2, 0).contiguous()
        self.Z = Z
        self.DINV = S.DINV.contiguous()
        self.fidx = S.fidx.to(torch.long).contiguous()
        self.w = S.w.contiguous()
        self._mods = {}
        self._cZ, self._cD, self._cf, self._cw = _cp(self.Z), _cp(self.DINV), _cp(self.fidx), _cp(self.w)
        self._cdummy = _cp(torch.zeros(1, dtype=torch.float64, device=DEV))

    @staticmethod
    def wpb(k):
        """warps per block so that WPB * (k(k+1)/2 + k) complex entries fit in 48 KB of shared memory"""
        per = (k * (k + 1) // 2 + k) * 16
        return max(1, min(8, (SHMEM_MAX - 8 * 4 * k - 256) // per))

    def which(self, k):
        if self.kernel != "auto":
            return self.kernel
        return "thread" if k <= KSWITCH else "warp"

    def _fn(self, k, kind):
        key = (k, kind)
        if key not in self._mods:
            wpb = self.wpb(k)
            mod = cp.RawModule(code=SRC, options=("-DK=%d" % k, "-DWPB=%d" % wpb, "-std=c++14"))
            self._mods[key] = mod.get_function("fused_peak" if kind == "thread" else "fused_peak_warp")
        return self._mods[key]

    def cost(self, m, p, thr=None, fidx=None, curve=None):
        """peak cost per placement. fidx (LongTensor of global frequency indices) = evaluate only that frequency subset: the result is
        then a lower bound of the full-band peak, computed with the very same arithmetic per frequency. curve (B, len(fidx)) float64,
        zero-initialised by the caller, receives the per-frequency cost (not written by threads that exit early)."""
        S = self.S
        B, k = p.shape
        if k == 0:
            return (S.zoo.index_select(0, S.fidx).abs() * S.w).amax().expand(B).clone()
        if k > self.kmax:
            raise ValueError(f"k={k} > kmax={self.kmax}")
        m = m.to(torch.long).contiguous()
        p = p.to(torch.long).contiguous()
        pk = torch.zeros(B, dtype=torch.int64, device=DEV)
        early = thr is not None
        th = (thr.to(torch.float64).contiguous() if early else torch.full((B,), np.inf, dtype=torch.float64, device=DEV))
        cf, nf = (self._cf, S.nf) if fidx is None else (_cp(fidx), int(fidx.numel()))
        cv = self._cdummy if curve is None else _cp(curve)
        kind = self.which(k)
        args = (self._cZ, np.int32(self.layout), np.int32(S.N), np.int32(S.F), self._cD, _cp(m), _cp(p), np.int32(B),
                cf, np.int32(nf), self._cw, np.int32(S.n_obs), _cp(th), _cp(pk), np.int32(1 if early else 0),
                cv, np.int32(0 if curve is None else 1))
        fn = self._fn(k, kind)
        with cp.cuda.ExternalStream(torch.cuda.current_stream().cuda_stream):
            if kind == "thread":
                fn(((nf + self.threads - 1) // self.threads, B, 1), (self.threads, 1, 1), args)
            else:
                wpb = self.wpb(k)
                shm = wpb * (k * (k + 1) // 2 + k) * 16
                fn(((nf + wpb - 1) // wpb, B, 1), (32, wpb, 1), args, shared_mem=shm)
        return pk.view(torch.float64)

    # ---------------------------------------------------------------- two-pass screening (e7b)
    SCREEN_STRIDE = 16          # every 16th ranking-band frequency ...
    SCREEN_NLM = 16             # ... plus the 16 highest local maxima of the bare-PDN cost curve (and the band ends), as GPUAll's `fast` arm

    def _screen_init(self):
        S = self.S
        bare = (S.zoo.index_select(0, S.fidx).abs() * S.w).amax(-1).cpu().numpy()          # bare-PDN weighted cost over the band
        n = len(bare)
        lm = [i for i in range(1, n - 1) if bare[i] >= bare[i - 1] and bare[i] >= bare[i + 1]]
        lm = sorted(lm, key=lambda i: -bare[i])[:self.SCREEN_NLM]
        sel = set(range(0, n, self.SCREEN_STRIDE)) | {0, n - 1} | set(lm)
        self._band_idx = S.fidx.cpu().numpy()
        self._sub0 = frozenset(int(i) for i in sel)                                        # positions inside the band
        self._sub_pos = set(self._sub0)
        self._sub_t = None
        self.n_seen = self.n_pass2 = 0

    def reset_screen(self):
        """start a new search: initial subset (the bare-PDN part is computed once per instance), zero counters"""
        if not hasattr(self, "_sub0"):
            self._screen_init()
        self._sub_pos = set(self._sub0)
        self._sub_t = None
        self.n_seen = self.n_pass2 = 0

    def _subset(self):
        if self._sub_t is None:
            self._sub_t = torch.as_tensor(self._band_idx[sorted(self._sub_pos)], device=DEV, dtype=torch.long)
        return self._sub_t

    def screened_cost(self, m, p, pbest):
        """Exact PSO-equivalent cost with two passes. Pass 1: fused kernel on a frequency subset -> lower bound lb <= true peak.
        Pass 2: the full-band fused kernel only for placements with lb < pbest. The others return lb, and lb >= pbest, so the true peak
        (>= lb) is also >= pbest: the PSO's tests `c < pbest` (personal best) and the swarm minimum (<= every pbest) give the same result
        as with the exact cost, so the trajectory is unchanged. Placements that are evaluated in pass 2 return their exact cost.
        The per-frequency costs of pass 2 are used to add the argmax frequency of every evaluated placement to the subset (as `fast`).
        Needs two host syncs per call (survivor count and the argmax update): eager mode only."""
        B, k = p.shape
        if k == 0:
            return self.cost(m, p)
        if not hasattr(self, "_sub_pos"):
            self._screen_init()
        fs = self._subset()
        lb = self.cost(m, p, fidx=fs)
        sel = (lb < pbest).nonzero(as_tuple=True)[0]
        ns = int(sel.numel())                                                              # host sync
        self.n_seen += B
        self.n_pass2 += ns
        if ns == 0:
            return lb
        curve = torch.zeros(ns, self.S.nf, dtype=torch.float64, device=DEV)
        full = self.cost(m.index_select(0, sel), p.index_select(0, sel), curve=curve)
        out = lb.clone()
        out[sel] = full
        am = torch.unique(curve.argmax(dim=1)).cpu().numpy()                               # host sync
        new = set(int(a) for a in am) - self._sub_pos
        if new:
            self._sub_pos |= new
            self._sub_t = None
        return out

    def screen_stats(self):
        n = max(1, self.n_seen)
        return dict(screen_seen=self.n_seen, screen_pass2=self.n_pass2, screened_frac=1.0 - self.n_pass2 / n,
                    subset_size=len(getattr(self, "_sub_pos", ())))
