"""
fused_triton.py -- Idea 1, Triton prototype of the fused kernel (same maths as fused.py, no early exit).

Triton has no complex type and no per-lane local arrays, so:
  * Z0 and 1/d are split into real / imaginary float64 planes, frequency-major (N,N,F) so a program's lanes read contiguous frequencies;
  * the packed k(k+1)/2 matrix and the forward-substitution vector live in a global scratch buffer laid out (B, entry, nf), i.e. per lane
    contiguous: every load/store is coalesced, and Triton's L1/L2 keeps most of it on chip;
  * k is a tl.constexpr and every loop is tl.static_range, so the factorisation is fully unrolled. Compile time grows ~k^3:
    keep k <= 16 (TRITON_KMAX).
Output: per (placement, frequency) cost written to OUT, reduced with torch.amax.
"""
import os

import torch

from gp_common import DEV, BIG

try:
    import triton
    import triton.language as tl
    HAVE_TRITON = True
except Exception:                                   # pragma: no cover
    HAVE_TRITON = False

TRITON_KMAX = int(os.environ.get("TRITON_KMAX", "16"))
SCRATCH_BYTES = float(os.environ.get("TRITON_SCRATCH_BYTES", "5e8"))

if HAVE_TRITON:
    @triton.jit
    def _tri_kernel(ZR, ZI, DR, DI, MOD, PRT, FIDX, W, OUT, SR, SI, YR, YI, N, F, nf,
                    NO: tl.constexpr, K: tl.constexpr, BLOCK: tl.constexpr):
        b = tl.program_id(1)
        offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        msk = offs < nf
        f = tl.load(FIDX + offs, mask=msk, other=0)
        sb = b * (K * (K + 1) // 2) * nf
        yb = b * K * nf
        # ---- assemble M = Z0[P,P] + diag(1/d)
        for i in tl.static_range(K):
            pi = tl.load(PRT + b * K + i)
            for j in tl.static_range(i + 1):
                pj = tl.load(PRT + b * K + j)
                a = (pi * N + pj) * F + f
                zr = tl.load(ZR + a, mask=msk, other=0.0)
                zi = tl.load(ZI + a, mask=msk, other=0.0)
                if i == j:
                    mi = tl.load(MOD + b * K + i)
                    zr += tl.load(DR + mi * F + f, mask=msk, other=1.0)
                    zi += tl.load(DI + mi * F + f, mask=msk, other=0.0)
                e = i * (i + 1) // 2 + j
                tl.store(SR + sb + e * nf + offs, zr, mask=msk)
                tl.store(SI + sb + e * nf + offs, zi, mask=msk)
        tl.debug_barrier()
        # ---- unpivoted complex-symmetric LDL^T
        for j in tl.static_range(K):
            ejj = j * (j + 1) // 2 + j
            dr = tl.load(SR + sb + ejj * nf + offs, mask=msk, other=1.0)
            di = tl.load(SI + sb + ejj * nf + offs, mask=msk, other=0.0)
            den = dr * dr + di * di
            for i in tl.static_range(j + 1, K):
                eij = i * (i + 1) // 2 + j
                ar = tl.load(SR + sb + eij * nf + offs, mask=msk, other=0.0)
                ai = tl.load(SI + sb + eij * nf + offs, mask=msk, other=0.0)
                lr = (ar * dr + ai * di) / den
                li = (ai * dr - ar * di) / den
                for m in tl.static_range(j + 1, i + 1):
                    emj = m * (m + 1) // 2 + j
                    eim = i * (i + 1) // 2 + m
                    br = tl.load(SR + sb + emj * nf + offs, mask=msk, other=0.0)
                    bi = tl.load(SI + sb + emj * nf + offs, mask=msk, other=0.0)
                    cr = tl.load(SR + sb + eim * nf + offs, mask=msk, other=0.0)
                    ci = tl.load(SI + sb + eim * nf + offs, mask=msk, other=0.0)
                    tl.store(SR + sb + eim * nf + offs, cr - (lr * br - li * bi), mask=msk)
                    tl.store(SI + sb + eim * nf + offs, ci - (lr * bi + li * br), mask=msk)
                tl.debug_barrier()
            for i in tl.static_range(j + 1, K):
                eij = i * (i + 1) // 2 + j
                ar = tl.load(SR + sb + eij * nf + offs, mask=msk, other=0.0)
                ai = tl.load(SI + sb + eij * nf + offs, mask=msk, other=0.0)
                tl.store(SR + sb + eij * nf + offs, (ar * dr + ai * di) / den, mask=msk)
                tl.store(SI + sb + eij * nf + offs, (ai * dr - ar * di) / den, mask=msk)
            tl.debug_barrier()
        # ---- Z_oo = Z0_oo - sum y_i^2 / D_i,  y = L^-1 Z0[P,o]
        c = tl.zeros([BLOCK], dtype=tl.float64)
        for o in tl.static_range(NO):
            sr = tl.zeros([BLOCK], dtype=tl.float64)
            si = tl.zeros([BLOCK], dtype=tl.float64)
            for i in tl.static_range(K):
                pi = tl.load(PRT + b * K + i)
                a = (pi * N + o) * F + f
                vr = tl.load(ZR + a, mask=msk, other=0.0)
                vi = tl.load(ZI + a, mask=msk, other=0.0)
                for m in tl.static_range(i):
                    eim = i * (i + 1) // 2 + m
                    lr = tl.load(SR + sb + eim * nf + offs, mask=msk, other=0.0)
                    li = tl.load(SI + sb + eim * nf + offs, mask=msk, other=0.0)
                    ymr = tl.load(YR + yb + m * nf + offs, mask=msk, other=0.0)
                    ymi = tl.load(YI + yb + m * nf + offs, mask=msk, other=0.0)
                    vr = vr - (lr * ymr - li * ymi)
                    vi = vi - (lr * ymi + li * ymr)
                tl.store(YR + yb + i * nf + offs, vr, mask=msk)
                tl.store(YI + yb + i * nf + offs, vi, mask=msk)
                tl.debug_barrier()
                eii = i * (i + 1) // 2 + i
                dr = tl.load(SR + sb + eii * nf + offs, mask=msk, other=1.0)
                di = tl.load(SI + sb + eii * nf + offs, mask=msk, other=0.0)
                den = dr * dr + di * di
                v2r = vr * vr - vi * vi
                v2i = 2.0 * vr * vi
                sr += (v2r * dr + v2i * di) / den
                si += (v2i * dr - v2r * di) / den
            a = (o * N + o) * F + f
            zr = tl.load(ZR + a, mask=msk, other=0.0) - sr
            zi = tl.load(ZI + a, mask=msk, other=0.0) - si
            wo = tl.load(W + o)
            c = tl.maximum(c, wo * tl.sqrt(zr * zr + zi * zi))
        tl.store(OUT + b * nf + offs, c, mask=msk)


class FusedTriton:
    def __init__(self, S, block=64):
        if not HAVE_TRITON:
            raise RuntimeError("triton is not installed")
        self.S, self.block = S, block
        ZT = S.Z0.permute(1, 2, 0).contiguous()
        self.ZR, self.ZI = ZT.real.contiguous(), ZT.imag.contiguous()
        self.DR, self.DI = S.DINV.real.contiguous(), S.DINV.imag.contiguous()
        self.fidx = S.fidx.to(torch.long).contiguous()
        self.w = S.w.contiguous()

    def cost(self, m, p):
        S = self.S
        B, k = p.shape
        if k == 0:
            return (S.zoo.index_select(0, S.fidx).abs() * S.w).amax().expand(B).clone()
        if k > TRITON_KMAX:
            raise ValueError(f"k={k} > TRITON_KMAX={TRITON_KMAX}")
        m = m.to(torch.long).contiguous()
        p = p.to(torch.long).contiguous()
        nf = S.nf
        per = (k * (k + 1) // 2 + k) * nf * 16
        ch = max(1, int(SCRATCH_BYTES // per))
        outs = []
        for s in range(0, B, ch):
            mm, pp = m[s:s + ch], p[s:s + ch]
            b = pp.shape[0]
            kk = k * (k + 1) // 2
            SR = torch.empty(b * kk * nf, dtype=torch.float64, device=DEV)
            SI = torch.empty_like(SR)
            YR = torch.empty(b * k * nf, dtype=torch.float64, device=DEV)
            YI = torch.empty_like(YR)
            out = torch.empty(b, nf, dtype=torch.float64, device=DEV)
            grid = (triton.cdiv(nf, self.block), b)
            _tri_kernel[grid](self.ZR, self.ZI, self.DR, self.DI, mm, pp, self.fidx, self.w, out, SR, SI, YR, YI,
                              S.N, S.F, nf, NO=S.n_obs, K=k, BLOCK=self.block)
            c = out.amax(1)
            outs.append(torch.where(torch.isfinite(c), c, torch.full_like(c, BIG)))
        return torch.cat(outs)
