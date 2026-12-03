"""
gpu_hash.py -- Idea 2: a device-resident hash table that replaces GPUAll's per-run Python dict cache.

Key of a placement = the multiset {(pad, model)} (order of the decaps does not matter): codes pad*C + model are sorted along k and
hashed with two independent 64-bit mixers (h1 locates the slot, h2 confirms the match; a false hit needs both 64-bit hashes to
collide). Open addressing with linear probing, fixed number of probe rounds, everything vectorised over the batch:
  lookup(h1, h2) -> (values, found)
  insert(h1, h2, values): duplicates inside the batch are removed first; collisions between new keys that want the same empty
  slot are settled with scatter_reduce(amin) on the batch index (the smallest index wins, the others probe on).
Keys and values never leave the GPU (GPUAll's dict cache copies every placement to the host and builds Python tuples). lookup() has
no host sync; insert() syncs once per probe round to stop early (a fixed-round variant would be capturable in a CUDA graph).
Slot value 0 in keys1 marks an empty slot, so h1 is forced odd.
"""
import torch

from gp_common import DEV

M1, M2 = -7046029254386353131, -4658895280553007687          # 0x9E3779B97F4A7C15, 0xBF58476D1CE4E5B9 as signed int64
M3, M4 = -7723592293110705685, 0x2545F4914F6CDD1D


def _mix(h, mul):
    h = h * mul
    h = h ^ ((h >> 31) & 0x1FFFFFFFF)
    return h


def placement_keys(m, p, C):
    """(B,k) models, pads -> two int64 hashes (B,), order-independent."""
    code, _ = torch.sort(p.to(torch.long) * C + m.to(torch.long), dim=1)
    B, k = code.shape
    h1 = torch.full((B,), 0x1234567, dtype=torch.long, device=code.device)
    h2 = torch.full((B,), 0x7654321, dtype=torch.long, device=code.device)
    for j in range(k):
        h1 = _mix(h1 ^ code[:, j], M1)
        h2 = _mix(h2 ^ (code[:, j] + 0x51ED27), M3)
    h1 = _mix(h1 ^ k, M2) | 1
    h2 = _mix(h2 ^ k, M4)
    return h1, h2


class GpuHash:
    def __init__(self, cap_log2=22, probes=32):
        self.cap = 1 << cap_log2
        self.mask = self.cap - 1
        self.probes = probes
        self.k1 = torch.zeros(self.cap, dtype=torch.long, device=DEV)
        self.k2 = torch.zeros(self.cap, dtype=torch.long, device=DEV)
        self.v = torch.zeros(self.cap, dtype=torch.float64, device=DEV)
        self.claim = torch.full((self.cap,), 1 << 62, dtype=torch.long, device=DEV)
        self.dropped = 0

    def clear(self):
        self.k1.zero_()
        self.k2.zero_()

    def lookup(self, h1, h2):
        B = h1.shape[0]
        found = torch.zeros(B, dtype=torch.bool, device=DEV)
        done = torch.zeros(B, dtype=torch.bool, device=DEV)
        val = torch.zeros(B, dtype=torch.float64, device=DEV)
        for r in range(self.probes):
            s = (h1 + r) & self.mask
            a, b = self.k1[s], self.k2[s]
            hit = (a == h1) & (b == h2) & ~done
            val = torch.where(hit, self.v[s], val)
            found |= hit
            done |= hit | (a == 0)
        return val, found

    def insert(self, h1, h2, vals):
        u, inv = torch.unique(h1, return_inverse=True)
        first = torch.full((u.shape[0],), h1.shape[0], dtype=torch.long, device=DEV)
        first.scatter_reduce_(0, inv, torch.arange(h1.shape[0], device=DEV), reduce="amin")
        h1, h2, vals = h1[first], h2[first], vals[first]
        n = h1.shape[0]
        idx = torch.arange(n, device=DEV)
        pend = torch.ones(n, dtype=torch.bool, device=DEV)
        for r in range(self.probes):
            s = (h1 + r) & self.mask
            a, b = self.k1[s], self.k2[s]
            pend &= ~((a == h1) & (b == h2))                      # already stored
            want = pend & (a == 0)
            if not bool(want.any()):
                if not bool(pend.any()):
                    break
                continue
            ws, wi = s[want], idx[want]
            self.claim.scatter_reduce_(0, ws, wi, reduce="amin")
            win = torch.zeros(n, dtype=torch.bool, device=DEV)
            win[wi] = self.claim[ws] == wi
            self.claim[ws] = 1 << 62
            sw = s[win]
            self.k1[sw], self.k2[sw], self.v[sw] = h1[win], h2[win], vals[win]
            pend &= ~win
        self.dropped += int(pend.sum())

    def load(self):
        return float((self.k1 != 0).sum()) / self.cap
