# Idea 1: fused tiny-solve kernel

Script: `bench_fused.py` (shared code in `../common/`).

Compares, per PDN and k (decaps), on B random placements:
- `torch`: GPUAll's batched Woodbury (`torch.linalg.solve_ex`), the reference.
- `fused_L0` / `fused_L1`: CuPy kernel, one thread per (frequency, placement), complex-symmetric unpivoted LDL^T in registers; layout (F,N,N) vs frequency-major (N,N,F).
- `fused_warp` (2026-12-03): one warp per (frequency, placement), matrix in shared memory, for large k where the per-thread kernel spills.
- `fused_auto`: thread kernel for k <= FUSED_KSWITCH (16), warp kernel above.
- `fused_prune`: fused_auto with early exit against pbest (exact for the PSO; contract checked).
- `triton`: Triton prototype, k <= 16.

Reports ms per batch, speedup vs torch, max/median relative error (stability of the unpivoted factorisation, esp. PDN 2).

## Run

`python bench_fused.py --pdns pdn1,pdn2,pdn3,pdn4 [--ks ..] [--B 200]` (or `STEPS=e1 bash ../run_all.sh`)

## Outputs

out/e1_fused_kernel/{results.jsonl, summary.csv, speed_vs_k.png}

## Status

See `../STATUS.md`.


## Results (2026-12-06; run 2026-12-04 12:16-13:27 IST, 4243 s, RTX A5000, `out/e1_fused_kernel/summary.csv`)
Batch B = 200 placements per cell; speed-up = torch batched-solve time / kernel time; error = max relative deviation from the torch result. PDN 1 has 20 pads (k <= 20), PDN 2 27 (k <= 24 measured), PDN 3/4 k <= 48 (`speed_vs_k.png`).

| PDN | k | torch ms | fused_L1 x | fused_warp x | fused_auto x | triton x |
|---|---|---|---|---|---|---|
| 1 | 8 | 13.6 | 3.94 | 0.41 | 4.06 | 2.22 |
| 1 | 16 | 113 | 5.83 | 1.28 | 5.83 | 3.55 |
| 1 | 20 | 213 | 5.91 | 1.60 | 1.60 | - |
| 2 | 8 | 28 | 4.70 | 0.45 | 4.64 | 2.36 |
| 2 | 16 | 232 | 6.08 | 1.29 | 6.06 | 3.60 |
| 2 | 24 | 578 | 4.68 | 1.43 | 1.43 | - |
| 3 | 8 | 42.6 | 4.11 | 0.26 | 4.07 | 1.82 |
| 3 | 16 | 255 | 4.54 | 0.68 | 4.55 | 2.80 |
| 3 | 24 | 614 | 3.80 | 0.87 | 0.87 | - |
| 3 | 48 | 2750 | 2.84 | 0.86 | 0.87 | - |
| 4 | 8 | 31.4 | 4.89 | 0.48 | 4.84 | 2.55 |
| 4 | 16 | 252 | 6.35 | 1.32 | 6.32 | 3.74 |
| 4 | 24 | 615 | 4.98 | 1.45 | 1.45 | - |
| 4 | 48 | 2760 | 3.20 | 1.08 | 1.08 | - |

Max relative error over all k (fused_L0 / L1 / warp / auto / triton behave alike): PDN 1 8.6e-12, **PDN 2 3.6e-8 (k = 4; 2e-9 .. 3.6e-8 at all k)**, PDN 3 7.5e-14, PDN 4 6.0e-13. All below the 1e-6 stability limit; PDN 2 is ~5 orders above the others, as in the GPUAll verification (`../../GPUAll/PDN2_NOTES.md`).
Early-exit pruning: `prune_contract_ok` is True in all 37 rows. `prune_frac` is 0.70 in every row by construction (the threshold is the 30 % quantile of the exact costs), so it is not a result; fused_prune speed-up is 0.87-8.1x (it runs the auto kernel, so it equals fused_auto: slow above k = 16).

**Crossover fused_warp vs fused_L1: none in the measured range.** fused_L1 is faster than fused_warp at every k, 1 to 48 (L1 time / warp time 0.04-0.34, rising with k: 0.30 on PDN 3 and 0.34 on PDN 4 at k = 48). fused_L1 stays 2.8-3.2x faster than torch at k = 48 (PDN 3/4). The motivation recorded in `../STATUS.md` (the per-thread kernel spilling at large k) is therefore **not supported by this data**; it was not checked for register spills directly.
Consequence: `kernel='auto'` (warp above FUSED_KSWITCH = 16) is *slower* than the thread kernel for k > 16 (PDN 3: 0.87-1.08x torch vs 2.8-3.7x). Suggested setting (assumption, not rerun): `FUSED_KSWITCH` >= 48, i.e. always the thread kernel. Triton was run for k <= 16 only (2-10x, below fused_L1 for k >= 8).
