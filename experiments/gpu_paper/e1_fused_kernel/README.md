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
