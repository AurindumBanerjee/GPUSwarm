# e0: baselines, bare CPU vs bare GPU (added 2026-12-06)

Script: `bench_baselines.py` (shared code in `../common/`). No Woodbury, no cache, no pruning: every arm assembles Y + diag(decaps)
and inverts the full N x N matrix at every ranking-band frequency, for the same random placements.

| Arm | Device | What |
|---|---|---|
| `cpu_pure_python` | CPU | AllCPU `inv_pure_python`: Gauss-Jordan, plain Python lists. Timed on `--pp-freqs` (12) band frequencies and scaled to the full band (`extrapolated`). |
| `cpu_numpy` | CPU | AllCPU `numpy` method (`np.linalg.inv` on the (F,N,N) stack), one placement at a time, BLAS threads = `E0_BLAS_THREADS` (default 1, as in the CPU studies) |
| `gpu_numpy` | GPU | GPUAll's `gpu_numpy`: `torch.linalg.inv_ex`, one placement at a time |
| `gpu_numpy_batch` | GPU | same inverses, B = 50 placements per call |
| `gpu_gauss_jordan` | GPU | the pure_python algorithm in elementwise torch ops (no cuBLAS/cuSOLVER), batched over placements and frequencies |

Reports seconds per placement evaluation, speed-ups (gpu_numpy and gpu_numpy_batch vs cpu_numpy; gpu_gauss_jordan vs cpu_pure_python;
cpu_numpy vs cpu_pure_python) and max relative deviation from cpu_numpy. Cloud check on a synthetic PDN: gpu_numpy_batch and
gpu_gauss_jordan agree with the Woodbury reference to 1e-16.

## Run

`python bench_baselines.py --pdns pdn1,pdn2,pdn3,pdn4 [--ks 1,4,8,16] [--B 50]` (or `STEPS=e0 bash ../run_all.sh`; `E0_BLAS_THREADS=16` for a multi-threaded CPU line)

## Outputs

out/e0_baselines/{results.jsonl, summary.csv, speedup.png}

## Status

Not run yet. See `../STATUS.md`.


## Results (2026-12-07; run 2026-12-07 02:56-03:20 IST, 1432 s, RTX A5000; `out/e0_baselines/summary.csv`, `speedup.png`)
Conditions: **clean** (1-min load average 1.02 mean, 1.17 max over the run; the only compute process on the GPU was this run; started by the waiter at load 0.04). No errors in the log. Seconds per placement evaluation, median over k = 1, 4, 8, 16; CPU arms timed on 5 placements (full ranking band, 1 BLAS thread), batched GPU arms at B = 50; `cpu_pure_python` is timed on 12 band frequencies of 1 placement and **scaled to the full band (extrapolated)**.

| PDN | cpu_pure_python | cpu_numpy | cpu_solve | gpu_numpy | gpu_numpy_batch | gpu_gauss_jordan |
|---|---|---|---|---|---|---|
| 1 | ~3.2e2 s | 0.0237 | 0.0116 | 0.0029 | 0.0021 | 0.0032 |
| 2 | ~7.7e3 s | 0.0796 | 0.0403 | 0.0110 | 0.0076 | 0.0146 |
| 3 | ~8.4e3 s | 0.842 | 0.398 | 0.0853 | 0.0833 | 0.240 |
| 4 | ~8.5e3 s | 1.02 | 0.454 | 0.0889 | 0.0868 | 0.301 |

Speed-ups (median over k): gpu_numpy vs cpu_numpy 8.1x / 7.2x / 9.9x / 11.5x (PDN 1-4); **gpu_numpy vs cpu_solve 4.0x / 3.6x / 4.7x / 5.1x**; gpu_numpy_batch vs cpu_solve 5.6x / 5.3x / 4.8x / 5.2x (batching adds little to the full-inverse GPU arm on PDN 3/4: 0.0853 vs 0.0833 s); cpu_solve vs cpu_pure_python 2.7e4 / 1.9e5 / 2.1e4 / 1.9e4 (extrapolated); gpu_gauss_jordan vs cpu_pure_python 9.9e4 / 5.3e5 / 3.5e4 / 2.8e4 (extrapolated).
Cost is almost independent of k for every arm (e.g. PDN 3 cpu_solve 0.397-0.400 s for k = 1..16): the bare methods invert / solve the full N x N system at every frequency regardless of the number of decaps.
Accuracy (max relative deviation of the cost from cpu_numpy): PDN 1 <= 4.3e-15, PDN 3 <= 2.1e-15, PDN 4 <= 4.5e-14, pure_python <= 7.3e-15 except PDN 2 (3.0e-8). **PDN 2 GPU arms: 7.5e-6 at k = 1** (the other k <= 1.9e-9), above the ~1e-6 expected for PDN 2; cause not investigated (it is the k = 1 cell only, 5 placements; PDN 2 is the ill-conditioned board, see `../../GPUAll/PDN2_NOTES.md`; a conditioning link is a hypothesis). `cpu_solve_maxrel` is exactly 0 in all 16 cells; why exactly zero was not checked.

### PDN 2 deviation check (2026-12-07; `supporting_codes/e0_pdn2_check.py`, `out/e0_baselines/pdn2_check.csv`; accepted)
Same placements as e0 (first 5 of the k = 1, 4, 8, 16 sets), same ranking band. Per placement: peak from `cpu_numpy`, `cpu_solve`, `gpu_numpy`, a 50-digit reference (mpmath, at the CPU peak frequency) and the condition number of the matrix at that frequency.
* `cpu_solve` equals `cpu_numpy` exactly (0.0 relative difference in all 20 placements). Both are LAPACK LU on the same matrix, so this is **not** an independent test of conditioning, and the "CPU solve vs CPU numpy differ by a similar amount" criterion cannot show it.
* Against the 50-digit reference the CPU result is off by up to 2.3e-6 (k = 1) and the GPU result by up to 8.8e-6 (k = 1); for k = 4/8/16 the CPU is off by <= 6.8e-13 / 1.9e-11 / 3.2e-13 and the GPU by <= 1.4e-12 / 1.9e-9 / 9.4e-13. The GPU arm is the less accurate one (about 4x at k = 1), but neither is exact.
* The error follows the condition number at the peak frequency: placements with cond ~ 1.3e11 (k = 1, peak at band index 2360) give the 6-9e-6 GPU deviations (cond x 1.1e-16 ~ 1.4e-5), placements with cond ~ 6e6 - 1e7 give 1e-15 - 2e-12 (one k = 8 placement with cond 8.8e7 gives 1.9e-9).
Conclusion (accepted): the PDN 2 k = 1 deviation is rounding amplified by the board's ill-conditioning at one peak frequency (consistent with up to 1.1e-5 in `GPUAll/PDN2_NOTES.md`), not a GPU-arm bug; 5 placements per k only. The trajectory effect on the PSO is the PDN 2 run-4 divergence documented in e8.
