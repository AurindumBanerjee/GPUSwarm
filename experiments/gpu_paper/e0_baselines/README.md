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
