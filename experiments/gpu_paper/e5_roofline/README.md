# Idea 5: roofline and cost model

Script: `bench_roofline.py` (shared code in `../common/`).

Measures FP64 and DRAM ceilings, times torch / fused (thread) / fused_warp / gpu_numpy per PDN and k (plus synthetic sizes), places them on a roofline, fits t = c0 + c1 flops + c2 bytes per kernel (leave-one-target-out error) and writes the fastest kernel per (PDN, k).

## Run

`python bench_roofline.py --pdns ... [--synthetic 41:1500:1,121:3000:5]` (or `STEPS=e5 bash ../run_all.sh`)

## Outputs

out/e5_roofline/{ceilings.json, kernels.csv, model.csv, decision.csv, roofline.png}

## Status

See `../STATUS.md`.


## Results (2026-12-06; run 2026-12-04 13:30-13:38 IST, 533 s; `out/e5_roofline/{ceilings.json,kernels.csv,model.csv,decision.csv,roofline.png}`)
Measured ceilings (RTX A5000, `ceilings.json`): FP64 405 GFLOP/s (complex128 405 GFLOP/s), DRAM 682 GB/s. Both are in the range expected for this card (FP64 ~0.4-0.5 TFLOP/s, ~700 GB/s).
Targets: PDN 1-4 plus two synthetic sizes (N = 41, F = 1500, 1 obs; N = 121, F = 3000, 5 obs); 184 kernel measurements (`kernels.csv`; `flops` and `bytes` columns are the script's analytical counts, not profiler counters).

Roof fraction (achieved / min(compute ceiling, intensity x bandwidth)):

| kernel | min | median | max | best GFLOP/s | at k = 16, PDN 1-4 |
|---|---|---|---|---|---|
| fused (thread) | 0.068 | 0.23 | 0.30 | 119 | 0.23-0.27 |
| fused_warp | 0.006 | 0.02 | 0.088 | 36 | 0.04-0.05 |
| gpu_numpy (full inverse) | 0.099 | 0.27 | 0.38 | 153 | 0.10-0.33 |
| torch (batched solve) | 0.018 | 0.099 | 0.20 | 80 | 0.076-0.12 |

The fused thread kernel reaches about a quarter of the roof (e.g. PDN 3 k = 48: 117 GFLOP/s, intensity 8.2 flop/byte, 0.29 of the roof), torch about a tenth, the warp kernel 2 %. Why the thread kernel stops at ~25 % was not investigated (no profiler run).
Cost model (`model.csv`, NNLS t = c0 + c1 flops + c2 bytes per kernel, leave-one-out error): fused 8.7 % median / 27 % max; fused_warp 19 % / 36 %; gpu_numpy 14 % / 51 %; torch 25 % / 74 %. The model is usable for fused (error under 30 %), not for torch (up to 74 %).
Decision table (`decision.csv`, 46 rows = 6 targets x k up to 16-48): the model's fastest kernel is `fused` (thread) in **all 46 rows**; the warp kernel is never chosen. This agrees with e1. (`gpu_numpy` time is the same for every k, 513 ms on PDN 1: it does not depend on the number of decaps.)
