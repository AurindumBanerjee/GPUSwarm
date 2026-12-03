# Idea 5: roofline and cost model

Script: `bench_roofline.py` (shared code in `../common/`).

Measures FP64 and DRAM ceilings, times torch / fused (thread) / fused_warp / gpu_numpy per PDN and k (plus synthetic sizes), places them on a roofline, fits t = c0 + c1 flops + c2 bytes per kernel (leave-one-target-out error) and writes the fastest kernel per (PDN, k).

## Run

`python bench_roofline.py --pdns ... [--synthetic 41:1500:1,121:3000:5]` (or `STEPS=e5 bash ../run_all.sh`)

## Outputs

out/e5_roofline/{ceilings.json, kernels.csv, model.csv, decision.csv, roofline.png}

## Status

See `../STATUS.md`.
