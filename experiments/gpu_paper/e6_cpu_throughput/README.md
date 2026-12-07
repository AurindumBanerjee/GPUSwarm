# e6: multi-core CPU throughput vs GPU throughput (added 2026-12-07)

Script: `bench_cpu_throughput.py`. Answers the draft's claim that a 32-core CPU running the LAPACK solve out-throughputs a GPU running the full inverse.
CPU: W = 1, 2, 4, ..., 32 pinned single-thread processes, each scoring random placements (k = 8) with AllCPU `solve` and `numpy` for 60 s; evaluations/s summed.
GPU (same PDN, k): gpu_numpy (one placement per call), batched Woodbury and fused thread kernel (B = 50, 200), fused with early exit (half pruned).
Outputs: `out/e6_cpu_throughput/{throughput.csv, throughput.png, results.jsonl}`. Run: `STEPS=e6 bash ../run_paper.sh`.
Status: not run. See `../STATUS.md`.


## Results (2026-12-07; run 2026-12-07 03:21-04:17 IST, 3360 s, workers on logical CPUs 0..31 = one thread per physical core; `out/e6_cpu_throughput/throughput.csv`, `throughput.png`)
Conditions: **clean** (started at load 0.34; other users' CPU use 6 % and no other GPU process during the run; the 1-min load of 9.7 mean / 24.6 max is the benchmark's own workers). Evaluations per second (placement scores of the full ranking band), 60 s per cell, k = 8.

| method | workers | PDN 1 | PDN 2 | PDN 3 | PDN 4 |
|---|---|---|---|---|---|
| CPU solve | 1 | 105.5 | 25.8 | 3.0 | 2.7 |
| CPU solve | 8 | 541 | 142 | 17.1 | 16.0 |
| CPU solve | 16 | 791 | 215 | 23.6 | 22.3 |
| CPU solve | 32 | 1784 | 487 | 57.2 | 52.1 |
| CPU numpy | 1 | 41.9 | 11.5 | 1.3 | 1.0 |
| CPU numpy | 32 | 750 | 242 | 26.8 | 21.5 |
| GPU gpu_numpy (single) | - | 299 | 108 | 11.3 | 11.0 |
| GPU Woodbury, B = 200 | - | 14 470 | 6798 | 4822 | 6586 |
| GPU fused (thread kernel), B = 200 | - | 57 370 | 33 010 | 19 560 | 32 980 |

* **Scaling is not linear:** 1 -> 32 workers gives 16.9x / 18.9x / 19.1x / 19.3x for CPU solve and 17.9x / 21.1x / 20.6x / 21.5x for numpy (efficiency 53-67 %). The step 16 -> 32 workers is super-linear (2.25-2.42x for solve); the 16 workers sit on cores 0-15 (one socket), the 32 on both sockets; a memory-bandwidth / cache explanation is a hypothesis, not tested.
* **CPU solve overtakes gpu_numpy (single placement, full inverse)** between 2 and 4 workers on PDN 1 (187.5 -> 325 vs 299) and between 4 and 8 workers on PDN 2, 3, 4 (e.g. PDN 3: 10.8 -> 17.1 vs 11.3).
* At 32 workers CPU solve is 8.1x / 14.0x / 84x / 126x slower than the GPU Woodbury batch (B = 200) and 32x / 68x / 342x / 633x slower than the fused kernel (PDN 1-4). Against GPU Woodbury at B = 1, 32-worker CPU solve is faster only on PDN 1 and 2 (1784 vs 1265; 487 vs 389).
