# Idea 2: data layout and GPU hash cache

Script: `bench_layout_cache.py` (shared code in `../common/`).

Part A: gather cost from Z0 stored (F,N,N) vs frequency-major (N,N,F); fused thread kernel on both layouts.
Part B: records a GPU-resident PSO trace, replays it through GPUAll's Python dict cache and through `common/gpu_hash.py`; hit counts must match, values must agree.

## Run

`python bench_layout_cache.py --pdns ... [--swarm 100x40] [--trace-caps 12]` (or `STEPS=e2 bash ../run_all.sh`)

## Outputs

out/e2_layout_cache/{layout.csv, cache.csv, results.jsonl}

## Status

See `../STATUS.md`.


## Results (2026-12-06; **partial**: run 2026-12-04 13:26-13:27 IST, crashed on PDN 3, no `layout.csv` / `cache.csv` written; numbers below are from `out/e2_layout_cache/results.jsonl`)
Why partial: `bench_layout_cache.py:66` (`torch.equal(g_fnn(), g_nnf())`, PDN 3, k = 16, B = 200) raised `CUDA out of memory` (tried 8.97 GiB; the process already held 14.6 GiB of the 23.7 GiB card). PDN 3 k = 16 cache and all of PDN 4 were not run. The first attempt (2026-12-03) had failed earlier on a CSV encoding error (see `../STATUS.md`).

Layout (gather time of the k x k blocks, B = 200; FNN = frequency-major, NNF = pad-major; fused kernel with layout L0 vs L1):

| PDN | k | gather FNN ms | gather NNF ms | fused_L0 ms | fused_L1 ms |
|---|---|---|---|---|---|
| 1 | 2 / 8 / 16 | 0.18 / 1.36 / 5.10 | 0.17 / 1.67 / 6.54 | 0.47 / 3.58 / 20.3 | 0.45 / 3.54 / 19.4 |
| 2 | 2 / 8 / 16 | 0.36 / 2.75 / 10.4 | 0.33 / 3.49 / 13.7 | 0.69 / 6.79 / 42.3 | 0.61 / 6.51 / 38.0 |
| 3 | 2 / 8 / 16 | 1.41 / 4.08 / 12.1 | 0.99 / 4.30 / 15.0 | 1.51 / 12.1 / 60.2 | 1.47 / 11.4 / 53.9 |

FNN gathers faster than NNF at k = 8 and 16 on every PDN (19-24 % less time at k = 16, 5-23 % at k = 8); at k = 2 NNF is as fast or faster on PDN 2 and 3 (PDN 3: 0.99 vs 1.41 ms; PDN 1 is a tie). fused_L1 is 1-12 % faster than fused_L0. (Two repeated measurements of the same cells agree to a few %; PDN 1 was run twice because the first run's records are also in the file.)

GPU hash cache (100 x 40 swarm, 480 iterations, 48 000 evaluations, PDN 1 and 2 only):

| PDN | hits dict | hits GPU | value mismatch | dropped | hit rate | dict ms/iter | GPU ms/iter | evaluation ms/iter |
|---|---|---|---|---|---|---|---|---|
| 1 | 3128 | 3128 | 0 | 0 | 6.5 % | 0.28 | 8.5-10.9 | 6.0 |
| 2 | 3623 | 3623 | 0 | 0 | 7.5 % | 0.27 | 10.0 | 13.8 |

Correctness holds (hits_dict == hits_gpu, no value mismatches, nothing dropped). Cost: the GPU cache takes 30-40x longer per iteration than the Python dict and, with a 6.5-7.5 % hit rate, more time than the evaluations it could save (PDN 1: 8.5-10.9 ms vs 6.0 ms per iteration). Why the GPU variant is slow was not investigated.
