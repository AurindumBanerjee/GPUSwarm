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

## Results (2026-12-06; run 2026-12-06 20:21-20:23 IST, 136 s, RTX A5000, `out/e2_layout_cache/{layout,cache}.csv`)
An earlier attempt (2026-12-04) crashed on PDN 3 with GPU out of memory at k = 32; the layout part now caps the batch so one gathered tensor is <= ~2.5 GB (B = 200 up to k = 16, B = 51 at k = 32; the `B` column is the value used). FNN = frequency-major block layout, NNF = pad-major. fused_L0 / fused_L1 = thread kernel with layout 0 / 1.

Layout (gather time and fused-kernel time, ms):

| PDN | k | B | gather FNN | gather NNF | fused_L0 | fused_L1 |
|---|---|---|---|---|---|---|
| 1 | 2 / 8 / 16 | 200 | 0.164 / 1.34 / 5.08 | 0.152 / 1.65 / 6.52 | 0.43 / 3.51 / 20.3 | 0.39 / 3.49 / 19.4 |
| 2 | 2 / 8 / 16 | 200 | 0.358 / 2.75 / 10.4 | 0.330 / 3.49 / 13.7 | 0.66 / 6.74 / 42.2 | 0.58 / 6.48 / 37.8 |
| 3 | 2 / 8 / 16 | 200 | 1.37 / 4.04 / 12.1 | 0.99 / 4.30 / 15.0 | 1.47 / 12.0 / 60.0 | 1.44 / 11.5 / 53.4 |
| 3 | 32 | 51 | 12.6 | 16.2 | 91.3 | 84.6 |
| 4 | 2 / 8 / 16 | 200 | 1.52 / 4.53 / 12.4 | 1.12 / 4.43 / 15.2 | 0.72 / 7.41 / 45.4 | 0.60 / 6.76 / 39.3 |
| 4 | 32 | 51 | 13.1 | 16.4 | 76.3 | 70.1 |

* FNN is faster to gather at k = 16 and 32 on all four PDNs (18-24 % less time), at k = 8 on PDN 1-3 (6-21 %) and tied on PDN 4 (4.53 vs 4.43 ms); NNF is faster at k = 2 on all four (7-28 %).
* fused_L1 is 0.5-17 % faster than fused_L0 in every cell.

GPU hash cache (swarm 100x40, 480 iterations, 48 000 evaluations each):

| PDN | hits dict | hits GPU | mismatch | dropped | hit rate | dict ms/iter | GPU ms/iter | evaluation ms/iter |
|---|---|---|---|---|---|---|---|---|
| 1 | 3128 | 3128 | 0 | 0 | 6.5 % | 0.27 | 6.9 | 6.0 |
| 2 | 3623 | 3623 | 0 | 0 | 7.5 % | 0.25 | 6.8 | 13.8 |
| 3 | 4299 | 4299 | 0 | 0 | 9.0 % | 0.25 | 6.8 | 21.2 |
| 4 | 3338 | 3338 | 0 | 0 | 7.0 % | 0.25 | 6.7 | 15.8 |

The GPU cache is correct on all four PDNs (hit counts equal the dict's, no wrong values, nothing dropped) but takes 6.7-6.9 ms per iteration against 0.25-0.27 ms for the dict (25-27x). With 6.5-9.0 % hits, the evaluation time it could save is hit rate x evaluation time = 0.4 / 1.0 / 1.9 / 1.1 ms per iteration (PDN 1-4), less than its own 6.7-6.9 ms (assumes evaluation cost proportional to the number of evaluated placements). Why the GPU variant is slow was not investigated. The failed 2026-12-04 attempt had measured 8.5-10.9 ms/iter (PDN 1) and 10.0 ms/iter (PDN 2) for the GPU cache; the difference to 6.9 / 6.8 ms was not investigated.

## Cross-check with B = 50 on PDN 3/4 (2026-12-07; `out/b50/e2_layout_cache/{layout,cache}.csv`)
The 2026-12-06 results above are complete (B capped per k). This repeats PDN 3/4 with `--B 50` (run while the clean e8 CPU jobs were running). FNN vs NNF gather: at k = 32 FNN is 12.1 / 12.4 ms vs 15.9 / 16.1 ms (PDN 3 / 4); at k = 2, 8 NNF is faster; at k = 16 they are within 7 %. The fused kernel is 5-18 % faster with layout 1 than layout 0. GPU hash: hits equal the dictionary (4299, 3338), 0 mismatches, 0 dropped, about 26-27x slower than the dictionary.
