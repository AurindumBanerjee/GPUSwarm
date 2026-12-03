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
