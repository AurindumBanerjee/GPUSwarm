# Idea 4: batching runs and PDNs

Script: `bench_batching.py` (shared code in `../common/`).

Part A: R seeds in one batched swarm vs R sequential runs (runs/s, efficiency). Part B: the 4 PDNs on concurrent CUDA streams vs sequential.

## Run

`python bench_batching.py --pdns ... [--Rs 1,2,4,8,16,32] [--evaluator torch|fused|fused_prune]` (or `STEPS=e4 bash ../run_all.sh`)

## Outputs

out/e4_batching/{seeds.csv, pdns.csv, throughput.png}

## Status

See `../STATUS.md`.
