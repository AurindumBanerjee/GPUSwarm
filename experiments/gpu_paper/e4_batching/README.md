# Idea 4: batching runs and PDNs

Script: `bench_batching.py` (shared code in `../common/`).

Part A: R seeds in one batched swarm vs R sequential runs (runs/s, efficiency). Part B: the 4 PDNs on concurrent CUDA streams vs sequential.

## Run

`python bench_batching.py --pdns ... [--Rs 1,2,4,8,16,32] [--evaluator torch|fused|fused_prune]` (or `STEPS=e4 bash ../run_all.sh`)

## Outputs

out/e4_batching/{seeds.csv, pdns.csv, throughput.png}

## Status

See `../STATUS.md`.


## Results (2026-12-06; run 2026-12-03 22:35 -> 2026-12-04 03:04 IST, 16096 s; `out/e4_batching/{seeds,pdns}.csv`, `throughput.png`)
Evaluator `torch` for every row (checked in `results.jsonl`), so the FUSED_KSWITCH setting does not affect e4. Swarm 50x15, R runs batched in one GPU PSO vs R sequential runs; speed-up = sequential wall / batched wall.

| PDN | R=1 | R=2 | R=4 | R=8 | R=16 | R=32 | batched runs/s at R=32 | success batched / sequential at R=32 |
|---|---|---|---|---|---|---|---|---|
| 1 | 0.56 | 1.00 | 1.23 | 1.17 | 1.39 | 1.56 | 7.9 (sequential 5.1) | 100 % / 100 % |
| 2 | 1.00 | 0.24 | 0.64 | 0.50 | 0.27 | 0.23 | 0.037 (sequential 0.16) | 91 % / 94 % |
| 3 | 1.00 | 1.02 | 1.03 | 1.04 | 1.04 | 1.03 | 0.0093 (sequential 0.0090) | 3 % / 0 % |
| 4 | 1.01 | 1.20 | 2.09 | 2.90 | 4.41 | 6.24 | 105 (sequential 17) | 100 % / 100 % |

* Batching helps clearly only on PDN 4 (up to 6.2x). On PDN 1 it gives 1.2-1.6x at R >= 4; on PDN 3 nothing (~1.03x); on PDN 2 it is **slower** than sequential (0.23-0.64x at R >= 2; cause not investigated).
* PDN 3 at this target is almost never reached (0-25 % batched at small R, 0 % sequential), so its timings are fixed-budget runs, not time-to-target.
* Success rates differ between batched and sequential in some cells (e.g. PDN 2, R = 2: 50 % vs 100 %). The two modes use different RNG seeds (777 vs 777 + 1000 r in `bench_batching.py`), so these are not paired runs; this is the likely reason (assumption), not tested. The `efficiency` column is not interpreted here.
* Concurrent PDNs on CUDA streams (`pdns.csv`): sequential 115.3 s, streams 116.7 s, speed-up **0.99** (no gain); `same_results` = **False**. The per-PDN best costs were not stored, so which PDN differs is unknown. Probable cause (assumption, not tested): `_init_stage` calls `torch.manual_seed`, which seeds the one global CUDA generator that the four threads share, so the random streams are interleaved.
