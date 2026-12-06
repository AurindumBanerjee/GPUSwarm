# Idea 3: GPU-resident PSO and CUDA Graphs

Script: `bench_resident.py` (shared code in `../common/`).

Same PSO in modes host (decode on CPU), eager (all on GPU), graph (one CUDA graph per iteration), graph_c5 (stop flag every 5 iterations), eager_fused / eager_prune (fused kernel, auto thread/warp). host/eager/graph share the RNG: identical trajectories are checked, so time differences are overhead.

## Run

`python bench_resident.py --pdns ... [--swarms 50x15,100x40] [--level T2] [--runs 4]` (or `STEPS=e3 bash ../run_all.sh`)

## Outputs

out/e3_resident_pso/{runs.csv, summary.csv, identity.csv}

## Status

See `../STATUS.md`.


## Results (2026-12-06; **partial**: only PDN 1 is complete; no `summary.csv` / `identity.csv` written; numbers computed from `out/e3_resident_pso/results.jsonl`, rerun of 2026-12-04 13:27-13:29 IST)
What failed: the first attempt (2026-12-03) failed in `graph` mode at `gpu_pso.py:72` (index assignment during capture; fixed with `scatter_`, see `../STATUS.md`). After the fix the capture works for k <= 16 and PDN 1 completes. On PDN 2 the capture fails once a stage needs k >= 17 decaps: `torch.linalg.solve_ex` inside `torch_cost` raises `CUDA error: operation not permitted when stream is capturing` (reproduced stand-alone: k = 1 .. 16 capture OK, k = 17 fails). `run()` catches this, switches to eager, but the failed capture leaves the CUDA generator in capture state, so every later `torch.rand` raises "Offset increment outside graph capture" and the remaining modes of PDN 2 (and PDN 3/4, which were never reached) failed. Not fixed: graph mode with the torch evaluator cannot capture k >= 17; this needs a design decision (capture only k <= 16, or a capture-safe evaluator, and clean up after a failed capture).

PDN 1 (T2 target 0.05, BFULL, 4 runs per cell, mean ms per iteration; speed-up = host / mode):

| swarm | mode | ms/iter | x vs host | success |
|---|---|---|---|---|
| 50x15 | host | 2.32 | 1.00 | 4/4 |
| 50x15 | eager | 2.55 | 0.91 | 4/4 |
| 50x15 | graph | 6.20 | 0.38 | 4/4 |
| 50x15 | graph_c5 | 5.99 | 0.39 | 4/4 |
| 50x15 | eager_prune | 1.61 | 1.44 | 4/4 |
| 100x40 | host | 1.72 | 1.00 | 4/4 |
| 100x40 | eager | 2.07 | 0.83 | 4/4 |
| 100x40 | graph | 3.31 | 0.52 | 4/4 |
| 100x40 | graph_c5 | 3.21 | 0.54 | 4/4 |
| 100x40 | eager_fused | 1.42 | 1.22 | 4/4 |
| 100x40 | eager_prune | 1.40 | 1.23 | 4/4 |

(`eager_fused` at 50x15 is omitted: its mean, 6.3 ms/iter, is dominated by the first call, run 1 = 15.0 ms/iter, run 4 = 7.0, runs 2/3 = 1.6; compile warm-up was not separated.) The first-attempt `host` / `eager` records of PDN 1 are also in the file and pooled in the 8-run rows.
Graph replay is **slower** than host and eager here (0.38-0.54x host); the `graph` column reads `True` (no "capture failed"). Why graph replay is slower was not investigated.
Trajectory identity (host = eager = graph, same best cost to 1e-12 and same capacitor count): True for 8 of 8 PDN 1 cells (2 swarms x 4 runs); not checked for PDN 2-4.
PDN 2, 50x15: only `host` (32.8 ms/iter) and `eager` (34.6 ms/iter, 0.95x host) completed, 3 of 4 runs successful each; all other PDN 2 cells and PDN 3/4 produced errors or were not run.
`eager_fused` / `eager_prune` use `kernel='auto'`; given the e1 result (warp kernel slower than the thread kernel), they should be rerun with `FUSED_KSWITCH=48` once graph mode is settled.
