# Idea 3: GPU-resident PSO and CUDA Graphs

Script: `bench_resident.py` (shared code in `../common/`).

Same PSO in modes host (decode on CPU), eager (all on GPU), graph (one CUDA graph per iteration), graph_c5 (stop flag every 5 iterations), eager_fused / eager_prune (fused kernel, auto thread/warp). host/eager/graph share the RNG: identical trajectories are checked, so time differences are overhead.

## Run

`python bench_resident.py --pdns ... [--swarms 50x15,100x40] [--level T2] [--runs 4]` (or `STEPS=e3 bash ../run_all.sh`)

## Outputs

out/e3_resident_pso/{runs.csv, summary.csv, identity.csv}

## Status

See `../STATUS.md`.

## Results (2026-12-06; **PDN 1-3 only**; run 2026-12-06 20:23-22:37 IST; computed from `out/e3_resident_pso/results.jsonl`, the script crashed before writing `summary.csv` / `identity.csv`)
What happened: the first attempts (2026-12-03/04) failed in graph mode (`gpu_pso.py:72` index assignment during capture, fixed with `scatter_`; then `torch.linalg.solve_ex` is not capturable for k >= 17, reproduced stand-alone on PDN 2, and a failed capture breaks the random generator). Now graph mode with the torch evaluator runs stages with k > 16 eagerly (`GRAPH_KMAX_TORCH = 16`; the `graph` column then reads "eager for k>16 (torch solve not capturable)"), so **graph replay is used only for k <= 16**. `FUSED_KSWITCH=48`: `eager_fused` / `eager_prune` use the thread kernel at every k (e1: no crossover).
PDN 4 was not run: at 22:37 the script ran out of GPU memory while building the PDN 4 setup (`gpuall_eval.py:52`, 55 MiB free); two `llama-server` processes of another user held 14.8 GB (started about 22:35; not touched).
144 records (3 PDNs x 2 swarms x 6 modes x 4 runs), 0 errors. Median ms per iteration over the 4 runs; x = host / mode; success = runs reaching the target (same for every mode in a cell).

| PDN | swarm | success | host ms | eager x | graph x | graph_c5 x | eager_fused x | eager_prune x |
|---|---|---|---|---|---|---|---|---|
| 1 | 50x15 | 4/4 | 1.87 | 0.78 | 0.30 | 0.30 | 1.05 | 1.13 |
| 1 | 100x40 | 4/4 | 1.75 | 0.85 | 0.53 | 0.53 | 1.25 | 1.26 |
| 2 | 50x15 | 3/4 | 28.0 | 0.95 | 0.79 | 0.79 | 4.63 | 4.64 |
| 2 | 100x40 | 4/4 | 7.13 | 0.93 | 0.76 | 0.76 | 3.50 | 3.51 |
| 3 | 50x15 | 0/4 | 183 | 0.99 | 0.97 | 0.97 | 3.81 | 3.82 |
| 3 | 100x40 | 3/4 | 244 | 1.02 | 1.01 | 1.00 | 4.26 | 3.56 |

* Trajectory identity: host, eager and graph have the same best cost (1e-12 relative), the same number of evaluations and the same final capacitor count in **24 of 24** cells (3 PDNs x 2 swarms x 4 runs).
* Graph replay is never faster than host here (0.30-1.01x), because it applies only to k <= 16 and the cost is dominated by the larger k on PDN 2/3; even on PDN 1 (all k <= 16) it is slower (0.30-0.53x). Why was not investigated.
* The fused evaluator is the useful part: 3.5-4.6x host on PDN 2 and 3.8-4.3x on PDN 3. Early-exit pruning adds nothing on PDN 2 (equal) and is slower than plain fused on PDN 3 100x40 (3.56x vs 4.26x); 1.0-1.1x better on PDN 1.
* PDN 3 50x15 never reached its target (0/4): its timings are fixed-budget runs (40 capacitors), not time-to-target. `ms/iter` is the comparison metric.

## Final status (2026-12-07): parked
e3 stays parked at PDN 1-3 and graph replay for k <= 16. The limit is `torch.linalg.solve_ex`, which cannot be captured in a CUDA graph for k >= 17 (see above); the fused evaluator avoids that solve, but graph replay never beat host-driven iterations in the measured cells (0.30-1.01x), so no further work is planned here. PDN 4 was not run in e3 (the GPU memory was taken by another user's jobs); it is superseded by e7, which runs the fused kernel inside the same GPU PSO on PDN 1-4 (`../e7_fused_pso/`, whose README also holds the e7b screening results).
