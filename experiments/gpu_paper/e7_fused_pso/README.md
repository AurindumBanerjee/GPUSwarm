# e7: fused kernel inside the complete search (added 2026-12-07)

Script: `bench_fused_pso.py`. GPU-resident PSO (eager) with three evaluators on identical trajectories (same seeds): `torch` (batched Woodbury), `fused` (thread kernel for every k), `fused_prune` (+ in-kernel early exit vs pbest).
Per PDN (canonical band), all levels, swarms 50x15 and 100x40, 4 runs: time to target, ms per evaluation, speed-up vs torch, pruned fraction (share of evaluations that cannot improve the particle's best; explains when pruning pays), identity of trajectories.
Outputs: `out/e7_fused_pso/{runs.csv, summary.csv, identity.csv}`. Run: `STEPS=e7 bash ../run_paper.sh`.
Status: not run.


## Results (2026-12-07; run 2026-12-07 04:18-06:17 IST, 7125 s, `FUSED_KSWITCH=1000` = thread kernel at every k; `out/e7_fused_pso/{summary.csv,identity.csv,runs.csv}`)
Conditions: GPU free of other users (started by the waiter at 0 GPU processes); load 1.1 mean, 7.3 max (the high values are the first minutes, the tail of e6; other users' CPU 6 %). 4 runs per cell, GPU-resident PSO of e3 with the three evaluators; `ms_per_eval` = wall time / evaluations; speed-up = torch ms per evaluation / evaluator ms per evaluation.

| PDN | swarms | fused x torch | fused_prune x torch | pruned fraction | success (runs hitting the target) |
|---|---|---|---|---|---|
| 1 | 50x15 / 100x40 | 1.22-2.96 / 1.24-1.76 | 0.70-3.44 / 1.25-1.77 | 0.73-0.75 / 0.85-0.86 | 50x15 T1 0.75, all others 1.0 |
| 2 | 50x15 / 100x40 | 3.39-4.52 / 2.80-4.45 | 3.40-4.52 / 2.82-4.45 | 0.74-0.76 / 0.85-0.86 | 50x15 T1 0.25, T2 0.75; others 1.0 |
| 3 | 50x15 / 100x40 | 3.87-4.01 / 4.05-4.15 | 3.88-4.01 / 4.05-4.16 | 0.76 / 0.85-0.88 | 50x15 T1, T2 0; 100x40 T1 0, T2 0.75; T3 1.0 |
| 4 | 50x15 / 100x40 | 3.26-3.66 / 3.32-3.96 | 3.29-3.70 / 3.37-3.98 | 0.17-0.70 / 0.06-0.83 | all 1.0 |

(ranges over the levels T1-T3 / T1-T4; per-cell values in `summary.csv`.)
* **Identity: 95 of 104 cells have identical torch / fused / fused_prune trajectories; all 9 exceptions are PDN 2** (100x40: T1 runs 2, 3; T2 run 1; T3 runs 1, 2; 50x15: T1, T2, T3, T4 run 4). PDN 1, 3, 4: 92 of 92 identical. In the exceptions inspected the best cost and evaluation count agree at the printed precision (e.g. 120 / 52200 evaluations / 14 caps for all three); the difference is at PDN 2's accuracy level (e1: fused vs torch up to 3.6e-8), consistent with its conditioning, not tested further.
* **Fused thread kernel inside the PSO: 2.8-4.5x over torch on PDN 2-4** (3.3-4.5x on PDN 3/4 at most levels), 1.2-3.0x on PDN 1.
* **In-kernel pruning gives no consistent time saving although 73-88 % of the entries are pruned** (PDN 1-3 T1/T2): fused_prune equals fused to within about 3 % except two PDN 1 50x15 cells (T1 3.44 vs 2.96; T3 0.70 vs 1.22, a ~0.13 s run where one-off start-up costs may dominate: hypothesis, not tested). The expected "low pruned fraction on PDN 1/4, higher on PDN 2/3" is **not** what was measured: PDN 1 prunes 73-86 %; PDN 4 is low (6-17 %) only where the target is reached with one capacitor (350-500 evaluations, T3).
* PDN 3 at T1 and T2 mostly does not reach the target within the 40-capacitor budget (success 0 / 0.75); its times are fixed-budget runs.

## e7b: two-pass screening, `fused_screen` (2026-12-07, run 20:40 onwards; `out/e7b_fused_screen/{summary,identity,runs}.csv`)
Why: in `fused_prune` all threads of a placement start together and read the shared peak once, before any thread has written it, so they rarely exit early (hypothesis consistent with e7: 73-88 % prunable, no gain; not instrumented). `Fused.screened_cost(m, p, pbest)` instead runs the fused kernel on a frequency subset (every 16th band point, band ends, 16 highest local maxima of the bare PDN, plus the argmax frequency of every full evaluation) and the full band only where that lower bound is below `pbest`.
Conditions: GPU free, other users' CPU 5 % on average; the host process pinned to core 0 while 9 e8 CPU jobs (later fewer) ran on cores 2-10. All kernels are compiled before timing. Same settings as e7 (4 runs per cell, swarms 50x15 and 100x40). Command: `bench_fused_pso.py --evaluators torch,fused,fused_screen --outname e7b_fused_screen`.

ms per evaluation (total wall / total evaluations over all levels and both swarms):

| PDN | torch | fused | fused_screen | screen vs fused | screen vs torch | screened fraction |
|---|---|---|---|---|---|---|
| 1 | 0.0598 | 0.0286 | 0.0352 | 0.81x | 1.70x | 80 % |
| 2 | 0.314 | 0.0729 | 0.0586 | 1.25x | 5.36x | 80 % |
| 3 | 3.57 | 0.808 | 0.319 | **2.53x** | **11.2x** | 81 % |
| 4 | 0.0608 | 0.0174 | 0.0254 | 0.69x | 2.40x | 47 % |

* Per cell (PDN, swarm, level), screen vs fused spans 0.69-0.98x (PDN 1), 0.75-1.56x (PDN 2), 0.79-2.81x (PDN 3), 0.68-0.69x (PDN 4): screening pays on PDN 3 (large N, five observation ports, long searches) and part of PDN 2, and costs time on PDN 1 and 4 (likely the second kernel launch and two host syncs per iteration; not profiled).
* Identity: `fused_screen` equals `fused` bit for bit (best cost and evaluations) in **104/104** runs. Against `torch` 95/104 agree (1e-9 relative); the 9 exceptions are all PDN 2, differ by 1e-9 to 1.3e-8 in best cost and are the same ones plain `fused` shows.
* Unit check of the bound: `supporting_codes/test_screened_cost.py`, 48/48 cases (run before the final version added `reset_screen()`).
* `out/e7b_fused_screen_cold/` is the first run (09:55): kernels compiled inside the timed runs, mostly charged to `fused`. **Do not use its timings.** The e7 numbers above come from the first e7 code, which loaded the kernel anew in every run, so compare evaluators within one table, not across e7 and e7b.
