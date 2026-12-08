# e10: end-to-end search time under early stopping (no target) -- added 2026-12-08

Knowledge-base experiment: the paper is not changed yet. Replaces the target-based stop of e8/GPUAll by **early stopping**:
a run adds capacitors one at a time and stops after **6 capacitor counts in a row without a relative improvement > 0.1 %**
(AllCPU's PATIENCE / PATIENCE_TOL; now on every PDN, GPUAll used it on PDN 3/4 only). No target, no time limit.

| Part | Script | What |
|---|---|---|
| e10 CPU | `run_patience.py --role cpu` | AllCPU `solve`, one pinned single-thread process per run (28 at a time) |
| e10 GPU | `run_patience.py --role gpu` | GPUAll arms `woodbury_batch`, `fast`, `gpu_numpy` (in this order; gpu_numpy is slowest) |
| e10b | `../e7_fused_pso/bench_fused_pso.py --no-target --patience-tol 1e-3 --outname e10b_fused_patience` | GPU-resident PSO with torch / fused / fused_screen evaluators under the same stop rule (own PSO variant, c1 = c2 = 2.0) |
| compare | `compare_patience.py` | per-PDN table: time per run, evaluations, stop / best capacitor count, best cost, speed-up over CPU solve, identity |

All exact arms share AllCPU's PSO and seeds (runs 1-4, 50x15), so their trajectories are identical and only the time differs.
e9 (no stop rule at all, 10 seeds) gives the full peak-vs-capacitors curves; e10 gives the time of a search that stops by patience.

Outputs: `out/e10_patience/{<arm>/..., per_run.csv, table.csv, table.md, identity.csv}`, `out/e10b_fused_patience/{runs,summary,identity}.csv`.
Status: see `../STATUS.md`.
