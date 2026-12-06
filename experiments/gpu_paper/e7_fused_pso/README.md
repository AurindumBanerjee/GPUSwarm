# e7: fused kernel inside the complete search (added 2026-12-07)

Script: `bench_fused_pso.py`. GPU-resident PSO (eager) with three evaluators on identical trajectories (same seeds): `torch` (batched Woodbury), `fused` (thread kernel for every k), `fused_prune` (+ in-kernel early exit vs pbest).
Per PDN (canonical band), all levels, swarms 50x15 and 100x40, 4 runs: time to target, ms per evaluation, speed-up vs torch, pruned fraction (share of evaluations that cannot improve the particle's best; explains when pruning pays), identity of trajectories.
Outputs: `out/e7_fused_pso/{runs.csv, summary.csv, identity.csv}`. Run: `STEPS=e7 bash ../run_paper.sh`.
Status: not run.
