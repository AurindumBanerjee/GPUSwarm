# e8: time to target, CPU LAPACK solve vs GPU (added 2026-12-07)

`run_cpu_ttt.py` runs AllCPU's own PSO with `solve` on the GPUAll cells (canonical band, all levels, 50x15, runs 1-4), one pinned single-thread process per job, 28 in parallel, resumable. Because GPUAll's exact arms use the same PSO and seeds, each CPU run is paired with the GPUAll runs of `gpu_numpy`, `woodbury_batch` and `fast` (identity checked).
`compare_ttt.py` builds the ISCAS-style table: mean time to target per (PDN, level) and arm, speed-up over CPU solve, plus the e7 GPU-resident arms (labelled `resident_*`, not paired).
Outputs: `out/e8_time_to_target/{cpu/..., ttt_table.csv, ttt_table.md, ttt_identity.csv}`. Run: `STEPS=e8,cmp bash ../run_paper.sh`.
Status: not run.
