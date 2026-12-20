# e12_cpu_scaling — PSO wall time vs CPU cores (1, 2, 4, 8, 16, 32)

One full early-stopping PSO run (LAPACK solve, 50x15, canonical band) per PDN at each core count.
W>1 splits each iteration's 50 particles over W pinned single-thread worker processes; trajectory is
identical to W=1 (checked: same_trajectory column). Speedup = wall(1)/wall(W), efficiency = speedup/W.

    PYTHONUTF8=1 $PY experiments/gpu_paper/e12_cpu_scaling/run_cpu_scaling.py --runs 1

Needs an otherwise idle CPU (cores 0..31, one per physical core; pass --cores if hyperthread numbering differs).
Rough cost for run 1 on all PDNs: ~2x the single-core time per PDN (1 + 1/2 + 1/4 + ...) ~ 8-9 h, mostly PDN 4.
Resumable. Outputs out/e12_cpu_scaling/{results.jsonl, scaling.csv, speedup.png}.
