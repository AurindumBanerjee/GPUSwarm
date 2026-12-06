# e6: multi-core CPU throughput vs GPU throughput (added 2026-12-07)

Script: `bench_cpu_throughput.py`. Answers the draft's claim that a 32-core CPU running the LAPACK solve out-throughputs a GPU running the full inverse.
CPU: W = 1, 2, 4, ..., 32 pinned single-thread processes, each scoring random placements (k = 8) with AllCPU `solve` and `numpy` for 60 s; evaluations/s summed.
GPU (same PDN, k): gpu_numpy (one placement per call), batched Woodbury and fused thread kernel (B = 50, 200), fused with early exit (half pruned).
Outputs: `out/e6_cpu_throughput/{throughput.csv, throughput.png, results.jsonl}`. Run: `STEPS=e6 bash ../run_paper.sh`.
Status: not run. See `../STATUS.md`.
