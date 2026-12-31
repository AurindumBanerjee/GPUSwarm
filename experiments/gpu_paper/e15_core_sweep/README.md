# e15: CPU core sweep in steps of 2 (added 2026-12-31)

One search on W = 1, 2, 4, 6, ..., 32 cores; PDN 1-4, 50x15, first 6 capacitor counts, 3 repeats in random order.

* The particle ceiling is a staircase for 50 particles: 10x at 10-12 cores, 12.5x at 14-16, 16.7x at 18-24, 25x at 26-32. Powers of 2
  hide this. If uneven shares set the speedup, the measured curve follows these steps.
* The socket boundary is between 16 and 18 cores. If a full socket is the limit, the curve is flat before it and rises after it.
* **Timing differs from e12:** only the search is timed. e12's `wall_s` also contained the plots written after each search
  (1.3-5.7 s), which made PDN 1 on 32 cores look slower (8.2x instead of 9.0x).

Run: through `e14_scaling_diag/run_e14.sh`. Full searches: `--max-caps 0`. Bigger swarm: `--swarm 200x40`.
Outputs in `out/e15_core_sweep/`: `sweep.csv`, `sweep_50x15_c6.png`, raw `results.jsonl`. Shared code: `common/cpu_scaling_lib.py`.
