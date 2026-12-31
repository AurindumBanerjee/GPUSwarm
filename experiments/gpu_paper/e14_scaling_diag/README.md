# e14: why one search on many CPU cores stays below the particle ceiling (rewritten 2026-12-31)

e12: one search on 32 cores is about 9-12x faster than on one (50x15), the particle ceiling is 25x.

**Main suspicion, from the code:** the production evaluation copies the whole admittance stack (F x n x n complex) for every
candidate: about 10, 35, 250 and 293 MB on PDN 1-4. That is far more than a core's private cache, and on PDN 2-4 more than a
socket's shared cache, so the cores may be waiting for memory. This is a hypothesis; the experiment can reject it.

## Two kinds of evidence
1. **Core-time budget** (`--part search`). W cores x search time is split without remainder into useful work, slower evaluations,
   uneven shares, stragglers, communication and the serial swarm update (`budget.csv`). It says *where* the time goes.
2. **Controlled changes.** One suspected cause is removed at a time. If the speedup recovers, that cause was real; if not, it was not.

| # | Hypothesis | Test | Supported if |
|---|---|---|---|
| H1 | Lower clock with many busy cores | `resident`: repeated solves of one small block in private cache; sampled MHz | these solves slow down with W too |
| H2 | Memory bandwidth / shared cache | `triad` (memory only), time of each evaluation stage, `blocked` (same solves, 16 frequencies at a time, small working set) | evaluation slows down more than `resident`, `triad` total saturates at the same W, and `blocked` recovers the scaling |
| H3 | Page faults from allocating large arrays each time | kernel-time share; `reuse` (allocator keeps the memory) | kernel share grows with W and `reuse` recovers scaling |
| H4 | One socket fills up (the 8 to 16 plateau) | cores packed on one socket or alternating | alternating is faster at the same W |
| H5 | Matrix stored on the other socket | `remote`: matrix loaded from the other socket | `remote` is slower; by itself it does not explain e12, whose workers load their own copy locally |
| H6 | Uneven shares | budget; swarm of 64 particles, which divides evenly over 16 and 32 cores | 64 particles are more efficient than 50 |
| H7 | Waiting for the slowest core | budget; `dynamic` (one particle at a time) | `dynamic` is faster |
| H8 | Sending particles, collecting costs | budget | large share, growing with W |
| H9 | Serial swarm update | budget | large share, growing with W |
| H10 | Main process shares core 0 with a worker | `main_free` (own core; at 32 cores the second thread of core 0) | `main_free` is faster |
| H12 | Other users or processes | involuntary context switches, load log | many switches, or load above our own |

Also recorded: transparent huge pages, governor, cache sizes, BLAS threads (`machine.json`); hardware counters if `perf` is allowed.

## Rules for reading it
* Compare a difference with `s_per_op_spread` and the repeats before calling it an effect.
* `blocked` and `base` must give the same search (`same_search`). A faster `blocked` at 1 core also changes the CPU baseline: report
  absolute times (`time static / 'blocked'`), not only the speedup.
* `resident` also contains any limit private to a core, so H1 needs the MHz column to agree.
* The hypotheses are not exclusive, and their effects need not add up.

Run: `bash e14_scaling_diag/run_e14.sh` (see its header; `STEPS=pilot` first).
Outputs in `out/e14_scaling_diag/`: `free_summary.csv`, `budget.csv`, `hypotheses.csv`, `diag.png`, raw `free.jsonl`, `search.jsonl`.
Tested on two synthetic boards only (2-core machine): evaluation variants bit-identical, budget closes, same search in every variant.
