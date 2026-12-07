# e8: time to target, CPU LAPACK solve vs GPU (added 2026-12-07)

`run_cpu_ttt.py` runs AllCPU's own PSO with `solve` on the GPUAll cells (canonical band, all levels, 50x15, runs 1-4), one pinned single-thread process per job, 28 in parallel, resumable. Because GPUAll's exact arms use the same PSO and seeds, each CPU run is paired with the GPUAll runs of `gpu_numpy`, `woodbury_batch` and `fast` (identity checked).
`compare_ttt.py` builds the ISCAS-style table: mean time to target per (PDN, level) and arm, speed-up over CPU solve, plus the e7 GPU-resident arms (labelled `resident_*`, not paired).
Outputs: `out/e8_time_to_target/{cpu/..., ttt_table.csv, ttt_table.md, ttt_identity.csv}`. Run: `STEPS=e8,cmp bash ../run_paper.sh`.
Status: complete (2026-12-07). **The paper uses the clean results directly below**; the section after them is the first, loaded run, kept for the record.

## Clean results (2026-12-07; `out/e8_time_to_target/{ttt_per_run.csv, ttt_table.csv, ttt_identity.csv}`, copies in `out/paper/e8_*`)
All 52 jobs, `E8_SUBDIR=cpu_clean`, no time cap (`TIME_LIMIT_S=1e9`), one thread per physical core, load < 2 at start. 43 runs come from the 09:50 run (28 jobs at a time, cores 2-15 and 18-31; the last of them ended by about 11:40). The other 9 (PDN 3 T1, T2, T3 run 3) were redone at 20:40 (9 at a time, cores 2-10; other users' CPU 5 %) because the first version lacked GPUAll's stop rule (`PATIENCE = 6` on PDN 3/4) and ran to all 68 capacitors; the discarded records are in `cpu_clean/.../pdn3/nopatience/` (they also overlapped another user's jobs, 12:00-15:00).

Mean seconds per run (4 runs); in brackets the speed-up of that GPUAll arm over the clean CPU solve. "hits" = runs reaching the target; **cells with 0 hits are time to stagnation / budget, not time to target**.

| PDN, level | hits | CPU solve | gpu_numpy | woodbury_batch | fast | identical |
|---|---|---|---|---|---|---|
| 1 T1 | 4/4 | 83.5 | 13.6 (6.1x) | 0.327 (255x) | 0.354 (236x) | 4/4 |
| 1 T2 | 4/4 | 56.5 | 9.31 (6.1x) | 0.186 (304x) | 0.247 (229x) | 4/4 |
| 1 T3 | 4/4 | 34.4 | 5.59 (6.2x) | 0.120 (288x) | 0.139 (247x) | 4/4 |
| 2 T1 | 0/4 | 1010 | 176 (5.7x) | 22.3 (45x) | 8.18 (123x) | 3/4 |
| 2 T2 | 4/4 | 656 | 107 (6.1x) | 5.81 (113x) | 2.68 (244x) | 3/4 |
| 2 T3 | 4/4 | 594 | 88.1 (6.7x) | 4.58 (130x) | 2.11 (281x) | 3/4 |
| 2 T4 | 4/4 | 444 | 66.4 (6.7x) | 2.09 (212x) | 1.12 (396x) | 0/4 |
| 3 T1 | 0/4 | 5074 | 1096 (4.6x) | 14.9 (341x) | 6.32 (803x) | 4/4 |
| 3 T2 | 0/4 | 5080 | 1094 (4.6x) | 14.8 (343x) | 6.30 (807x) | 4/4 |
| 3 T3 | 3/4 | 3241 | 616 (5.3x) | 3.91 (829x) | 1.93 (1681x) | 4/4 |
| 4 T1 | 4/4 | 1484 | 284 (5.2x) | 0.306 (4852x) | 0.283 (5246x) | 4/4 |
| 4 T2 | 4/4 | 277 | 51.9 (5.3x) | 0.044 (6300x) | 0.047 (5880x) | 4/4 |
| 4 T3 | 4/4 | 54.9 | 9.64 (5.7x) | 0.008 (6496x) | 0.011 (5185x) | 4/4 |

* **Identity (same evaluations and best cost to 1e-9): 45/52**; PDN 1, 3, 4 are identical in every run. All 7 exceptions are PDN 2: run 4 diverges at all four levels (different evaluation counts); T4 runs 1-3 have equal evaluations and best costs 1e-9 to 2e-8 apart (ill-conditioned board, see e0 and `GPUAll/PDN2_NOTES.md`).
* Measured / estimate (GPUAll evaluations x e0 cost), median per PDN: 1.29, 1.38, 1.06, 1.16. e0 timed one placement at a time on an idle machine; the clean runs had up to 28 jobs sharing memory bandwidth (likely cause, not measured). Footnote: the single solo cell (PDN 1 T1 run 1, 49.8 s) was below its estimate (64.8 s), so **the clean times are for one core of a fully loaded 28-core machine**, not for a solo process.
* The speed-ups mix evaluation speed with algorithm changes: `woodbury_batch` and `fast` use a different evaluation method from the CPU solve (Woodbury, batching, pruning), and PDN 4's very large factors come from that.

## Results (2026-12-07; run 2026-12-06 23:32 -> 2026-12-07 00:27 IST, 3314 s; `out/e8_time_to_target/{ttt_table.csv,ttt_table.md,ttt_identity.csv,ttt_clean_estimate.csv}`)
52 CPU solve jobs (AllCPU PSO, 50x15, canonical band, 4 runs x levels), single-thread, pinned to the first threads of physical cores 18-31 (socket 1), 14 at a time. **Shared machine: load average (1 min) 31.0 mean / 42.4 max during the run (55 samples), the other user's jobs at ~1560 % CPU; in a 60 s sample taken just before the run every physical core had a hyper-thread sibling 33-40 % busy with their work** (`logs/e8_context.txt`, `logs/load_during_run.log`). All measured CPU times below are therefore **"shared, load ~31"** and about 1.2-1.5x slower than clean (see the calibration at the end). The run order was fixed at 23:32 (longest PDN first); 5 PDN 1 jobs from a first start are kept.

**Identity with GPUAll gpu_numpy (same evaluations and best cost):**
* **11 of the 52 CPU runs were stopped by AllCPU's default 1800 s wall limit** (`TIME_LIMIT_S`, `AllCPU/common/allcpu_core.py:89`, not overridden by e8): 10 on PDN 3 (T1 runs 1-4, T2 runs 1-4, T3 runs 1 and 3) and 1 on PDN 4 (T1 run 4). They stopped after 2978-3700 evaluations while the GPUAll runs continued to 7500-24000. These pairs say nothing about identity and their measured "time" is the limit, not a time to target. (Fix, not run: `TIME_LIMIT_S` large.)
* Of the **41 remaining pairs, 37 have the same evaluation count and 34 are identical** (same evaluations, same success, relative best cost <= 1e-9): PDN 1 12/12, PDN 3 2/2, PDN 4 11/11, **PDN 2 9/16**. The PDN 2 differences (as expected for that board, cf. GPUAll): run 4 diverges at every level (T1 with a different outcome, rel. best 2.5e-2; T2 4.1e-5; T3 3.9e-2; T4 7.7e-3, evaluation counts differ), and T4 runs 1-3 have equal evaluations but relative best cost 1.3e-9 .. 2.3e-8.

**Mean time per run (s)**; CPU measured = shared, load ~31 (PDN 3 values are the 1800 s limit, not times to target); clean estimate = GPUAll gpu_numpy evaluations x e0's clean CPU solve cost per evaluation (see below); GPU columns from GPUAll (clean runs):

| PDN | level | CPU solve measured | CPU solve clean estimate | gpu_numpy | woodbury_batch | fast |
|---|---|---|---|---|---|---|
| 1 | T1 | 94.7 | 62.3 | 13.6 | 0.327 | 0.354 |
| 1 | T2 | 61.8 | 44.3 | 9.31 | 0.186 | 0.247 |
| 1 | T3 | 35.8 | 26.6 | 5.59 | 0.120 | 0.139 |
| 2 | T1 | 1151 | 810 | 176 | 22.3 | 8.18 |
| 2 | T2 | 769 | 507 | 107 | 5.81 | 2.68 |
| 2 | T3 | 647 | 425 | 88.1 | 4.58 | 2.11 |
| 2 | T4 | 501 | 332 | 66.4 | 2.09 | 1.12 |
| 3 | T1 | 1813 (limit) | 5081 | 1096 | 14.9 | 6.32 |
| 3 | T2 | 1807 (limit) | 5081 | 1094 | 14.8 | 6.30 |
| 3 | T3 | 1698 | 2860 | 616 | 3.91 | 1.93 |
| 4 | T1 | 1391 | 1362 | 284 | 0.306 | 0.283 |
| 4 | T2 | 294 | 239 | 51.9 | 0.044 | 0.047 |
| 4 | T3 | 61.0 | 47.1 | 9.64 | 0.008 | 0.011 |

Against the clean estimate the GPU arms are: gpu_numpy 4.6-4.8x faster than CPU solve (T1: 62.3/13.6 etc.), woodbury_batch 190x / 36x / 342x / 4450x (PDN 1-4 at T1), fast 176x / 99x / 804x / 4810x (T1).

**Clean-estimate check (decision 2026-12-06; the one clean cell asked for).** pdn1 T1 run 1 re-run alone on the idle machine (2026-12-07 09:17, load 0.13, pinned to CPU 20, own output folder, `logs/e8_clean_cell.txt`): **49.76 s, 5304 evaluations (9.38 ms per evaluation)**, identical evaluations to GPUAll. The estimate for the same run was **64.8 s (30 % too high)**; the loaded measurement was 94.2 s (1.89x the clean time). So the e0-based estimate is conservative for PDN 1: e0's `cpu_solve` costs 10.7-12.8 ms per evaluation at k = 1..16 against 9.38 ms inside the PSO (why was not investigated). **Only this one cell was checked; PDN 2-4 are unvalidated.** Per-evaluation cost under load from each run's own evaluation count: 16.6-21.2 / 59-72 / 484-588 / 496-642 ms (PDN 1-4) against e0's clean 11.6 / 40.3 / 398 / 454 ms (1.5x / 1.5x / 1.2x / 1.2x).
