# e10: end-to-end search time under early stopping (no target) -- added 2026-12-08

Knowledge-base experiment: the paper is not changed yet. Replaces the target-based stop of e8/GPUAll by **early stopping**:
a run adds capacitors one at a time and stops after **6 capacitor counts in a row without a relative improvement > 0.1 %**
(AllCPU's PATIENCE / PATIENCE_TOL; now on every PDN, GPUAll used it on PDN 3/4 only). No target, no time limit.

| Part | Script | What |
|---|---|---|
| e10 CPU | `run_patience.py --role cpu` | AllCPU `solve`, one pinned single-thread process per run (up to 28 at a time; 15 of the 16 runs ran together) |
| e10 GPU | `run_patience.py --role gpu` | GPUAll arms `woodbury_batch`, `fast`, `gpu_numpy` (in this order; gpu_numpy is slowest) |
| e10b | `../e7_fused_pso/bench_fused_pso.py --no-target --patience-tol 1e-3 --outname e10b_fused_patience` | GPU-resident PSO with torch / fused / fused_screen evaluators under the same stop rule (own PSO variant, c1 = c2 = 2.0) |
| compare | `compare_patience.py` | per-PDN table: time per run, evaluations, stop / best capacitor count, best cost, speed-up over CPU solve, identity |

All arms share AllCPU's PSO and seeds (runs 1-4, 50x15). Their trajectories are meant to be identical; the exceptions are listed under Results.
e9 (no stop rule at all, 10 seeds) gives the full peak-vs-capacitors curves; e10 gives the time of a search that stops by patience.

Outputs: `out/e10_patience/{<arm>/..., per_run.csv, table.csv, table.md, identity.csv}`, `out/e10b_fused_patience/{runs,summary,identity}.csv`.
`supporting_codes/run_e10_gpu_rerun.sh` produced the GPU-arm results: the first queue run failed to import `gpuall_eval` (fixed in `run_patience.py`).
Status: see `../STATUS.md`.

## Results (2026-12-08): 50x15, 4 runs per PDN per arm, no errors in the final runs
Sources: `../out/paper/e10_{table.csv,table.md,per_run.csv,identity.csv}`, `../out/paper/e10b_{summary,identity}.csv`, `../out/paper/PAPER_RESULTS.md`.

### Time per run and speed-up over CPU solve
| PDN | CPU solve s: mean (min to max) | gpu_numpy | woodbury_batch | fast |
|---|---|---|---|---|
| 1 | 232 (127 to 282) | 5.5x | 43.6x | 91x |
| 2 | 537 (365 to 1013) | 6.7x | 96x | 218x |
| 3 | 5208 (3250 to 9393) | 4.7x | 352x | 786x |
| 4 | 12141 (11778 to 12381) | 4.5x | 123x | 261x |

PDN 4 speed-ups use runs 1, 2 and 4 (run 3 did different work, see below).
**CPU times are under load:** the CPU runs shared the machine with each other (and with e9). Only PDN 1 run 1 ran without the other CPU jobs: 9.4 ms per evaluation against 18.6 to 18.8 ms in PDN 1 runs 2-4. The speed-ups are therefore higher than against an unloaded CPU; by how much on PDN 2-4 was not measured.

### Identity against CPU solve (same evaluation count and best cost to 1e-9): 37 of 48
* PDN 1 and 3: 24/24.
* PDN 2: 4/12. The other 8 have the same evaluation count and differ by at most 1e-8 relative in best cost.
* PDN 4: 9/12. Run 3 diverges in all three GPU arms, which agree with each other. Curves are equal up to 24 capacitors; at 25 the CPU has 12.41420 ohm and the GPU 12.41970 ohm. The CPU run stops at 39 capacitors (29250 evaluations, best 12.348), the GPU runs at 29 (21750, best 12.418). Cause: a rounding-level tie (traced, see Checks).

### Where the runs stop and what they reach (CPU solve runs 1-4), against e9 (10 seeds, 50x15)
| PDN | stop capacitors | best: median (min to max) | e9 median: patience 6 / all counts | runs reaching targets |
|---|---|---|---|---|
| 1 | 18, 20, 17, 20 | 0.0424 (0.0406 to 0.0439) | 0.0435 / 0.0435 | T1 4/4, T2 4/4, T3 4/4 |
| 2 | 24, 8, 9, 8 | 143.6 (123.1 to 144.7) | 122.2 / 120.5 | T1 0/4, T2 1/4, T3 1/4, T4 1/4 |
| 3 | 32, 12, 10, 14 | 1.494 (1.462 to 1.662) | 1.493 / 1.439 | T1 0/4, T2 0/4, T3 3/4 |
| 4 | 38, 40, 39, 40 | 12.33 (11.46 to 13.12) | 11.48 / 10.47 | T1 4/4, T2 4/4, T3 4/4 |

PDN 1-3 in ohm, ohm, ratio; PDN 4 in ohm. PDN 2 runs 2-4 stop early at about 144 ohm, well above the e9 median.

### e10b: GPU-resident PSO (c1 = c2 = 2.0, at most 60 capacitors); compare only with itself
| PDN | fused vs torch | screening vs fused | screening vs torch | screened fraction | stop capacitors | best: median |
|---|---|---|---|---|---|---|
| 1 | 3.98x | 1.16x | 4.62x | 0.759 | 20, 17, 20, 20 | 0.0436 |
| 2 | 4.73x | 1.31x | 6.18x | 0.751 | 20, 21, 20, 16 | 125.4 |
| 3 | 4.36x | 1.45x | 6.32x | 0.754 | 11, 24, 19, 11 | 1.577 |
| 4 | 3.73x | 1.77x | 6.63x | 0.731 | 52, 40, 60, 44 | 10.88 |

PDN 4 run 3 stopped at the 60-capacitor limit, not by patience. Identity: 15/16; the exception is PDN 2 run 4 (torch against fused, 1.1e-8 relative, same evaluations); fused and screening agree in 16/16.
Screening is faster than plain fused on all four here, unlike e7b (slower on PDN 1 and 4); the runs differ in stop rule, and the reason was not profiled.

## Checks (2026-12-08)
**e9 against e10, seeds 1-4, 50x15** (`supporting_codes/check_e9_vs_e10.py`, `../out/paper/e10_vs_e9.csv`): e9's post-hoc patience-6 result equals e10's live `fast` and `woodbury_batch` runs in 16/16 each (stop count, best count, evaluations, best cost to 1e-9), so the post-hoc and live rules agree. Against `gpu_numpy` it is 13/16 and against `cpu_solve` 12/16: the PDN 2 differences are at most 7e-9 relative with equal counts, and the one real difference is PDN 4 run 3.

**PDN 4 run 3, CPU against GPU** (`supporting_codes/trace_divergence.py`, `../out/paper/e10_trace_pdn4_run3.json`): the first PSO comparison with a different outcome is at 25 capacitors, iteration 4, particle 4 (0-based), personal best. Two different placements have the same cost to rounding: CPU new - incumbent = -2.9e-16 relative (takes the new one), GPU +1.4e-16 (keeps the old one). Up to that point CPU and GPU costs agree to 4e-13 relative over every evaluation, and the replay reproduces the stored CPU curve exactly for counts 1-24. **A near-tie, not a real difference between the evaluators.** Method: rerun with `woodbury_batch`; `gpu_numpy` and `fast` end at the same result but were not traced.

**CPU rerun on an idle machine** (`supporting_codes/run_e10_cpu_clean.sh`, started 19:53): `out/e10_patience/cpu_clean/`, 16 runs, 4 at a time (2 per socket), starting at load 0.34. Clean speed-ups (`speedup_vs_cpu_clean`) are added when it finishes; the speed-ups above are still the under-load ones.
