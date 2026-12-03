# ParallelStudy2

Same as `../ParallelStudy` for the 28-port full-board PDN (`numpy`, `solve`, `sm`, `iterative`; 50x15 and 100x40; targets 140/130/125/120 ohm; 4 runs; same seeds and warm start), but the decap allowance is **not** limited to 14: it is N-1 = 27 (every pad except the observation port). The 21-port PDN already allows N-1 = 20, so it is not rerun.

| file | role |
|---|---|
| `run_methods2.py` | driver: one process per run, pinned to its own physical core (8 cores; the other pool keeps serving study 1's pure_python jobs), longest job first. `--dry` plans, `--validate` checks the setup without writing study output |
| `compare_with_study1.py` | run-by-run comparison with study 1: writes `compare_runs.csv` and `compare_report.txt` |
| `manifest_methods2.jsonl`, `out/`, `logs/` | manifest (tracked), raw outputs and logs (not tracked) |

A run stops at the first stage that reaches the target, so every run that hit within 14 caps in study 1 must reproduce exactly (control); only previously missed runs (and runs that hit at exactly 14) can go further.

## Result (`compare_report.txt`)
128 runs compared; of 111 controls all 111 reproduced exactly (same evaluations, caps, peak); of 17 runs that missed in study 1, 12 now reach the target with 15-26 capacitors.

## Status
Finished. Code kept as it ran.
