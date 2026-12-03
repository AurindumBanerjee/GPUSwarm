# ParallelStudy2

Same as `../ParallelStudy` for the 28-port full-board PDN (`numpy`, `solve`, `sm`, `iterative`; 50x15 and 100x40; targets 140/130/125/120 ohm; 4 runs; same seeds and warm start), but the decap allowance is **not** limited to 14: it is N-1 = 27 (every pad except the observation port). The 21-port PDN already allows N-1 = 20, so it is not rerun.

| file | role |
|---|---|
| `run_methods2.py` | driver: one process per run, pinned to its own physical core (8 cores; the other pool keeps serving study 1's pure_python jobs), longest job first. `--dry` plans, `--validate` checks the setup without writing study output |
| `compare_with_study1.py` | run-by-run comparison with study 1: writes `compare_runs.csv` and `compare_report.txt` |
| `manifest_methods2.jsonl`, `out/`, `logs/` | manifest (tracked), raw outputs and logs (not tracked) |

A run stops at the first stage that reaches the target, so every run that hit within 14 caps in study 1 must reproduce exactly (control); only previously missed runs (and runs that hit at exactly 14) can go further.

## Result (`compare_report.txt`)
First lines of the report: 128 runs compared; controls 111, all 111 reproduced; previously missed 17, of which 12 now hit. (Capacitor counts of the extra hits are listed run by run in `compare_report.txt`; not summarised here.)

## Status
`compare_report.txt` was last changed in the commit of 2026-10-26. Whether anything is still running was not checked. Code is kept as it ran.
