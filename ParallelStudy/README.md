# ParallelStudy

CPU timing study of the matrix-inversion methods inside the PSO fitness, with pinned single-thread jobs (BLAS = 1 thread) so that the methods can be compared under load.
PDNs: `pcb28full` (28-port full board, decap allowance 14) and `ref21` (21-port reference); swarms 50x15 and 100x40; targets 140/130/125/120 ohm (28-port); 4 runs per target with the same seeds and warm start for every method.

| script | role |
|---|---|
| `run_methods.py`, `run_methods_rest.py` | methods `numpy`, `solve`, `sm` (Sherman-Morrison), `iterative`: 8 single-thread jobs pinned to physical cores |
| `run_pure.py` | `pure_python` reference: 16 single-thread jobs on disjoint physical cores (very slow, ~1e5 s per run) |
| `short_baseline.py` | short idle `pure_python` baseline: times 20 evaluations per PDN/swarm on one pinned core and runs one short complete run alone (`out/short_baseline/timing.json`) |
| `idle_reference.py` | idle-machine reference: pauses the pure_python jobs (SIGSTOP), runs one job at a time on one pinned core, resumes them, and records the pause in `manifest_pure.jsonl` |
| `report.py` | builds `report.txt`, `report_methods.csv`, `report_pure.csv`, `report_slowdown_methods.csv` and the post-run placement plots |

Outputs: `out/<pdn>_<swarm>/...` (raw, not tracked), `manifest_*.jsonl` (job manifests), `logs/` (not tracked).

## Result (see `report.txt`)
On `pcb28full` 50x15, relative to `numpy` (time to target, successful runs): `solve` about 1.5-1.6x faster, `sm` about 0.43-0.50x and `iterative` about 0.53x (slower). `pure_python` needs ~6.7e4-1.1e5 s per hit against 6e2-8e2 s for `numpy`.
Study 2 (`../ParallelStudy2/`) repeats the 28-port part with allowance 27.

## Status
Finished (last report committed 2026-11-01). Code kept as it ran; do not edit it, make a new run folder for new experiments (`../reference/`).
