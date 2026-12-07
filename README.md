# GPUSwarm

PSO implementation speed-up using GPU-based methodologies, and the decoupling-capacitor placement studies built on it.
Runs execute on the EEDept server (`/DATA/Aurindum/GPUSwarm`); this repository is the record of the code, run manifests, summaries
and plots. Raw outputs and data (`*.mat`) are not tracked.

## Layout

| path | what |
|---|---|
| `reference/` | **start here for new work**: base template script, run-folder creator `new_run.py`, and `output_style/` samples of every output file type (txt, log, csv, jsonl, png, json) |
| `runs/` | **one folder per run**: `runs/<experiment>/<run_id>/{code,output,logs,summary,plots}` + `run.sh`, `manifest.json`, `README.txt`; `runs/INDEX.md` lists them |
| `CPUTest/` | `SB.py`, `SB2.py`: CPU reference PSO (the algorithm the studies are checked against) |
| `DecapStudy/` | Exp 1: PSO grid over 5 scopes x bands, inversion-method timing, consistency checks (finished; results in `DecapStudy/results`) |
| `DecapStudy2/` | Exp 2: targets from Exp 1 floors (`derive_targets.py`, `targets.json`, `floor_pass.py`), per-band targets, noise flags |
| `PSO_SP/` | single-pass PSO on the MPHY package (5 rails + whole package) and the VDDQ DDR3 board |
| `Comparisons/` | warm-start comparison on the 21-port benchmark PDN (`warmstart_thresholds.py`, `warmstart_arms.py`) |
| `GPUBench.py`, `GPUBench2.py` | GPU (PyTorch) ports of ScratchBench; `GPUBench2.py` adds Woodbury / batched / pruned evaluation |
| `Data/` | `Reference/` (21-port benchmark PDN: `y2.mat`, `decaps.mat`, `freq2.mat`), `Decaps/`, `MPHY/`, `VDDQ_DDR3/`; READMEs tracked, `*.mat` ignored |
| `MinTime/` | older GPU timing result folders (legacy, tracked as they were); see its README |
| `PSO_REF21/`, `PSO_PCB28/` | PSO on the 21-port reference PDN (legacy vs Murata library) and on the 28-port PCB (ordering, baseline and full studies) |
| `ParallelStudy/`, `ParallelStudy2/` | CPU parallel timing study of the inversion methods on the 28-port PDN (allowance 14) and its rerun with allowance 27; see their READMEs |
| `VectorFitting/` | vector fitting of PDN/decap impedances (pole extraction, decap classification by SRF) |
| `experiments/` | first layout of the six GPU reformulation experiments (superseded by `GPUExperiments/`, kept for reference) |
| `GPUExperiments/` | current code of the GPU speed-up experiments: round 1 (`exp00`..`exp07`) and `round2/` (speed, search quality, validation); runs in `runs/gpu_experiments/` and `runs/gpu_round2/` |
| `AllCPU/` | the four-PDN CPU study (own copy of the core; `CPUParallel`, `CPUSerial`, `common`); no CPU result folders on the server (checked 2026-12-03) |
| `GPUAll/` | the AllCPU study on one GPU, six arms, plus greedy oracle and cost model; run completed 2026-11-14 03:36 IST (`GPUALL_DONE` in the log), see its README for results |
| `experiments/gpu_paper/` | GPU-paper experiments e0-e8 (baselines, fused kernels, layout/cache, GPU-resident PSO, batching, roofline, CPU throughput, time to target): complete 2026-12-07 except e3, parked at PDN 1-3 (CUDA-graph capture only for k <= 16). e7b two-pass screening vs plain fused kernel: 0.81x / 1.25x / 2.5x / 0.69x per evaluation on PDN 1-4. Details in its `STATUS.md`; paper tables in `out/paper/` |
| `post_run.py`, `post_run_out/` | post-run report (method tables, placement plots) for the 28-/21-port studies and its CSV/TXT output |
| `propose_thresholds.py`, `verify_constraints.py` | helper scripts: propose targets from full-budget runs; check placement/objective/stopping rules on result records |
| `run_queue*.sh`, `queue*.log` | sequential job queues of the early 28-/21-port studies and their logs (logs are not tracked) |
| `GPUBench*.py`, `Test.py` | GPU ports of ScratchBench (per the script headers) and a PyTorch GPU test script |
| `GIT_POLICY.md` | what is and is not versioned, and how commits move to the server |

The code folders (`DecapStudy*`, `PSO_SP`, `Comparisons`, `CPUTest`) hold the **current** source of each study. A **run** is a frozen
copy of the code together with everything it produced: results are always traced to `runs/<experiment>/<run_id>/code/`, never to
the current source.

## Current status (2026-12-03)

* **GPUAll study finished** (2026-11-13/14, `5g_murata`, 4 PDNs x 5 swarms x 6 arms, 3996 runs). Results and verification: `GPUAll/README.md`, `GPUAll/compare_5g_murata/summary.md`, `GPUAll/greedy_oracle/out_5g_murata/summary.md`, `GPUAll/cost_model/out/decision.md`.
* Headline (all from `GPUAll/compare_5g_murata/speedup.csv`, `summary.md`): the exact GPU arms are 39-65x (PDN 1), 19-114x (PDN 2), 636-1289x (PDN 3) and 973-1793x (PDN 4) faster than the plain GPU numpy arm (paired sums, two swarms each); on PDN 3 the GA arms reached the targets in 91 % of runs against 81 % for `fast` (the per-cell Fisher differences do not survive multiple-comparison correction).
* Open: no CPU (AllCPU) results exist on the server (checked 2026-12-03: `AllCPU/CPU*/out*` absent), so no paired GPU-vs-CPU speed-up; PDN 2 ports 17/21 are one electrical node (measured) but the physical reason is unknown; the cause of PDN 3/4 trajectory divergences (9 of 240) is unknown.
* The GPU is shared; runs are paused or killed whenever its owner needs it. `GPUAll/run_when_gpu_free.sh` waits for the GPU to be idle.

## Runs convention

```
runs/<experiment>/<run_id>/
    code/        exact copy of the code that ran (tracked)
    output/      raw results            (git-ignored)
    logs/        console / study logs   (git-ignored)
    summary/     tables, reports        (tracked)
    plots/       figures                (tracked)
    run.sh  manifest.json  README.txt   launcher, what/when/where (md5, git commit, env, times), question and result
```

* New run: `python reference/new_run.py --experiment E --id runNN_name --desc "..." --source path/to/script.py [--set 'KEY = v'] [--env K=V]`, then `bash runs/E/runNN_name/run.sh`. Details in `reference/README.md`.
* Never edit a copy that has produced results; a change is a new run with a new id.
* Runs before this convention (the five in `runs/INDEX.md` dated 2026-09-30 .. 2026-10-06) were **retrofitted**: code copied from the git commit that ran, outputs copied from their original folders (the originals were not moved).
* Code that predates the convention writes next to itself; for isolated runs make it read `RUN_DIR` (see `reference/template_experiment.py`).

## Working on the server

* Threads: BLAS/OMP pinned to 1 thread (set before numpy is imported); parallelism is particle threads (`STUDY_THREADS` / `THREADS`), at most one per physical core (32 on the server).
* Long jobs: `nohup setsid bash run.sh > logs/driver.log 2>&1 < /dev/null &`; use `taskset -c` to keep a job off the cores a timing run uses.
* The server cannot reach GitHub: code moves with `git bundle` (create on one side, `git fetch bundle`, `git merge --ff-only`).
* Data: `Data/**/*.mat` are not in git; copy them separately and check md5s.
