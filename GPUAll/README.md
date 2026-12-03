# GPUAll -- the AllCPU study on one GPU, as a comparative study of separate arms

Uses **AllCPU unchanged** (`../AllCPU/common`: the four PDNs over their own ranges, bands, floor-based levels, 5 swarm configurations,
20 % warm start, patience, records, plots). GPUAll only adds GPU fitness and new search arms, so every result is directly comparable
with AllCPU's CPU runs. Data configuration as AllCPU: `ALLCPU_GRID=5g`, `ALLCPU_LIB=murata` (default). PDN 3/4 need `AllCPU/data_built`.

## Arms

| group | arm | what it is | compare on |
|---|---|---|---|
| exact (identical trajectory to CPU numpy) | `gpu_numpy` | full N x N inverse per placement on the GPU (only on `--numpy-swarms`, default 50x15,100x40) | speed reference |
| | `woodbury_batch` | multi-port Woodbury (k x k solve, all observation ports, all bands), whole swarm per GPU call | speed |
| | `fast` | woodbury_batch + per-run placement cache + exact lower-bound pruning against pbest | speed |
| search (exact scores) | `pso_polish` | AllCPU's PSO + gradient polish of the stage best (R-L-C relaxation, Adam, snap to real parts, exact sweep) | success, caps, best |
| | `ga` | genetic algorithm with the PSO's staging, seeding, warm start, budget, stop rule and patience | success, caps, best |
| | `ga_polish` | ga + polish | success, caps, best |

Separate studies: `greedy_oracle/` (exact best single capacitor over every part x pad, forward + 1-swap refinement, deterministic) and
`cost_model/` (measured + fitted cost per evaluation vs N, k, F, n_obs, swarm; leave-one-N-out validation; decision rule per PDN).

## Files

| file | role |
|---|---|
| `gpuall_eval.py` | GpuEval (multi-port Woodbury, gpu_numpy), GpuPool (batched / fast), dispatcher into allcpu_core, verify |
| `gpuall_search.py` | pso_polish / ga / ga_polish (AllCPU record format), R-L-C fit, Polisher |
| `run_gpuall.py` | driver: `--floor` (PDN 3/4 floors, AllCPU's floor rule) and the study (resumable) |
| `compare_gpuall.py` | summary, trajectory identity, paired speed-ups (vs gpu_numpy and AllCPU cpu_numpy / cpu_solve), Fisher tests, plots |
| `greedy_oracle/greedy_oracle.py`, `cost_model/cost_model.py` | the two separate studies |
| `run_gpuall.sh` | launcher: floor -> study -> greedy -> cost -> compare |
| `run_when_gpu_free.sh` | watcher: starts `run_gpuall.sh` once the GPU has been idle for 30 min (see Operating notes) |
| `PDN2_NOTES.md` | PDN 2 conditioning and its looser verification limit |
| `targets_gpuall.json` | created on first use from AllCPU's targets; floors filled by `--floor` (AllCPU's file is never written) |

## Run (server, GPU idle)

    cd /DATA/Aurindum/GPUSwarm
    bash GPUAll/run_gpuall.sh --quick                                                    # smoke test
    nohup setsid bash GPUAll/run_gpuall.sh > GPUAll/run_gpuall.out 2>&1 < /dev/null &   # everything
    bash GPUAll/run_gpuall.sh --steps study --pdns pdn1,pdn2 --swarms 50x15,100x40 --arms fast,ga,pso_polish --runs 10

Outputs: `out_<cfg>/<pdn>/<swarm>/<arm>/` (AllCPU layout incl. per-run impedance plots), `compare_<cfg>/summary.md`,
`greedy_oracle/out_<cfg>/summary.md`, `cost_model/out/decision.md`.

## Accuracy limits per PDN
The GPU-vs-CPU verification limit is 1e-8 (PDN 1, 3, 4) and 1e-6 for PDN 2, whose admittance matrix is ill-conditioned; see [PDN2_NOTES.md](PDN2_NOTES.md).

## Status and results (study finished 2026-11-14; summaries committed 2026-12-03)

Run on the EEDept server (RTX A5000, shared with other users), config `5g_murata`. Steps floor, study, greedy, cost, compare all completed; no `[ERROR]` lines.
Run history. Proven: earliest result record 2026-10-31 23:33 UTC; the file-handle fixes are commits `fabd3d1` and `45ded25` (2026-11-01); the final resumed run is logged 2026-11-13 16:52:47 -> 2026-11-14 03:36:25 IST (`run_gpuall.out`). From session notes only (earlier logs were overwritten, not independently verifiable): the crash being caused by the file-handle leak, and the pauses/kills for other GPU users in between.
Scope: 4 PDNs x 5 swarms (50x15, 100x15, 50x40, 100x40, 200x40) x 6 arms, 4 runs per (band, level) cell, `gpu_numpy` only at 50x15 and 100x40 -> **3996 runs** (PDN 1: 324, PDN 2: 432, PDN 3: 1620, PDN 4: 1620), 54 h of recorded run time (50 h of it `gpu_numpy`).

| file | content |
|---|---|
| `compare_5g_murata/summary.md` (+ `summary.csv`, `speedup.csv`, `fisher.csv`, `identity.csv`, `plots/`) | per-cell summary, trajectory identity, paired speed-ups vs `gpu_numpy`, Fisher tests of search arms vs `fast` |
| `greedy_oracle/out_5g_murata/summary.md` | greedy oracle per PDN/band with the GPU arms' results next to it |
| `cost_model/out/decision.md` | fitted cost model, validation error, decision rule per PDN, device and k, skipped cells |
| `targets_gpuall.json` | targets and the floors measured on the GPU |

**Success rate (runs that reached the target)**

| PDN | fast / woodbury_batch | pso_polish | ga | ga_polish | gpu_numpy |
|---|---|---|---|---|---|
| 1 | 100 % | 100 % | 100 % | 100 % | 100 % |
| 2 | 95 % | 97.5 % | 96.2 % | 100 % | 87.5 % |
| 3 | 81.3 % | 84 % | 90.7 % | 91 % | 81.7 % |
| 4 | 100 % | 100 % | 100 % | 100 % | 100 % |

PDN 3 misses (`fast`: B20 T1 16, B50 T1 4, B5G T1 20, B5G T2 15, B5G T3 1) are all stagnations (237 of 237), none timed out; the 17 PDN 2 misses are not stagnations (PDN 2 has no patience stop) and none timed out. All other PDN 3 cells are 100 % for `fast`. Fisher: 6 of 555 tests below 0.05 (all PDN 3 B20 T1, GA vs `fast`, 4/4 vs 0/4); none survives multiple-comparison correction.

**Speed-up of `woodbury_batch` / `fast` over `gpu_numpy`** (paired sums, `summary.md`; two swarms 50x15 and 100x40 x two arms): PDN 1 38.6-65.3x, PDN 2 18.8-113.8x, PDN 3 636-1289x, PDN 4 973-1793x. No CPU (AllCPU) results exist on the server (checked 2026-12-03), so there is no paired GPU-vs-CPU speed-up yet.

**Trajectory identity vs `gpu_numpy`:** PDN 1 24/24, PDN 2 17/32, PDN 3 114/120, PDN 4 117/120; `woodbury_batch` and `fast` are identical to each other everywhere. On PDN 2 the divergence starts at index 1-3 of the best-so-far curve in all 15 non-identical pairs; the GPU/CPU verification deviation there is ~1e-7 (measured). Attributing it to the conditioning is a **hypothesis**: PDN 4's bare Y is also ill-conditioned (median cond 1.9e7, max 1.0e9, measured) yet agrees to 1e-14. The PDN 3/4 divergences (9 of 240, first differing curve entry at index 1-16, verification deviation ~1e-14) are unexplained.

**Cost model:** GPU Woodbury is fastest for every k <= 40 on all PDNs (extrapolated where 19 large cells were skipped for memory); on the CPU Woodbury wins for PDN 3/4 and `solve` for k >= 16 (PDN 1) / k >= 21 (PDN 2). Validation median error 10-20 % (CPU numpy 44 %, max 97 %).

**Verification audit (2026-12-03):** no duplicate or missing records; `success == (best_cost <= threshold)` in all 3996; every stored placement re-scored with CPU numpy (PDN 1, 2 all; 40 per arm on PDN 3, 4) matches to <= 2e-14 (PDN 1/3/4); PDN 2 ranked-band cost <= 4e-8, other bands <= 1.1e-5 (optimised placements are less accurate than the 1e-6 random-placement gate). `gpu_numpy` time per evaluation varies 0.5-2.4 % within a cell, and 92.6 vs 92.3 ms across a 140.8 h pause. Not independently audited: the greedy-oracle numbers.

## Operating notes
* `run_when_gpu_free.sh` waits until another job has used the GPU and then left it idle for 30 min (memory limit 2000 MiB because other users' desktop sessions hold ~0.9 GiB), then starts `run_gpuall.sh`. Use `WAIT_FOR_BUSY=0` to start after 30 idle minutes regardless.
* `run_gpuall.sh` is resumable (finished runs are skipped) and raises the open-file limit (`ulimit -n` line in the script). Observed: the 3996 records contain no duplicate and no partial run, including the cell that was interrupted by the kill on 2026-11-07 (4 records); that an interrupted run is redone from scratch follows from the resume logic and was not tested separately.
* Open: PDN 2 ports 17/21 (same electrical node, origin unknown); PDN 3/4 divergences; CPU study for paired speed-ups; B5G floors of PDN 3 are noisy (spread up to 12 %).
