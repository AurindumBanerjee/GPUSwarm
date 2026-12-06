# gpu_paper: experiments for the GPU-focused paper

Same problem as GPUAll (decap placement on PDN 1-4, `5g_murata`, exact peak |Z_oo| objective), new GPU data structures and kernels.
Each idea has its own folder; shared code is in `common/`. Everything reads PDNs, bands, weights and targets through AllCPU's registry
and GPUAll's `GpuEval` (`AllCPU/common/allcpu_pdns.py`, `GPUAll/gpuall_eval.py`, `GPUAll/targets_gpuall.json`), so costs are in the
same units as the GPUAll study.

| Folder | Idea | Question | Main outputs |
|---|---|---|---|
| `e0_baselines/` | Baseline | Bare CPU (pure_python, numpy) vs bare GPU (full inverse single / batched, Gauss-Jordan in torch): how much does the GPU alone give? | `summary.csv`, `speedup.png` |
| `e6_cpu_throughput/` | Paper | Multi-core CPU (solve, numpy; 1-32 cores) vs GPU evaluations per second | `throughput.csv` |
| `e7_fused_pso/` | Paper | Fused kernel (thread) inside the PSO, with/without in-kernel pruning: time to target, pruned fraction | `summary.csv` |
| `e8_time_to_target/` | Paper | CPU LAPACK solve time to target on the GPUAll cells, paired with the GPU arms | `ttt_table.csv` |
| `e1_fused_kernel/` | 1. Fused tiny-solve kernel | Is one kernel per batch (gather + complex-symmetric unpivoted LDL^T + peak, early exit vs pbest) faster than torch's batched solve, and is the unpivoted factorisation accurate on real PDNs (PDN 2)? CuPy vs Triton. | `summary.csv` (ms, speedup, max rel. error per k), `speed_vs_k.png` |
| `e2_layout_cache/` | 2. Layout + GPU hash cache | Frequency-major (N,N,F) vs stored (F,N,N) layout; a device hash table vs GPUAll's Python dict cache on a real PSO trace | `layout.csv`, `cache.csv` |
| `e3_resident_pso/` | 3. GPU-resident PSO + CUDA Graphs | How much of a run is host overhead? host loop vs eager vs graph vs fused evaluator | `summary.csv`, `identity.csv`, `runs.csv` |
| `e4_batching/` | 4. Batching runs / PDNs | Throughput (runs/s) when R seeds share one batch, and when the 4 PDNs run on concurrent streams | `seeds.csv`, `pdns.csv`, `throughput.png` |
| `e5_roofline/` | 5. Roofline + cost model | Where each kernel sits against the A5000's FP64 and DRAM roofs; t = c0 + c1 flops + c2 bytes per kernel; fastest kernel per (PDN, k) | `ceilings.json`, `kernels.csv`, `model.csv`, `decision.csv`, `roofline.png` |

## common/

| File | What |
|---|---|
| `gp_common.py` | `Setup(pdn)`: device copies of Z0, 1/d, band frequencies, weights, pads, targets; `torch_cost` (exact batched Woodbury reference); `random_placements`; CUDA-event timer; `Setup("synthetic", N=, F=, n_obs=, C=)` for smoke tests and size sweeps |
| `fused.py` | CuPy RawModule fused kernel (one thread per (frequency, placement), K compiled in, layouts 0/1, early exit, atomicMax peak) |
| `fused_triton.py` | Triton version of the same maths (real/imag planes, scratch in global memory, k <= 16) |
| `gpu_hash.py` | order-independent two-hash keys, open-addressing table with vectorised lookup / insert |
| `gpu_pso.py` | GPU-resident PSO, R runs batched, modes host / eager / graph, evaluators torch / fused / fused_prune, optional GPU cache |

## Exactness contract
* `torch`, `fused` (thr = inf), `triton`: exact; e1 reports their max relative deviation from `torch_cost` on every PDN.
* `fused_prune`: a placement whose running peak reaches its pbest stops early and returns a value >= pbest (a lower bound of the true
  peak). The PSO only needs values below pbest, so its trajectory is unchanged; e1 checks this contract per batch.
* `GpuPSO` is not AllCPU's PSO (torch RNG, stop after the iteration); compare it on success / time, not run by run with GPUAll.
  host / eager / graph modes share the RNG and are checked for identical trajectories in e3.

## Running
`bash run_paper.sh` runs everything the EMC+SIPI draft still needs (e0, e6, e7, e8, comparison, `out/paper/`), sequentially.

`bash run_all.sh` (see its header). Requirements in env `gpuwork`: torch with CUDA, `cupy-cuda12x` (e1 fused, e2/e3/e4 fused arms,
e5), triton (ships with torch; optional), pandas, scipy, matplotlib. Without CuPy the torch and Triton arms still run.
Outputs go to `out/` (git-ignored; commit only `summary*.csv`, `decision.csv`, `model.csv` and plots per GIT_POLICY.md).

## Status
Progress, runs and results are logged in `STATUS.md` (newest first) and in each experiment folder's README.
