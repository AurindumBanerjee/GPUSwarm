# gpu_paper status log

Newest first. Times in IST. Update this file with every code change, run and result (results also go in each experiment's README).

## Current status (2026-12-03)

| Exp | Code | Run on server | Results |
|---|---|---|---|
| e0 bare CPU vs bare GPU baselines | done 2026-12-06 (cpu_pure_python, cpu_numpy, gpu_numpy, gpu_numpy_batch, gpu_gauss_jordan) | not run | - |
| e6 CPU throughput | done 2026-12-07 | not run | - |
| e7 fused kernel in PSO | done 2026-12-07 | not run | - |
| e8 CPU solve time to target | done 2026-12-07 | not run | - |
| e1 fused kernel | done (thread + warp kernels, auto dispatch, Triton k<=16) | complete 2026-12-04 (4243 s) | errors <= 3.6e-8 (PDN 2), prune ok; **warp kernel never beats thread kernel (k <= 48)** |
| e2 layout + GPU hash | done | **partial**: crashed on PDN 3 (GPU out of memory) | layout + cache for PDN 1-2 only; GPU cache correct but 30-40x slower than dict |
| e3 resident PSO + CUDA Graphs | done; fixed capture bug in gpu_pso.py:72 | **partial**: PDN 1 complete; graph capture impossible for k >= 17 (torch solve) | PDN 1: graph 0.4-0.5x host; identity 8/8 |
| e4 batching | done | complete 2026-12-04 03:04 IST (16096 s) | batching 6.2x on PDN 4, none/negative on PDN 2-3; streams 0.99x, same_results False |
| e5 roofline + cost model | done | complete 2026-12-04 (533 s) | fused ~23 % of roof; decision = thread kernel in all rows |

Open items: (1) e3: decide how graph mode handles k >= 17 and clean up after a failed capture, then rerun e3 with `FUSED_KSWITCH=48`; (2) e2: free GPU memory / reduce B in the PDN 3 layout check and rerun; (3) set the `FUSED_KSWITCH` default to >= 48 (assumption from e1, not rerun); (4) e4 streams: per-PDN costs not stored, global RNG shared by threads (hypothesis).

## Log

- **2026-12-07, paper runs drafted** (for PaperWriting/EMCSIPI): e0 gains a `cpu_solve` arm; new e6 (multi-core CPU throughput vs GPU), e7 (fused thread kernel inside the PSO, with/without in-kernel pruning, pruned fraction, identity), e8 (AllCPU solve time to target on the GPUAll cells + `compare_ttt.py`), `make_paper_tables.py` (collects into out/paper/), `run_paper.sh` (all sequential, resumable; FUSED_KSWITCH=1000, PYTHONUTF8=1). Syntax-checked only; not run. Estimated time ~5-7 h (e0 ~1 h, e6 ~1.2 h, e7 ~0.5-1 h, e8 ~2-4 h).

- **2026-12-06 21:00 IST, e0 baselines added** (`e0_baselines/bench_baselines.py`, step `e0` in run_all.sh, first after smoke). Bare full-inverse evaluation on CPU (pure_python, numpy) and GPU (numpy single, numpy batched, Gauss-Jordan in elementwise torch), same placements, per PDN and k = 1, 4, 8, 16. pure_python is timed on 12 band frequencies and scaled. Cloud check on a synthetic PDN: GPU batched inverse and GPU Gauss-Jordan match the Woodbury reference to 1e-16. CPU arms not tested in the cloud (need AllCPU data). Run with `STEPS=e0 bash run_all.sh`.

- **2026-12-06 20:15 IST, re-run finished (13:38 on 2026-12-04) and verified; results added to each experiment README.** e1 ok (4243 s), e5 ok (533 s), **e2 and e3 failed again, partially**. Key numbers: e1 max error vs torch 8.6e-12 / 3.6e-8 / 7.5e-14 / 6.0e-13 (PDN 1-4; PDN 2 within the expected ~1e-7, below 1e-6), prune contract ok in 37/37 rows; fused_L1 3.8-6.4x over torch at k = 8-24 (2.8-3.2x at k = 48), **fused_warp 0.26-1.6x, slower than fused_L1 at every k <= 48 (no crossover)**, so `kernel='auto'` (warp above 16) is slower than torch on PDN 3 for k >= 20. The step-5 rule (rerun e3 and e4 with `FUSED_KSWITCH=<crossover>`) cannot be applied literally: there is no crossover; e4 uses the torch evaluator (checked in `results.jsonl`), so it is unaffected; e3's fused modes are affected and need the rerun. e2: crashed at PDN 3 k = 16 (`torch.equal(g_fnn(), g_nnf())`, CUDA OOM, 8.97 GiB request with 14.6 GiB already held); layout FNN 19-24 % faster than NNF at k = 16; GPU hash correct (hits 3128/3128 and 3623/3623, 0 mismatches, 0 dropped) but 30-40x slower than the dict. e3: PDN 1 only; graph capture works for k <= 16 and fails at k = 17 inside `torch.linalg.solve_ex` ("operation not permitted when stream is capturing", reproduced stand-alone on PDN 2); a failed capture poisons the CUDA generator so later modes fail; PDN 1 graph 0.38-0.54x host, eager_fused/prune 1.2-1.4x host, host = eager = graph identical in 8/8 cells. e4: batching speed-up 6.2x (PDN 4, R = 32), 1.56x (PDN 1), 1.03x (PDN 3), 0.23x (PDN 2); streams 0.99x with same_results False. e5: ceilings FP64 405 GFLOP/s, DRAM 682 GB/s (plausible for A5000); roof fraction median fused 0.23, torch 0.10, warp 0.02, gpu_numpy 0.27; model leave-one-out error fused 8.7 % median / 27 % max, torch 25 % / 74 %; decision = `fused` in all 46 rows. No code changed after the 12-04 12:16 entry. Nothing was rerun today.
- **2026-12-04 12:16 IST, first full run (22:16 -> 03:04) had 4 of 5 steps fail; fixed and re-run e1, e2, e3, e5.** Causes, all from `logs/` (e4 completed, 16096 s):
  (a) e1 (after 19 min, PDN 1 done), e2, e5: `UnicodeDecodeError: 'ascii' codec` reading `murata_index_rlc.csv` (AllCPU `allcpu_pdns.py:87`, `open()` without an encoding) on PDN 2; the nohup/setsid process ran with an ASCII default encoding. Fix: environment only, re-run with `PYTHONUTF8=1`, no code change.
  (b) e3: every `graph` run failed. Reproduced separately: the graph capture raises `CUDA error: operation not permitted when stream is capturing` at `common/gpu_pso.py:72` (`used[ar, new] = True`, an advanced-index assignment); the exception is caught in `run()`, which falls back to eager, but the generator is left in capture state and later `torch.rand` calls fail with "Offset increment outside graph capture", so the other e3 modes after `graph` also failed. Fix (one line, same semantics): `used.scatter_(1, new.unsqueeze(1), True)`. After the fix a stand-alone `_capture()` on PDN 1 returns OK. Not yet verified: that graph trajectories equal eager ones (checked by `identity.csv` in the re-run).
  Re-run: `PYTHONUTF8=1 REDO=1 STEPS=e1,e2,e3,e5 nohup setsid bash run_all.sh` started 12:16 IST (GPU idle); first run's output kept as `run_all.first.out`. e4 ran with FUSED_KSWITCH=16; it is re-run only if e1 shows another crossover.
- **2026-12-03 22:16 IST, full run started** (`run_all.sh`, all steps, PDNs pdn1-pdn4, GPU idle: 0 compute processes). Progress: `tail -5 run_all.out`; finished when it ends with `GPU_PAPER_DONE`.
- **2026-12-03 22:15 IST, smoke test passed with one coverage gap** (`STEPS=smoke`, 43 s). PDN 1, k = 2 and 8: max relative error vs torch 3.0e-12 / 5.1e-13 for fused_L0, fused_L1, fused_warp, fused_auto and triton (limit 1e-10); fused_prune 7.9e-16 / 5.1e-13; prune contract ok=True at both k (70 % pruned). **k = 24 was not exercised**: PDN 1 has 20 pads and `bench_fused.py` skips k > pads (line 62), so the large-k warp kernel is first tested on PDN 3/4 in the full e1 run.
- **2026-12-03 22:14 IST, environment.** gpuwork: Python 3.10.18, torch 2.6.0+cu124 (CUDA 12.4), triton 3.2.0, NVIDIA RTX A5000, pandas 2.3.3, scipy 1.15.3, matplotlib 3.10.9, numpy 2.2.6. CuPy was missing (no internet on the server): installed `cupy-cuda12x 14.2.0`, `fastrlock 0.8.4` and `cuda-pathfinder 1.8.3` from wheels downloaded on the laptop (`pip download --no-deps --python-version 3.10 --platform manylinux2014_x86_64`; `pip install --no-index --no-deps`); `import cupy` works (CUDA runtime 12.9) and a test sum on the GPU returned the right value.
- **2026-12-03 22:12 IST, code synced to the server.** Laptop commit `beeee5a` ("GPU paper experiments e1-e5 with large-k warp kernel"), pushed to GitHub and moved by git bundle (`^175d202`); server fast-forwarded to `beeee5a` (the prompt expected 98be43d; the server was already at 175d202 after the README commit).

- **2026-12-03, large-k kernel.** Added `fused_peak_warp` (one warp per (frequency, placement), packed k x k matrix and
  forward-substitution vector in shared memory, lanes split assembly / trailing updates / scaling / substitution; warps per block
  sized to 48 KB). `Fused(kernel="auto")` uses the per-thread kernel for k <= FUSED_KSWITCH (16) and the warp kernel above. Reason:
  the per-thread kernel holds k(k+1)/2 complex entries per thread (13 KB at k=40) and spills on PDN 3 tight targets, which need many
  decaps. Added `fused_warp`, `fused_auto` to e1 (k up to 48) and e5; smoke step now includes k=24.
- **2026-12-03, codebase created.** common/ (Setup, torch_cost, CuPy fused kernel, Triton kernel, GPU hash, GPU-resident PSO),
  e1-e5, run_all.sh. Cloud CPU smoke test on synthetic PDNs: LDL^T emulation vs solve 4e-16; host == eager trajectories; GPU hash
  hits == dict hits after counting in-batch repeats; all five scripts complete. CuPy / Triton / CUDA graph paths untested until the server.
