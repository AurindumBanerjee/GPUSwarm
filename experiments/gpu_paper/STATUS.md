# gpu_paper status log

Newest first. Times in IST. Update this file with every code change, run and result (results also go in each experiment's README).

## Current status (2026-12-03)

| Exp | Code | Run on server | Results |
|---|---|---|---|
| e1 fused kernel | done (thread + warp kernels, auto dispatch, Triton k<=16) | not run | - |
| e2 layout + GPU hash | done | not run | - |
| e3 resident PSO + CUDA Graphs | done | not run | - |
| e4 batching | done | not run | - |
| e5 roofline + cost model | done | not run | - |

Next: commit + bundle to server, `STEPS=smoke`, then full `run_all.sh` (prompt in the project log doc).

## Log

- **2026-12-03, large-k kernel.** Added `fused_peak_warp` (one warp per (frequency, placement), packed k x k matrix and
  forward-substitution vector in shared memory, lanes split assembly / trailing updates / scaling / substitution; warps per block
  sized to 48 KB). `Fused(kernel="auto")` uses the per-thread kernel for k <= FUSED_KSWITCH (16) and the warp kernel above. Reason:
  the per-thread kernel holds k(k+1)/2 complex entries per thread (13 KB at k=40) and spills on PDN 3 tight targets, which need many
  decaps. Added `fused_warp`, `fused_auto` to e1 (k up to 48) and e5; smoke step now includes k=24.
- **2026-12-03, codebase created.** common/ (Setup, torch_cost, CuPy fused kernel, Triton kernel, GPU hash, GPU-resident PSO),
  e1-e5, run_all.sh. Cloud CPU smoke test on synthetic PDNs: LDL^T emulation vs solve 4e-16; host == eager trajectories; GPU hash
  hits == dict hits after counting in-batch repeats; all five scripts complete. CuPy / Triton / CUDA graph paths untested until the server.
