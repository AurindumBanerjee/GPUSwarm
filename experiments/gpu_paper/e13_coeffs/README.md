# e13: consistent PSO coefficients (c1 = c2 = 1.5 and 2.0 for every method) -- added 2026-12-20, run after e12

Why: in the paper, end-to-end runs (Table III, AllCPU PSO) use c1 = c2 = 1.5, but the fused/screening runs (Table IV, GPU-resident
PSO, `common/gpu_pso.py`) use c1 = c2 = 2.0. The 2.0 was the classical PSO default hard-coded when gpu_pso.py was written; it was
never tuned or required by the kernel. e13 runs every method at both settings so one coefficient can be used throughout.

| Cell | c = 1.5 | c = 2.0 |
|---|---|---|
| AllCPU PSO: cpu_clean, gpu_numpy, woodbury_batch, fast | e10 (exists) | **e13 B, C** -> out/e13_c2.0 |
| GPU-resident PSO: torch, fused, fused_screen | **e13 A** -> out/e13_fused_c1.5 | e10b (exists) |

Code changes (defaults unchanged, old results reproduce): `common/gpu_pso.py` reads env `GPU_PSO_C1/GPU_PSO_C2` (default 2.0);
`e10_patience/run_patience.py` reads `E10_C` (sets core.C1 = core.C2) and `E10_OUTROOT` (output root, default e10_patience);
`compare_patience.py` honours `E10_OUTROOT`.

Run: `nohup bash experiments/gpu_paper/e13_coeffs/run_e13.sh > logs/e13.log 2>&1 &` (STEPS=A,B,C,D). C needs an idle CPU.
The GPU-resident PSO uses GPU random numbers, so its trajectories still differ from the AllCPU ones; with equal c they are
comparable in setting, and identity is checked within each PSO.
