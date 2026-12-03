# CPUTest

Reference CPU implementation of the PSO decap benchmark that the later studies are checked against.

| file | what |
|---|---|
| `SB.py` | corrected CPU benchmark (fixes applied to the original ScratchBench; FIX list at the top of the file: deterministic paired seeding per (threshold, run), etc.) |
| `SB2.py` | second script of the benchmark family (same header; differences not documented here) |
| `SBLine/` | result folders per `<method>__THR__<threshold>` plus `PROVENANCE.txt` and `code/` |
| `SB.log`, `SB2.log` | logs of the original runs (not tracked going forward) |

The study cores (`PSO_SP/pso_sp_core.py`, `AllCPU/common`) descend from `SB.py`; the GPU ports are `../GPUBench.py` and `../GPUBench2.py`.
Status: frozen reference, no new work.
