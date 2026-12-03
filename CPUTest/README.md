# CPUTest

Reference CPU implementation of the PSO decap benchmark that the later studies are checked against.

| file | what |
|---|---|
| `SB.py` | corrected CPU benchmark (fixes applied to the original ScratchBench; FIX list at the top of the file: deterministic paired seeding per (threshold, run), etc.) |
| `SB2.py` | second script of the benchmark family (same header; differences not documented here) |
| `SBLine/` | result folders per `<method>__THR__<threshold>` plus `PROVENANCE.txt` and `code/` |
| `SB.log`, `SB2.log` | logs on disk, not tracked in git |

`AllCPU/README.md` states that its core carries SB.py's FIX 1-13; the GPU ports are `../GPUBench.py` and `../GPUBench2.py` (script headers).
Status: no recent work in this folder (assumption: kept as the reference version; not checked).
