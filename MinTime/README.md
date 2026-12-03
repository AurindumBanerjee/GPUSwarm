# MinTime

Older GPU timing result folders, kept as they were. Each folder has a `PROVENANCE.txt` naming the code that produced it and how closely the committed script matches (for `GPUBaseline/` it states the runs were made on 2026-09-03; the dates of the others are not stated here).

| folder | what |
|---|---|
| `GPUBaseline/` | GPU baseline (`GPUBench.py`, 15 iterations, CUDA); results per `<method>__THR__<threshold>` folder, `gpu_cpu_verification.json`, `config.json`, `figs/` |
| `GPUTest1/`, `GPUTest2/` | GPU timing tests; results per `<method>_<threshold>` folder, `results_long.csv/.jsonl`, `paired_speedup_long.csv`, `figs/` |
| `ScratchBenchGPU/` | early test of the GPU script (settings not in git) |

Assumption, not checked: these folders are not used by the current results (`../GPUExperiments`, `../GPUAll`).
