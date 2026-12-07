# e9: run to plateau (added 2026-12-07)

Question: with no target and no early stop, how low does the peak go, how many capacitors does it take, and what does the patience rule give up? Also a basis for choosing target levels.

* `run_plateau.py`: AllCPU's PSO with GPUAll's `fast` evaluator, `threshold = None`, `PATIENCE = None`, every capacitor count 1..pads; all four PDNs on their canonical band and full objective (PDN 3: five-rail ratio); swarms 50x15 and 200x40; 10 seeds. It waits while another process is on the GPU. Resumable.
* `analyze_plateau.py`: applies patience 6, 12 and none afterwards; target hits per level; curves and figures.
* Run: `python run_plateau.py && python analyze_plateau.py` with the environment of `../run_paper.sh` (`ALLCPU_GRID=5g ALLCPU_LIB=murata ALLCPU_TARGETS=GPUAll/targets_gpuall.json`).
* Outputs: `out/e9_plateau/<pdn>/<swarm>/`, `out/e9_plateau/{plateau_runs,plateau_summary,plateau_curves,plateau_levels}.csv`, `out/e9_plateau/figures/`.

Limits: a plateau of this PSO at these swarm sizes is not a proven minimum. `fast` is not trajectory-identical to the exact arms in every PDN 3/4 run (see `GPUAll/README.md`), so seed-by-seed values need not equal e8's.

## Results
Not yet available; see `../STATUS.md`.
