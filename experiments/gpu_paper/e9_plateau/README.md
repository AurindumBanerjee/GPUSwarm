# e9: run to plateau (added 2026-12-07)

Question: with no target and no early stop, how low does the peak go, how many capacitors does it take, and what does the patience rule give up? Also a basis for choosing target levels.

* `run_plateau.py`: AllCPU's PSO with GPUAll's `fast` evaluator, `threshold = None`, `PATIENCE = None`, every capacitor count 1..pads; all four PDNs on their canonical band and full objective (PDN 3: five-rail ratio); swarms 50x15 and 200x40; 10 seeds. It waits while another process is on the GPU. Resumable.
* `analyze_plateau.py`: applies patience 6, 12 and none afterwards; target hits per level; curves and figures.
* Run: `python run_plateau.py && python analyze_plateau.py` with the environment of `../run_paper.sh` (`ALLCPU_GRID=5g ALLCPU_LIB=murata ALLCPU_TARGETS=GPUAll/targets_gpuall.json`).
* Outputs: `out/e9_plateau/<pdn>/<swarm>/`, `out/e9_plateau/{plateau_runs,plateau_summary,plateau_curves,plateau_levels}.csv`, `out/e9_plateau/figures/`.

Limits: a plateau of this PSO at these swarm sizes is not a proven minimum. `fast` is not trajectory-identical to the exact arms in every PDN 3/4 run (see `GPUAll/README.md`), so seed-by-seed values need not equal e8's.

## Results: 50x15, 10 seeds (finished 2026-12-08 01:03, no errors)
Source: `../out/paper/e9_plateau_50x15{.csv,.pdf,_stops.csv,_targets.csv,_below_reference.csv,_pdn3_seeds.csv}`. PDN 3 in ratio units, others in ohm.

| PDN | best, all counts: median (min to max) | patience 6: median stop / best | patience 12: median stop / best | targets, seeds reaching (median capacitors) |
|---|---|---|---|---|
| 1 | 0.04349 (0.04061 to 0.04554) | 18.5 / 0.04349 | 20 / 0.04349 | T1 9/10 (8), T2 10/10 (6), T3 10/10 (4) |
| 2 | 120.52 (116.99 to 123.13) | 14.5 / 122.22 | 27 / 120.52 | T1 4/10 (12.5), T2 10/10 (13.5), T3 10/10 (11.5), T4 10/10 (7.5) |
| 3 | 1.439 (1.321 to 1.463) | 14 / 1.493 | 24 / 1.463 | T1 0/10, T2 0/10, T3 10/10 (7.5) |
| 4 | 10.47 (9.31 to 11.73) | 40 / 11.48 | 60 / 10.64 | T1 10/10 (4), T2 10/10 (1.5), T3 10/10 (1) |

**Reference levels** (the stored "floors"), by origin: PDN 1 0.0405 and PDN 2 117.18 ohm are the lowest peaks of earlier studies; PDN 3 is ratio 1, each rail from 3 untargeted searches (best for mer1, pll1v0, mphyvdd; median for mer2, pll1v8); PDN 4 12.418 ohm is the median of 3 untargeted searches (spread 14.5 %).
Seeds below their reference: PDN 2 seed 8 only (116.99 ohm); PDN 4 all 10 seeds (5.6 to 25.1 % below); PDN 1 and 3 none. PDN 3 best ratio per seed is 1.321 to 1.463, so T2 (1.314) is missed by at least 0.5 %.

## Results: 200x40, 10 seeds (finished 2026-12-08 13:16, no errors)
Source: `../out/paper/e9_plateau_200x40{.csv,.pdf,_stops.csv,_targets.csv,_below_reference.csv,_pdn3_seeds.csv}`. Units as above.

| PDN | best, all counts: median (min to max) | patience 6: median stop / best | patience 12: median stop / best | targets, seeds reaching (median capacitors) |
|---|---|---|---|---|
| 1 | 0.04055 (0.03984 to 0.04079) | 18 / 0.04055 | 20 / 0.04055 | T1 10/10 (6.5), T2 10/10 (5), T3 10/10 (3) |
| 2 | 117.09 (115.47 to 117.71) | 17.5 / 117.63 | 27 / 117.19 | T1 10/10 (7), T2 10/10 (6), T3 10/10 (6), T4 10/10 (4) |
| 3 | 1.243 (1.059 to 1.315) | 16 / 1.307 | 32 / 1.249 | T1 3/10 (26), T2 9/10 (9), T3 10/10 (3) |
| 4 | 7.55 (6.25 to 9.04) | 47 / 8.32 | 71 / 7.55 | T1 10/10 (2), T2 10/10 (1), T3 10/10 (1) |

Seeds below their reference: PDN 1 five seeds (0.2 to 1.6 % below), PDN 2 six (0.04 to 1.46 %), PDN 3 none, PDN 4 all 10 (27.2 to 49.7 %).
The PDN 3 T1/T2 misses of 0/10 are specific to 50x15: at 200x40, T1 is reached by 3/10 and T2 by 9/10 (all counts).
