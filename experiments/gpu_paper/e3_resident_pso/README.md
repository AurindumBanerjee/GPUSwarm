# Idea 3: GPU-resident PSO and CUDA Graphs

Script: `bench_resident.py` (shared code in `../common/`).

Same PSO in modes host (decode on CPU), eager (all on GPU), graph (one CUDA graph per iteration), graph_c5 (stop flag every 5 iterations), eager_fused / eager_prune (fused kernel, auto thread/warp). host/eager/graph share the RNG: identical trajectories are checked, so time differences are overhead.

## Run

`python bench_resident.py --pdns ... [--swarms 50x15,100x40] [--level T2] [--runs 4]` (or `STEPS=e3 bash ../run_all.sh`)

## Outputs

out/e3_resident_pso/{runs.csv, summary.csv, identity.csv}

## Status

See `../STATUS.md`.
