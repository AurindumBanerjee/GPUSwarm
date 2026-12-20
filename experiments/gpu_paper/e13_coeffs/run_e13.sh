#!/bin/bash
# e13 -- consistent PSO coefficients. The paper's end-to-end runs (e10, AllCPU PSO) use c1 = c2 = 1.5, while the GPU-resident PSO of
# e10b (fused / screened kernels) uses c1 = c2 = 2.0 (the hard-coded classical value in common/gpu_pso.py). e13 fills the missing
# cells so that every method exists at BOTH settings, 50x15, runs 1-4, patience 6 / 1e-3:
#   A  c = 1.5  GPU-resident PSO  torch, fused, fused_screen          -> out/e13_fused_c1.5/        (GPU, ~1 h)
#   B  c = 2.0  AllCPU PSO        woodbury_batch, fast, gpu_numpy     -> out/e13_c2.0/<arm>/...      (GPU, gpu_numpy slowest)
#   C  c = 2.0  AllCPU PSO        cpu_solve, clean, 4 at a time       -> out/e13_c2.0/cpu_clean/... (CPU idle, ~1 night)
#   D  compare_patience.py on e13_c2.0 (speed-ups, identity vs cpu_clean)
# Existing cells reused: c = 1.5 AllCPU arms = out/e10_patience, c = 2.0 GPU-resident = out/e10b_fused_patience.
# Start after e12 has finished (both need an idle CPU). Resumable: finished runs are skipped. STEPS=A,B,C,D selects.
source /DATA/Aurindum/gp_tmp/e9_env.sh
G=/DATA/Aurindum/GPUSwarm/experiments/gpu_paper; cd $G
export GP_OUT=$G/out PYTHONUTF8=1
PY=/DATA/Aurindum/conda/envs/gpuwork/bin/python
STEPS=${STEPS:-A,B,C,D}
say() { echo "[$(date '+%F %T')] $*"; }
has() { [[ ",$STEPS," == *",$1,"* ]]; }
mkdir -p logs

if has A; then say "A: GPU-resident PSO at c=1.5"
  GPU_PSO_C1=1.5 GPU_PSO_C2=1.5 FUSED_KSWITCH=1000 $PY e7_fused_pso/bench_fused_pso.py --no-target --patience 6 --patience-tol 1e-3 \
    --max-caps 60 --swarms 50x15 --runs 4 --evaluators torch,fused,fused_screen --outname e13_fused_c1.5 > logs/e13_A.log 2>&1
  say "A rc=$?"; fi
export E10_OUTROOT=e13_c2.0 E10_C=2.0
if has B; then say "B: AllCPU PSO GPU arms at c=2.0"
  for a in woodbury_batch fast gpu_numpy; do
    $PY e10_patience/run_patience.py --role gpu --arms $a --runs 4 >> logs/e13_B.log 2>&1; say "B $a rc=$?"; done; fi
if has C; then say "C: clean CPU solve at c=2.0 (waits for load < 2)"
  while ! awk '{exit !($1 < 2)}' /proc/loadavg; do sleep 120; done
  CUDA_VISIBLE_DEVICES="" E10_SUBDIR=cpu_clean $PY e10_patience/run_patience.py --role cpu --pdns pdn4,pdn2,pdn1,pdn3 --runs 4 \
    --cores 0,1,16,17 > logs/e13_C.log 2>&1; say "C rc=$?"; fi
if has D; then say "D: compare"
  $PY e10_patience/compare_patience.py > logs/e13_D.log 2>&1; say "D rc=$? (out/e13_c2.0/table.md, identity.csv)"; fi
say E13_DONE
