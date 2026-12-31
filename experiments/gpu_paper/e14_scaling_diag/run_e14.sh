#!/bin/bash
# e15 (core sweep in steps of 2) first, then e14 (causes). CPU only. Estimated: e15 ~11 h, e14 free ~5 h, e14 search ~7 h.
# Every step waits for an idle CPU (1-min load < 2). Resumable: finished configurations are skipped on a restart.
# STEPS=pilot runs a few minutes on PDN 1 only, into out/pilot/. Default STEPS=e15,free,search.
source /DATA/Aurindum/gp_tmp/e9_env.sh
G=/DATA/Aurindum/GPUSwarm/experiments/gpu_paper; cd $G || exit 1
export GP_OUT=$G/out PYTHONUTF8=1 CUDA_VISIBLE_DEVICES=""
PY=/DATA/Aurindum/conda/envs/gpuwork/bin/python
STEPS=${STEPS:-e15,free,search}
say() { echo "[$(date '+%F %T')] $*"; }
has() { [[ ",$STEPS," == *",$1,"* ]]; }
idle() { until awk '{exit !($1 < 2)}' /proc/loadavg; do sleep 60; done; say "CPU idle, load $(cut -d' ' -f1-3 /proc/loadavg)"; }
mkdir -p logs
LOAD_LOG=logs/e14_e15_load.log bash supporting_codes/load_monitor.sh &
MON=$!
trap 'kill $MON 2>/dev/null' EXIT
if has pilot; then idle; say "pilot"; export GP_OUT=$G/out/pilot
  $PY e15_core_sweep/run_core_sweep.py --pdns pdn1 --workers 1,2,16,18,32 --max-caps 2 --reps 1 > logs/e15_pilot.log 2>&1; say "pilot e15 rc=$?"
  $PY e14_scaling_diag/run_scaling_diag.py --part free --pdns pdn1 --reps 1 --seconds 3 > logs/e14_pilot.log 2>&1; say "pilot e14 free rc=$?"
  $PY e14_scaling_diag/run_scaling_diag.py --part search --pdns pdn1 --reps 1 --max-caps 2 >> logs/e14_pilot.log 2>&1; say "pilot e14 search rc=$?"
  export GP_OUT=$G/out; fi
if has e15; then idle; say "e15"; $PY e15_core_sweep/run_core_sweep.py --reps 3 > logs/e15.log 2>&1; say "e15 rc=$?"; fi
if has free; then idle; say "e14 free"; $PY e14_scaling_diag/run_scaling_diag.py --part free --reps 3 --seconds 15 > logs/e14_free.log 2>&1; say "e14 free rc=$?"; fi
if has search; then idle; say "e14 search"; $PY e14_scaling_diag/run_scaling_diag.py --part search --reps 2 --max-caps 3 > logs/e14_search.log 2>&1; say "e14 search rc=$?"; fi
say E14_E15_DONE
