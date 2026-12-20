#!/bin/bash
# Unattended queue for e12, e13 and the optional PDN 4 run 5 (e10). Order: e12, e13 A, B, C, D, then PDN 4 run 5 (GPU arms, clean CPU), compare.
# Each step starts only when the CPU is idle (1-min load < 2) and, for GPU steps, after two free GPU polls in a row. Nothing is forced
# or killed. Per-minute load / other-user CPU / GPU-process samples go to logs/e12_e13_load.log. Commits nothing.
source /DATA/Aurindum/gp_tmp/e9_env.sh
G=/DATA/Aurindum/GPUSwarm/experiments/gpu_paper; cd $G
export GP_OUT=$G/out PYTHONUTF8=1
PY=/DATA/Aurindum/conda/envs/gpuwork/bin/python
say() { echo "[$(date '+%F %T')] $*"; }
wait_idle() { until awk '{exit !($1 < 2)}' /proc/loadavg; do sleep 60; done; say "CPU idle, load $(cut -d' ' -f1-3 /proc/loadavg)"; }
busy() { nvidia-smi --query-compute-apps=pid --format=csv,noheader | grep -c '[0-9]'; }
wait_gpu() {
  local free=0
  while [ $free -lt 2 ]; do
    if [ "$(busy)" = 0 ]; then free=$((free + 1)); else free=0; fi
    [ $free -lt 2 ] && sleep 60
  done
  say "GPU free (two polls)"
}
mkdir -p logs
LOAD_LOG=logs/e12_e13_load.log bash supporting_codes/load_monitor.sh &
MON=$!

wait_idle; say "start e12"
$PY e12_cpu_scaling/run_cpu_scaling.py --runs 1 --cores $(seq -s, 0 31) > logs/e12.log 2>&1; say "end e12 rc=$?"

for s in A B; do
  wait_idle; wait_gpu; say "start e13 step $s"
  STEPS=$s bash e13_coeffs/run_e13.sh >> logs/e13.log 2>&1; say "end e13 step $s rc=$?"
done
wait_idle; say "start e13 step C (waits for load < 2 itself)"
STEPS=C bash e13_coeffs/run_e13.sh >> logs/e13.log 2>&1; say "end e13 step C rc=$?"
STEPS=D bash e13_coeffs/run_e13.sh >> logs/e13.log 2>&1; say "end e13 step D rc=$?"

wait_idle; wait_gpu; say "start e10 PDN4 run 5, GPU arms"
$PY e10_patience/run_patience.py --role gpu --pdns pdn4 --runs 5 >> logs/e10_pdn4_run5.log 2>&1; say "end GPU arms rc=$?"
wait_idle; say "start e10 PDN4 run 5, clean CPU"
CUDA_VISIBLE_DEVICES="" E10_SUBDIR=cpu_clean $PY e10_patience/run_patience.py --role cpu --pdns pdn4 --runs 5 --cores 0 >> logs/e10_pdn4_run5.log 2>&1; say "end clean CPU rc=$?"
$PY e10_patience/compare_patience.py > logs/e10_compare_run5.log 2>&1; say "end compare rc=$?"
kill $MON 2>/dev/null
say E12_E13_QUEUE_DONE
