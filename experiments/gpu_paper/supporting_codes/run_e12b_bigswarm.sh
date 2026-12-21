#!/bin/bash
# e12b: CPU core scaling with the bigger 200x40 swarm (same script as e12, own tag in out/e12_cpu_scaling).
# Starts after the e12/e13 queue has finished (E12_E13_QUEUE_DONE in run_e12_e13_queue.out) and the CPU is idle.
# PDN 1-2: full early-stopping searches. PDN 3-4: first 6 capacitor counts only (--max-caps 6): a full 200x40 search
# would take ~12 h (PDN 3) and ~32 h (PDN 4) on one core, and the CPU solve's cost per capacitor count barely changes with N,
# so a bounded search measures the same scaling. Estimated total ~20 h (W = 1 is about half of each PDN's time).
source /DATA/Aurindum/gp_tmp/e9_env.sh
G=/DATA/Aurindum/GPUSwarm/experiments/gpu_paper; cd $G
export GP_OUT=$G/out PYTHONUTF8=1 CUDA_VISIBLE_DEVICES=""
PY=/DATA/Aurindum/conda/envs/gpuwork/bin/python
say() { echo "[$(date '+%F %T')] $*"; }
say "waiting for E12_E13_QUEUE_DONE"
until grep -q E12_E13_QUEUE_DONE run_e12_e13_queue.out 2>/dev/null; do sleep 300; done
until awk '{exit !($1 < 2)}' /proc/loadavg; do sleep 60; done
say "start e12b 200x40, PDN 1-2 full"
$PY e12_cpu_scaling/run_cpu_scaling.py --swarm 200x40 --pdns pdn1,pdn2 --runs 1 --cores $(seq -s, 0 31) > logs/e12b.log 2>&1; say "rc=$?"
until awk '{exit !($1 < 2)}' /proc/loadavg; do sleep 60; done
say "start e12b 200x40, PDN 3-4, first 6 capacitor counts"
$PY e12_cpu_scaling/run_cpu_scaling.py --swarm 200x40 --pdns pdn3,pdn4 --max-caps 6 --runs 1 --cores $(seq -s, 0 31) >> logs/e12b.log 2>&1; say "rc=$?"
say E12B_DONE
