#!/bin/bash
# e10 CPU: timed check (pdn1 run 1), then the scheduler on 28 physical cores (CPUs 16-19 left free for e9 and other work)
source /DATA/Aurindum/gp_tmp/e9_env.sh
G=/DATA/Aurindum/GPUSwarm/experiments/gpu_paper; cd $G
export GP_OUT=$G/out PYTHONUTF8=1 CUDA_VISIBLE_DEVICES=""      # CPU jobs must not open a GPU context
PY=/DATA/Aurindum/conda/envs/gpuwork/bin/python
mkdir -p logs/e10_jobs
t0=$(date +%s)
taskset -c 0 $PY e10_patience/run_patience.py --job pdn1 1 cpu_solve 50x15 > logs/e10_jobs/check_pdn1_run1.log 2>&1
rc=$?
echo "check rc=$rc $(( $(date +%s) - t0 )) s"
tail -n 2 logs/e10_jobs/check_pdn1_run1.log
grep -q "stagnated=True" logs/e10_jobs/check_pdn1_run1.log && [ $rc = 0 ] || { echo "check failed: scheduler not started"; exit 1; }
CORES=$( (seq 0 15; seq 20 31) | paste -sd, -)
echo "load before start: $(cut -d' ' -f1-3 /proc/loadavg)"
nohup setsid $PY e10_patience/run_patience.py --role cpu --cores $CORES > run_e10_cpu.out 2>&1 < /dev/null &
sleep 20
cat run_e10_cpu.out | head -n 3
echo "jobs running: $(pgrep -u $USER -fc 'run_patience.py --job')"
nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader
