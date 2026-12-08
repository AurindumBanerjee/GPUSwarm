#!/bin/bash
# e10 CPU solve rerun on an idle machine (overnight). Starts only when the 1-min load is < 2. Four jobs at a time, two pinned
# on each socket (CPUs 0,1 = node0; 16,17 = node1). Output: out/e10_patience/cpu_clean/. Resumable (finished runs are skipped).
# The load average is sampled every 10 min into logs/e10_cpu_clean_load.log so that disturbance by other users is visible.
source /DATA/Aurindum/gp_tmp/e9_env.sh
G=/DATA/Aurindum/GPUSwarm/experiments/gpu_paper; cd $G
export GP_OUT=$G/out PYTHONUTF8=1 CUDA_VISIBLE_DEVICES="" E10_SUBDIR=cpu_clean
PY=/DATA/Aurindum/conda/envs/gpuwork/bin/python
say() { echo "[$(date '+%F %T')] $*"; }

say "waiting for 1-min load < 2"
while ! awk '{exit !($1 < 2)}' /proc/loadavg; do sleep 120; done
say "start, load $(cut -d' ' -f1-3 /proc/loadavg)"
( while true; do say "load $(cut -d' ' -f1-3 /proc/loadavg), others: $(ps -eo user,pcpu --no-headers | awk -v me=$USER '$1!=me && $2>20 {n++; s+=$2} END {print n+0" processes "s+0"% cpu"}')"; sleep 600; done ) > logs/e10_cpu_clean_load.log 2>&1 &
mon=$!
$PY e10_patience/run_patience.py --role cpu --pdns pdn4,pdn2,pdn1,pdn3 --runs 4 --cores 0,1,16,17 > logs/e10_cpu_clean.log 2>&1
rc=$?
kill $mon
say "runs rc=$rc, nonzero job exits: $(grep -E ' end .* rc=' logs/e10_cpu_clean.log | grep -vc 'rc=0 ')"
$PY e10_patience/compare_patience.py > logs/e10_compare.log 2>&1; rc1=$?
$PY make_paper_tables.py > logs/make_paper_tables.log 2>&1; rc2=$?
say "compare_patience rc=$rc1, make_paper_tables rc=$rc2"
say E10_CPU_CLEAN_DONE
