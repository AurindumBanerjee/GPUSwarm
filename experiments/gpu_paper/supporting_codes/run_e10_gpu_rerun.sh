#!/bin/bash
# Rerun of the three e10 GPU arms that failed to import gpuall_eval in run_e10_gpu_queue.sh (2026-12-08). e10b is not rerun.
# Same rules: two free GPU polls before each step; gpu_numpy continues past PDN 3 run 1 only if its projected total is <= 6 h.
source /DATA/Aurindum/gp_tmp/e9_env.sh
G=/DATA/Aurindum/GPUSwarm/experiments/gpu_paper; cd $G
export GP_OUT=$G/out PYTHONUTF8=1
PY=/DATA/Aurindum/conda/envs/gpuwork/bin/python
LOG=logs/e10_gpu_rerun.log

say() { echo "[$(date '+%F %T')] $*"; }
busy() { nvidia-smi --query-compute-apps=pid --format=csv,noheader | grep -c '[0-9]'; }
wait_gpu() {
  local free=0 said=0
  while [ $free -lt 2 ]; do
    if [ "$(busy)" = 0 ]; then free=$((free + 1)); else free=0; [ $said = 0 ] && say "GPU in use by another process: waiting" && said=1; fi
    [ $free -lt 2 ] && sleep 60
  done
  say "GPU free (two polls), load $(cut -d' ' -f1-3 /proc/loadavg)"
}
e10() {
  say "start e10 $*"
  $PY e10_patience/run_patience.py --role gpu "$@" >> $LOG 2>&1
  local rc=$?
  say "end e10 $* rc=$rc"
}

wait_gpu; e10 --arms woodbury_batch
wait_gpu; e10 --arms fast
wait_gpu; e10 --arms gpu_numpy --pdns pdn3 --runs 1
msg=$($PY supporting_codes/e10_projection.py --limit-h 6 2>&1); rc=$?
say "projection rc=$rc: $msg"
if [ $rc = 0 ]; then wait_gpu; e10 --arms gpu_numpy; fi

$PY e10_patience/compare_patience.py > logs/e10_compare.log 2>&1; rc1=$?
$PY make_paper_tables.py > logs/make_paper_tables.log 2>&1; rc2=$?
say "compare_patience rc=$rc1, make_paper_tables rc=$rc2, errors $(grep -cE '\[ERROR\]|Traceback' $LOG)"
say E10_RERUN_DONE
