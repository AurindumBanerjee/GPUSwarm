#!/bin/bash
# e9 run to plateau: 50x15 first (analysed on its own), then 200x40
source /DATA/Aurindum/gp_tmp/e9_env.sh
G=/DATA/Aurindum/GPUSwarm/experiments/gpu_paper; cd $G
export GP_OUT=$G/out
PY=/DATA/Aurindum/conda/envs/gpuwork/bin/python
for sw in 50x15 200x40; do
  echo "[$(date '+%F %T')] e9 $sw start load $(cut -d' ' -f1-3 /proc/loadavg)"
  $PY e9_plateau/run_plateau.py --swarms $sw --runs 10 >> logs/e9.log 2>&1; echo "[$(date '+%F %T')] e9 $sw rc=$?"
  $PY e9_plateau/analyze_plateau.py > logs/e9_analyze.log 2>&1; echo "[$(date '+%F %T')] analyze rc=$?"
done
echo E9_ALL_DONE
