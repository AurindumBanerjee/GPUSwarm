#!/bin/bash
# e10 GPU queue (unattended). Waits for e9 (both swarms), then: woodbury_batch, fast, e10b, gpu_numpy (last, dropped if its
# projected total is over 6 h). Every step starts only after two free GPU polls in a row; nothing is ever forced or killed.
# At the end: waits for the e10 CPU jobs, then compare_patience.py and make_paper_tables.py. Nothing is committed.
source /DATA/Aurindum/gp_tmp/e9_env.sh
G=/DATA/Aurindum/GPUSwarm/experiments/gpu_paper; cd $G
export GP_OUT=$G/out PYTHONUTF8=1
PY=/DATA/Aurindum/conda/envs/gpuwork/bin/python
CONTEXT=$GPUSWARM_ROOT/CONTEXT.md

say() { echo "[$(date '+%F %T')] $*"; }
note() {   # new entry at the top of "## Log" in the server's CONTEXT.md
  say "$*"
  sed -i "0,/^## Log/s|^## Log.*|&\n- **$(date '+%Y-%m-%d %H:%M') IST, server, e10 GPU queue:** $(echo "$*" | tr '\n|' ' /')|" $CONTEXT
}
busy() { nvidia-smi --query-compute-apps=pid --format=csv,noheader | grep -c '[0-9]'; }
wait_gpu() {
  local free=0 said=0
  while [ $free -lt 2 ]; do
    if [ "$(busy)" = 0 ]; then free=$((free + 1)); else free=0; [ $said = 0 ] && say "GPU in use by another process: waiting" && said=1; fi
    [ $free -lt 2 ] && sleep 60
  done
  say "GPU free (two polls), load $(cut -d' ' -f1-3 /proc/loadavg)"
}
e10() { say "start e10 $*"; $PY e10_patience/run_patience.py --role gpu "$@" >> logs/e10_gpu.log 2>&1; say "end e10 $* rc=$?"; }

say "queue waiting for e9 (E9_ALL_DONE in run_e9.out)"
while ! grep -q E9_ALL_DONE run_e9.out; do
  if ! pgrep -u $USER -f "supporting_codes/run_e9.sh" > /dev/null && ! grep -q E9_ALL_DONE run_e9.out; then
    note "e9 runner ended without E9_ALL_DONE; queue stopped, no GPU step run."
    exit 1
  fi
  sleep 60
done
say "e9 finished; $(grep E9_DONE logs/e9.log | tr '\n' ' ')"
$PY e9_plateau/paper_outputs.py --swarm 200x40 > logs/e9_paper_200x40.log 2>&1; say "e9 200x40 paper outputs rc=$?"

wait_gpu; e10 --arms woodbury_batch
wait_gpu; e10 --arms fast
wait_gpu; say "start e10b"
FUSED_KSWITCH=1000 $PY e7_fused_pso/bench_fused_pso.py --no-target --patience 6 --patience-tol 1e-3 --max-caps 60 \
  --swarms 50x15 --runs 4 --evaluators torch,fused,fused_screen --outname e10b_fused_patience > logs/e10b.log 2>&1
rc=$?; f=out/e10b_fused_patience/identity.csv
if [ -f $f ]; then say "end e10b rc=$rc; identity.csv lines containing False: $(grep -c False $f)"; else say "end e10b rc=$rc; no identity.csv"; fi

wait_gpu; e10 --arms gpu_numpy --pdns pdn3 --runs 1
msg=$($PY supporting_codes/e10_projection.py --limit-h 6 2>&1); rc=$?
if [ $rc = 0 ]; then
  note "$msg. Running the rest of gpu_numpy."
  wait_gpu; e10 --arms gpu_numpy
elif [ $rc = 10 ]; then
  note "$msg. Rest of gpu_numpy SKIPPED (only PDN 3 run 1 exists; e0/e6 give its per-evaluation cost)."
else
  note "gpu_numpy projection failed ($msg). Rest of gpu_numpy not run."
fi

say "waiting for e10 CPU"
while ! grep -q E10_CPU_DONE run_e10_cpu.out; do
  pgrep -u $USER -f "run_patience.py --role cpu" > /dev/null || break
  sleep 60
done
$PY e10_patience/compare_patience.py > logs/e10_compare.log 2>&1; rc1=$?
$PY make_paper_tables.py > logs/make_paper_tables.log 2>&1; rc2=$?
note "finished. compare_patience rc=$rc1, make_paper_tables rc=$rc2, CPU done marker $(grep -c E10_CPU_DONE run_e10_cpu.out), [ERROR] lines in logs/e10_gpu.log $(grep -c '\[ERROR\]' logs/e10_gpu.log). Not committed."
say E10_QUEUE_DONE
