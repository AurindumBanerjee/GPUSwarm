#!/bin/bash
# paper_waiter.sh -- starts the paper steps that need an idle GPU / CPU when the shared machine allows it.
# Reads only (nvidia-smi, /proc/loadavg, .done markers); never signals or touches any other process; never uses FORCE.
#   e0, e6  when the GPU has no compute process AND the 1-min load average < 2 (both have CPU timings)
#   e7      as soon as the GPU has no compute process (the load may be high; flagged in the README)
#   cmp     when e8 has finished (or is no longer running) and e0, e7, e6 are done or have failed
# A condition must hold on two consecutive polls (60 s apart). Priority when both conditions hold: e0, e6, e7.
# Each step is attempted once; a failed step is reported, not retried. e8 is started separately (CPU only).
# Deadline: WAIT_HOURS (default 48) after the start; then it logs what is still pending and exits with 3 (the user arranges a clean window).
#   cd /DATA/Aurindum/GPUSwarm/experiments/gpu_paper
#   nohup setsid bash supporting_codes/paper_waiter.sh > run_paper_waiter.out 2>&1 < /dev/null &
cd "$(dirname "$0")/.."
export PYTHONUTF8=1
log () { echo "[$(date '+%F %T')] $*"; }
gpu_procs () { nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null | grep -c .; }
load1 () { cut -d' ' -f1 /proc/loadavg; }
load_low () { awk -v l="$(load1)" 'BEGIN{exit !(l<2)}'; }
e8_running () { pgrep -f "[e]8_time_to_target/run_cpu_ttt.py" > /dev/null; }
mark () { [ -e out/.$1.done ] && echo done || { [ -n "${tried[$1]:-}" ] && echo FAILED || echo -; }; }
declare -A tried
deadline=$(( $(date +%s) + ${WAIT_HOURS:-48} * 3600 ))
log "waiter start (deadline $(date -d @$deadline '+%F %T')): e0,e6 need GPU free and load<2; e7 needs GPU free; cmp after e8"
last=""; gs=0; cs=0
run_step () {   # step name
  log "starting STEPS=$1 (GPU procs 0, load $(load1), no FORCE)"
  STEPS=$1 bash run_paper.sh >> run_paper_gpu.out 2>&1; rc=$?
  if [ $rc = 2 ]; then log "run_paper.sh refused (GPU taken again); will retry"; return; fi
  tried[$1]=1; [ -e out/.$1.done ] && log "$1 done" || log "$1 FAILED (logs/$1.log)"
}
while true; do
  if [ "$(date +%s)" -ge "$deadline" ]; then
    pend=""; for s in e0 e7 e6; do [ ! -e out/.$s.done ] && pend="$pend $s"; done
    log "DEADLINE reached: still pending:${pend:- none}; gpu_procs=$(gpu_procs) load=$(load1). Stopping; user to arrange a clean window."
    touch out/.waiter_deadline; exit 3
  fi
  gp=$(gpu_procs); ld=$(load1)
  [ "$gp" = 0 ] && gs=$((gs+1)) || gs=0
  { [ "$gp" = 0 ] && load_low; } && cs=$((cs+1)) || cs=0
  msg="gpu_procs=$gp load=$ld e0=$(mark e0) e7=$(mark e7) e6=$(mark e6) e8=$([ -e out/.e8.done ] && echo done || { e8_running && echo running || echo -; })"
  [ "$msg" != "$last" ] && { log "$msg"; last="$msg"; }
  pending () { [ ! -e out/.$1.done ] && [ -z "${tried[$1]:-}" ]; }
  if   pending e0 && [ $cs -ge 2 ]; then run_step e0; gs=0; cs=0; continue
  elif pending e6 && [ $cs -ge 2 ]; then run_step e6; gs=0; cs=0; continue
  elif pending e7 && [ $gs -ge 2 ]; then run_step e7; gs=0; cs=0; continue
  elif ! pending e0 && ! pending e6 && ! pending e7 && [ -z "${tried[cmp]:-}" ]; then
    if [ -e out/.e8.done ] || ! e8_running; then
      log "starting STEPS=cmp (e8 done=$([ -e out/.e8.done ] && echo yes || echo NO))"
      STEPS=cmp bash run_paper.sh >> run_paper_gpu.out 2>&1
      tried[cmp]=1; log "cmp finished"; log "WAITER_DONE"; exit 0
    fi
  fi
  sleep 60
done
