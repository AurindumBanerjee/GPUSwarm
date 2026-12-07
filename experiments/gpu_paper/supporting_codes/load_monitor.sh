#!/bin/bash
# load_monitor.sh -- appends one line per minute to logs/load_during_run.log (read-only sampling):
# load averages, CPU% used by other users, number of GPU compute processes. Started by hand during the paper runs; stop it with
# `pkill -f "[l]oad_monitor"` when they end.
cd "$(dirname "$0")/.."
me=$(id -un)
while true; do
  l=$(cut -d' ' -f1-3 /proc/loadavg)
  oth=$(ps -eo user:20,pcpu --no-headers | awk -v me="$me" '$1!=me{s+=$2} END{printf "%.0f", s}')
  gp=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null | grep -c .)
  echo "$(date '+%F %T') load=$l other_users_cpu%=$oth gpu_procs=$gp"
  sleep 60
done >> "${LOAD_LOG:-logs/load_during_run.log}"
