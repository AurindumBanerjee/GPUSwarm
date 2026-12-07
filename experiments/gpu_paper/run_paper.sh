#!/usr/bin/env bash
# run_paper.sh -- every run still needed for the EMC+SIPI draft, one after another (written 2026-12-07).
#
#   cd /DATA/Aurindum/GPUSwarm/experiments/gpu_paper
#   nohup setsid bash run_paper.sh > run_paper.out 2>&1 < /dev/null &
#
# Steps (in order; each resumable through out/.<step>.done, REDO=1 reruns; STEPS=... selects):
#   e0   bare CPU (Basic Python, NumPy, LAPACK solve) vs bare GPU (full inverse single/batched, Gauss-Jordan)     ~1 h    GPU + 1 core
#   e6   multi-core CPU throughput (solve, numpy; 1..32 cores) vs GPU throughput                                    ~1.2 h  CPU 32 cores + GPU
#   e7   fused kernel inside the PSO: torch vs fused vs fused_prune, time to target, pruned fraction                  ~0.5-1 h GPU
#   e7b  two-pass screening evaluator (fused_screen) vs torch and fused, out/e7b_fused_screen                              ~2 h    GPU
#   e8   CPU LAPACK-solve time to target on the GPUAll cells (AllCPU PSO, 50x15, 4 runs, canonical band)           ~2-4 h  CPU 28 cores
#   cmp  e8 comparison table (CPU solve vs GPUAll gpu_numpy / woodbury_batch / fast, + e7 arms) and out/paper/      minutes
# Env: PY, PDNS (pdn1..pdn4), FORCE=1 (start although other GPU jobs run), E8_SWARM (50x15), E8_PARALLEL (28), E8_CORES,
#      E6_CORES (logical CPU list, one per physical core; default 0..31), E6_SECONDS (60), E7_ARGS, E0_ARGS.
set -u
cd "$(dirname "$0")"
PY=${PY:-/DATA/Aurindum/conda/envs/gpuwork/bin/python}
export PY PYTHONUTF8=1 FUSED_KSWITCH=1000
export GPUSWARM_ROOT=${GPUSWARM_ROOT:-$(cd ../.. && pwd)}
export ALLCPU_GRID=${ALLCPU_GRID:-5g} ALLCPU_LIB=${ALLCPU_LIB:-murata}
export ALLCPU_TARGETS=${ALLCPU_TARGETS:-$GPUSWARM_ROOT/GPUAll/targets_gpuall.json}
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export GP_OUT=${GP_OUT:-$(pwd)/out}
PDNS=${PDNS:-pdn1,pdn2,pdn3,pdn4}
STEPS=${STEPS:-e0,e6,e7,e8,cmp}
ulimit -n "$(ulimit -Hn)" 2>/dev/null || true
mkdir -p "$GP_OUT" logs
echo "[$(date '+%F %T')] run_paper start steps=$STEPS pdns=$PDNS"

"$PY" -c "import torch,cupy,pandas,scipy,matplotlib;assert torch.cuda.is_available();print('env ok', torch.cuda.get_device_name(0), 'cupy', cupy.__version__)" || { echo "preflight failed"; exit 1; }
others=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null | grep -c .)
if [ "$others" -gt 0 ] && [ "${FORCE:-0}" != 1 ]; then
  echo "GPU has $others compute process(es) -- not starting (the user's jobs come first). FORCE=1 overrides."; exit 2
fi
load=$(cut -d' ' -f1 /proc/loadavg)
echo "load average $load (e6/e8 timings assume an otherwise idle CPU)"

step () {   # name, command...
  local name=$1; shift
  if [ -e "$GP_OUT/.$name.done" ] && [ "${REDO:-0}" != 1 ]; then echo "[skip] $name (done)"; return 0; fi
  echo "[$(date '+%F %T')] >>> $name"
  local t0=$(date +%s)
  if "$@" > "logs/$name.log" 2>&1; then
    touch "$GP_OUT/.$name.done"; echo "[$(date '+%F %T')] <<< $name ok ($(( $(date +%s) - t0 )) s)"
  else
    echo "[$(date '+%F %T')] !!! $name FAILED (logs/$name.log)"; tail -20 "logs/$name.log"
  fi
}

IFS=, read -ra S <<< "$STEPS"
for st in "${S[@]}"; do
  case $st in
    e0)  step e0 "$PY" e0_baselines/bench_baselines.py --pdns "$PDNS" ${E0_ARGS:-} ;;
    e6)  step e6 "$PY" e6_cpu_throughput/bench_cpu_throughput.py --pdns "$PDNS" --seconds "${E6_SECONDS:-60}" ${E6_CORES:+--cores $E6_CORES} ;;
    e7)  step e7 "$PY" e7_fused_pso/bench_fused_pso.py --pdns "$PDNS" ${E7_ARGS:-} ;;
    e7b) step e7b "$PY" e7_fused_pso/bench_fused_pso.py --pdns "$PDNS" --evaluators torch,fused,fused_screen --outname e7b_fused_screen ;;
    e8)  step e8 "$PY" e8_time_to_target/run_cpu_ttt.py --pdns "$PDNS" --swarm "${E8_SWARM:-50x15}" --parallel "${E8_PARALLEL:-28}" ${E8_CORES:+--cores $E8_CORES} ;;
    cmp) REDO=1 step cmp bash -c "\"$PY\" e8_time_to_target/compare_ttt.py --swarm \"${E8_SWARM:-50x15}\"; \"$PY\" make_paper_tables.py" ;;
    *)   echo "unknown step $st" ;;
  esac
done
echo "[$(date '+%F %T')] RUN_PAPER_DONE"
