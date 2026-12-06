#!/usr/bin/env bash
# run_all.sh -- GPU-paper experiments e1..e5 on the server.
#
#   cd /DATA/Aurindum/GPUSwarm/experiments/gpu_paper
#   nohup setsid bash run_all.sh > run_all.out 2>&1 < /dev/null &
#
# Env (all optional)
#   STEPS=smoke,e1,e2,e3,e4,e5   steps to run, in this order (default: all)
#   PDNS=pdn1,pdn2,pdn3,pdn4     PDNs for every step
#   PY=/DATA/Aurindum/conda/envs/gpuwork/bin/python
#   GP_OUT=<dir>                 output root (default ./out)
#   FORCE=1                      start even if other processes are using the GPU (default: refuse -- the user's jobs come first)
#   REDO=1                       rerun steps that already have a .done marker
# Each step writes out/<step>/... and logs/<step>.log, then out/.<step>.done; rerunning skips finished steps (resumable).
set -u
cd "$(dirname "$0")"
HERE=$(pwd)
PY=${PY:-/DATA/Aurindum/conda/envs/gpuwork/bin/python}
STEPS=${STEPS:-smoke,e0,e1,e2,e3,e4,e5}
PDNS=${PDNS:-pdn1,pdn2,pdn3,pdn4}
export GP_OUT=${GP_OUT:-$HERE/out}
export GPUSWARM_ROOT=${GPUSWARM_ROOT:-$(cd ../.. && pwd)}
export ALLCPU_GRID=${ALLCPU_GRID:-5g} ALLCPU_LIB=${ALLCPU_LIB:-murata}
export ALLCPU_TARGETS=${ALLCPU_TARGETS:-$GPUSWARM_ROOT/GPUAll/targets_gpuall.json}
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
ulimit -n "$(ulimit -Hn)" 2>/dev/null || true
mkdir -p "$GP_OUT" logs

echo "[$(date '+%F %T')] gpu_paper start  steps=$STEPS pdns=$PDNS  root=$GPUSWARM_ROOT  out=$GP_OUT"

# ---- preflight
"$PY" - <<'EOF' || { echo "preflight failed"; exit 1; }
import torch, importlib
print("torch", torch.__version__, "cuda", torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else "")
assert torch.cuda.is_available(), "no CUDA device"
for m in ("cupy", "triton", "pandas", "matplotlib", "scipy"):
    try:
        print(m, importlib.import_module(m).__version__)
    except Exception as e:
        print(m, "MISSING", e)
EOF
for f in "$ALLCPU_TARGETS" "$GPUSWARM_ROOT/AllCPU/common/allcpu_pdns.py" "$GPUSWARM_ROOT/GPUAll/gpuall_eval.py"; do
  [ -e "$f" ] || { echo "missing $f"; exit 1; }
done
others=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null | grep -c .)
if [ "$others" -gt 0 ] && [ "${FORCE:-0}" != 1 ]; then
  echo "GPU has $others compute process(es) running -- not starting (the user's jobs take priority). Set FORCE=1 to override."
  nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader
  exit 2
fi

run_step () {   # name, command...
  local name=$1; shift
  if [ -e "$GP_OUT/.$name.done" ] && [ "${REDO:-0}" != 1 ]; then echo "[skip] $name (done)"; return 0; fi
  echo "[$(date '+%F %T')] >>> $name: $*"
  local t0=$(date +%s)
  if "$@" > "logs/$name.log" 2>&1; then
    touch "$GP_OUT/.$name.done"
    echo "[$(date '+%F %T')] <<< $name ok ($(( $(date +%s) - t0 )) s)"
  else
    echo "[$(date '+%F %T')] !!! $name FAILED (see logs/$name.log)"; tail -20 "logs/$name.log"
    return 1
  fi
}

IFS=, read -ra S <<< "$STEPS"
for st in "${S[@]}"; do
  case $st in
    smoke) GP_OUT=$GP_OUT/smoke run_step smoke "$PY" e1_fused_kernel/bench_fused.py --pdns pdn1 --ks 2,8,24 --B 20 --reps 2 ;;
    e0) OMP_NUM_THREADS=${E0_BLAS_THREADS:-1} OPENBLAS_NUM_THREADS=${E0_BLAS_THREADS:-1} MKL_NUM_THREADS=${E0_BLAS_THREADS:-1} run_step e0 "$PY" e0_baselines/bench_baselines.py --pdns "$PDNS" ${E0_ARGS:-} ;;
    e1) run_step e1 "$PY" e1_fused_kernel/bench_fused.py --pdns "$PDNS" ${E1_ARGS:-} ;;
    e2) run_step e2 "$PY" e2_layout_cache/bench_layout_cache.py --pdns "$PDNS" ${E2_ARGS:-} ;;
    e3) run_step e3 "$PY" e3_resident_pso/bench_resident.py --pdns "$PDNS" ${E3_ARGS:-} ;;
    e4) run_step e4 "$PY" e4_batching/bench_batching.py --pdns "$PDNS" ${E4_ARGS:-} ;;
    e5) run_step e5 "$PY" e5_roofline/bench_roofline.py --pdns "$PDNS" --synthetic "${E5_SYN:-41:1500:1,121:3000:5}" ${E5_ARGS:-} ;;
    *) echo "unknown step $st" ;;
  esac || { [ "${KEEP_GOING:-1}" = 1 ] || exit 1; }
done
echo "[$(date '+%F %T')] GPU_PAPER_DONE"
