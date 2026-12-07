"""
e9 -- run to plateau: how low does the peak go with no target and no early stop, and where would a patience rule have stopped?

AllCPU's own PSO (allcpu_core.run_pso) with GPUAll's `fast` evaluator, threshold = None, PATIENCE = None, no time limit: every run
visits every capacitor count 1..number of pads. Full objective of each PDN on its canonical band (PDN 3: the five-rail ratio objective).
The record keeps the best cost found at every capacitor count, so any stop rule can be applied afterwards (analyze_plateau.py).
Seeds are the study's seeds (run_id 1.. ), so runs 1-4 at 50x15 start like the GPUAll / e8 runs.
Before each run it waits while another process uses the GPU (the user's jobs come first); --no-wait disables that.
Resumable: a (PDN, swarm, run) that already has a record is skipped.

  python run_plateau.py [--pdns pdn1,pdn2,pdn3,pdn4] [--swarms 50x15,200x40] [--runs 10]
Outputs: out/e9_plateau/<pdn>/<swarm>/{results_long.jsonl, pool_stats.jsonl, run_<k>/}
"""
import argparse
import json
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "common"))
os.environ.setdefault("WARM_START_PCT", "20")        # as GPUAll (run_gpuall.py)

ap = argparse.ArgumentParser()
ap.add_argument("--pdns", default="pdn1,pdn2,pdn3,pdn4")
ap.add_argument("--swarms", default="50x15,200x40")
ap.add_argument("--runs", type=int, default=10)
ap.add_argument("--no-wait", action="store_true")
args = ap.parse_args()

import gp_common as G                  # noqa: E402
import allcpu_pdns as AP               # noqa: E402
import gpuall_eval as GE               # noqa: E402


def log(*x):
    print(time.strftime("[%F %T]"), *x, flush=True)


def others_on_gpu():
    try:
        out = subprocess.check_output(["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"], text=True)
    except Exception:
        return 0
    return sum(1 for p in out.split() if p.isdigit() and int(p) != os.getpid())


def wait_for_gpu():
    if args.no_wait or not others_on_gpu():
        return
    log("another process is on the GPU: waiting")
    free = 0
    while free < 2:                    # two free polls in a row
        time.sleep(60)
        free = 0 if others_on_gpu() else free + 1
    log("GPU free again")


failed = 0
for sw in args.swarms.split(","):
    P, I = (int(x) for x in sw.split("x"))
    for key in args.pdns.split(","):
        base = os.path.join(G.outdir("e9_plateau"), key, sw)
        res = os.path.join(base, "results_long.jsonl")
        done = set()
        if os.path.exists(res):
            done = {json.loads(l)["run_id"] for l in open(res) if l.strip()}
        todo = [k for k in range(1, args.runs + 1) if k not in done]
        if not todo:
            log(f"{key} {sw}: all {args.runs} runs done")
            continue
        wait_for_gpu()
        cell = AP.Cell(key, P, I)
        core = cell.core
        core._mask_cache.clear()
        core.PATIENCE = None
        core.TIME_LIMIT_S = 1e9
        core.N_PARTICLES, core.N_ITERATIONS = P, I
        band = G.default_band(core.BANDS)
        ev = GE.register(core, cell.prob)
        levels, info = cell.select_band(band)
        os.makedirs(base, exist_ok=True)
        json.dump(dict(pdn=key, swarm=sw, band=band, levels=levels, n_pads=len(cell.prob.pads), **info),
                  open(os.path.join(base, "cell.json"), "w"), indent=1)
        log(f"{key} {sw} {band}: {len(todo)} runs, floor {info['floor']:.6g}, bare {info['bare']:.6g}, pads {len(cell.prob.pads)}")
        for k in todo:
            wait_for_gpu()
            pool = GE.GpuPool(ev, "fast")
            try:
                r = core.run_pso(cell.prob, "fast", k, os.path.join(base, f"run_{k}"), res, pool=pool, out_root=base,
                                 threshold=None, level="plateau")
                with open(os.path.join(base, "pool_stats.jsonl"), "a") as fh:
                    fh.write(json.dumps({"run_id": k, **pool.stats()}) + "\n")
                log(f"  {key} {sw} run {k}: best {r['best_cost']:.6g} @ {r['best_n_caps']} caps, {r['total_wall_time_s']:.1f}s, "
                    f"{r['n_fitness_evals']} evals")
            except Exception as exc:                                     # noqa: BLE001
                failed += 1
                log(f"  [ERROR] {key} {sw} run {k}: {exc!r}")
log(f"E9_DONE failed={failed}")
sys.exit(1 if failed else 0)
