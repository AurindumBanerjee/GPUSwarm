"""
e10 -- end-to-end time under EARLY STOPPING (no target): CPU solve vs the GPU arms, same PSO, same seeds, same stop rule.

Why: e8 / GPUAll stopped each run at a target impedance. e10 asks the target-free question: how long does a complete search take
when it stops by patience, i.e. after PATIENCE capacitor counts in a row without a relative improvement > PATIENCE_TOL
(default 6 counts, 1e-3 = AllCPU's rule), on every PDN (GPUAll applied patience on PDN 3/4 only).
All arms run AllCPU's own PSO (allcpu_core.run_pso, c1 = c2 = 1.5, inertia 0.9 -> 0.4, 20 % warm start), threshold = None,
no time limit, capacitor counts up to the number of pads. Exact evaluators give identical trajectories, so each arm is timed on the
same search (checked by compare_patience.py: same evaluation count and best cost per run).

Arms
  cpu_solve       AllCPU "solve" (LAPACK solve), one single-thread process per run, pinned to its own physical core   (--role cpu)
  gpu_numpy       GPUAll full inverse on the GPU, one placement at a time                                              (--role gpu)
  woodbury_batch  GPUAll batched multi-port Woodbury, whole swarm per call                                             (--role gpu)
  fast            woodbury_batch + exact lower-bound pruning + cache                                                   (--role gpu)
Per arm: --pdns x runs 1..--runs, swarm --swarm. Resumable (existing records are skipped).

  python run_patience.py --role cpu [--parallel 28 --cores 2,3,...]     # scheduler for the CPU jobs
  python run_patience.py --role gpu [--arms woodbury_batch,fast,gpu_numpy]
  python run_patience.py --job <pdn> <run> cpu_solve <swarm>             # one CPU job (used by the scheduler)
Outputs: out/e10_patience/<arm>/<swarm>/<pdn>/{results_long.jsonl, pool_stats.jsonl, run folders}; logs/e10_jobs/*.log
"""
import argparse
import json
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "common"))
os.environ.setdefault("WARM_START_PCT", "20")

ap = argparse.ArgumentParser()
ap.add_argument("--role", choices=["cpu", "gpu"])
ap.add_argument("--pdns", default="pdn3,pdn4,pdn2,pdn1")
ap.add_argument("--swarm", default="50x15")
ap.add_argument("--runs", type=int, default=4)
ap.add_argument("--patience", type=int, default=int(os.environ.get("E10_PATIENCE", "6")))
ap.add_argument("--patience-tol", type=float, default=float(os.environ.get("E10_PATIENCE_TOL", "1e-3")))
ap.add_argument("--arms", default="woodbury_batch,fast,gpu_numpy", help="GPU arms, in this order")
ap.add_argument("--parallel", type=int, default=28)
ap.add_argument("--cores", default="")
ap.add_argument("--job", nargs=4, metavar=("PDN", "RUN", "ARM", "SWARM"))
args = ap.parse_args()


def log(*x):
    print(time.strftime("[%F %T]"), *x, flush=True)


def out_dir(arm, swarm, pdn):
    import gp_common as G
    if arm == "cpu_solve":                                     # E10_SUBDIR keeps a CPU rerun apart, e.g. cpu_clean
        arm = os.environ.get("E10_SUBDIR") or arm
    return os.path.join(G.OUT, os.environ.get("E10_OUTROOT", "e10_patience"), arm, swarm, pdn)   # e13 uses its own root


def done_runs(path):
    if not os.path.exists(path):
        return set()
    return {json.loads(l)["run_id"] for l in open(path) if l.strip()}


def prep(pdn, swarm):
    """AllCPU cell with the e10 stop rule; returns (cell, core, band)."""
    import gp_common as G
    import allcpu_pdns as AP
    P, I = (int(x) for x in swarm.split("x"))
    cell = AP.Cell(pdn, P, I)
    core = cell.core
    if hasattr(core, "_mask_cache"):
        core._mask_cache.clear()
    core.N_PARTICLES, core.N_ITERATIONS = P, I
    core.PATIENCE, core.PATIENCE_TOL = args.patience, args.patience_tol
    core.TIME_LIMIT_S = 1e9
    if os.environ.get("E10_C"):                  # e13: override c1 = c2 (AllCPU default 1.5)
        core.C1 = core.C2 = float(os.environ["E10_C"])
    band = G.default_band(core.BANDS)
    cell.select_band(band)                       # installs RANK_BAND and (PDN 3) the rail weights; levels are not used
    return cell, core, band


def run_one(pdn, run, arm, swarm, ev=None, cell=None, core=None):
    import gpuall_eval as GE
    od = out_dir(arm, swarm, pdn)
    os.makedirs(od, exist_ok=True)
    res = os.path.join(od, "results_long.jsonl")
    pool = GE.GpuPool(ev, arm) if arm in ("woodbury_batch", "fast") else None
    method = "solve" if arm == "cpu_solve" else arm
    r = core.run_pso(cell.prob, method, int(run), os.path.join(od, f"run_{run}"), res, pool=pool, out_root=od,
                     threshold=None, level="patience")
    if pool is not None:
        with open(os.path.join(od, "pool_stats.jsonl"), "a") as fh:
            fh.write(json.dumps({"run_id": int(run), **pool.stats()}) + "\n")
    log(f"{arm} {pdn} {swarm} run {run}: best {r['best_cost']:.6g} @ {r['best_n_caps']} caps, stagnated={r['stagnated']}, "
        f"{r['total_wall_time_s']:.1f}s, {r['n_fitness_evals']} evals")
    return r


def cpu_job(pdn, run, arm, swarm):
    for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[v] = "1"
    cell, core, band = prep(pdn, swarm)
    run_one(pdn, run, arm, swarm, cell=cell, core=core)


def cpu_schedule():
    logs = os.path.join(HERE, "..", "logs", "e10_jobs")
    os.makedirs(logs, exist_ok=True)
    cores = [int(c) for c in args.cores.split(",")] if args.cores else list(range(args.parallel))
    jobs = []
    for pdn in args.pdns.split(","):
        done = done_runs(os.path.join(out_dir("cpu_solve", args.swarm, pdn), "results_long.jsonl"))
        jobs += [(pdn, k) for k in range(1, args.runs + 1) if k not in done]
    log(f"[e10 cpu] {len(jobs)} jobs, {len(cores)} cores, patience {args.patience} tol {args.patience_tol}")
    free, running = list(cores), {}
    while jobs or running:
        while jobs and free:
            pdn, k = jobs.pop(0)
            c = free.pop(0)
            lf = open(os.path.join(logs, f"{os.environ.get('E10_SUBDIR') or 'cpu_solve'}_{args.swarm}_{pdn}_run{k}.log"), "w")
            p = subprocess.Popen(["taskset", "-c", str(c), sys.executable, os.path.abspath(__file__), "--job", pdn, str(k),
                                  "cpu_solve", args.swarm, "--patience", str(args.patience), "--patience-tol", str(args.patience_tol)],
                                 stdout=lf, stderr=subprocess.STDOUT)
            running[p] = (c, lf, (pdn, k), time.time())
            log(f"[e10 cpu] start {pdn} run {k} on cpu {c}")
        time.sleep(5)
        for p in list(running):
            if p.poll() is not None:
                c, lf, j, t0 = running.pop(p)
                lf.close()
                free.append(c)
                log(f"[e10 cpu] end {j} rc={p.returncode} {time.time() - t0:.0f}s")
    log("E10_CPU_DONE")


def gpu_all():
    import gp_common  # noqa: F401  (puts GPUAll/ on sys.path)
    import gpuall_eval as GE
    for arm in args.arms.split(","):
        for pdn in args.pdns.split(","):
            done = done_runs(os.path.join(out_dir(arm, args.swarm, pdn), "results_long.jsonl"))
            todo = [k for k in range(1, args.runs + 1) if k not in done]
            if not todo:
                continue
            cell, core, band = prep(pdn, args.swarm)
            ev = GE.register(core, cell.prob)
            for k in todo:
                try:
                    run_one(pdn, k, arm, args.swarm, ev=ev, cell=cell, core=core)
                except Exception as exc:                                         # noqa: BLE001
                    log(f"[ERROR] {arm} {pdn} run {k}: {exc!r}")
    log("E10_GPU_DONE")


if __name__ == "__main__":
    if args.job:
        cpu_job(args.job[0], int(args.job[1]), args.job[2], args.job[3])
    elif args.role == "cpu":
        cpu_schedule()
    elif args.role == "gpu":
        gpu_all()
    else:
        ap.error("--role cpu|gpu or --job")
