"""
e8 -- time to target, CPU LAPACK solve vs the GPU arms (EMC+SIPI draft: the ISCAS-style time-to-target table).

The CPU side runs AllCPU's own PSO (AllCPU/common/allcpu_core.run_pso), the same PSO that GPUAll's exact arms (gpu_numpy,
woodbury_batch, fast) used, with the same seeds, swarms, bands, levels and stop rules -- so each CPU run follows the trajectory of the
corresponding GPUAll run and the times are directly comparable cell by cell (identity is checked by compare_ttt.py).
Jobs = PDN x level x run for the canonical band of each PDN and swarm --swarm, method --method (solve by default; numpy optional),
one single-thread process per job, pinned to its own core (--cores), --parallel jobs at a time, longest PDNs first. Resumable: a
job whose record already exists in results_long.jsonl is skipped.

  python run_cpu_ttt.py                 # scheduler
  python run_cpu_ttt.py --job pdn3 T2 1 solve 50x15    # one job (used by the scheduler)
Outputs: out/e8_time_to_target/cpu/<method>/<swarm>/<pdn>/results_long.jsonl (+ AllCPU run folders), logs/e8_jobs/*.log
Env: E8_SUBDIR (default "cpu"; "cpu_clean" = the clean rerun on an idle machine, logs in logs/e8_jobs_cpu_clean/);
     TIME_LIMIT_S (AllCPU's per-run wall limit, default 1800 s -- set 1e9 for no cap; the loaded run in cpu/ used the default).
"""
import argparse
import json
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "common"))

ap = argparse.ArgumentParser()
ap.add_argument("--pdns", default="pdn3,pdn4,pdn2,pdn1")
ap.add_argument("--swarm", default="50x15")
ap.add_argument("--method", default="solve")
ap.add_argument("--runs", type=int, default=4)
ap.add_argument("--parallel", type=int, default=28)
ap.add_argument("--cores", default="", help="logical CPUs, one per physical core (default 0..parallel-1)")
ap.add_argument("--job", nargs=5, metavar=("PDN", "LEVEL", "RUN", "METHOD", "SWARM"))
args = ap.parse_args()


def out_dir(method, swarm, pdn):
    import gp_common as G
    return os.path.join(G.OUT, "e8_time_to_target", os.environ.get("E8_SUBDIR", "cpu"), method, swarm, pdn)


def done_keys(path):
    ks = set()
    if os.path.exists(path):
        for line in open(path):
            try:
                r = json.loads(line)
                ks.add((r.get("threshold_level"), int(r.get("run_id", r.get("run", -1)))))
            except Exception:
                pass
    return ks


def run_job(pdn, level, run, method, swarm):
    for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[v] = "1"
    import gp_common as G
    import allcpu_pdns as AP
    P, I = (int(x) for x in swarm.split("x"))
    cell = AP.Cell(pdn, n_particles=P, n_iters=I)
    core = cell.core
    # same stop rule as GPUAll (run_gpuall.py prep_cell): PDN 3/4 stop after PATIENCE (6) capacitor counts without gain. Missing until
    # 2026-12-07: runs that GPUAll stopped by stagnation went on to all capacitors on the CPU, so their trajectories did not pair.
    core.PATIENCE = int(os.environ.get("PATIENCE", "6")) if pdn in ("pdn3", "pdn4") else None
    band = G.default_band(core.BANDS)
    levels, info = cell.select_band(band)
    od = out_dir(method, swarm, pdn)
    os.makedirs(od, exist_ok=True)
    res = os.path.join(od, "results_long.jsonl")
    rec = core.run_pso(cell.prob, method, int(run), os.path.join(od, band, level, f"run_{run}"), res,
                       threshold=float(levels[level]), level=level, out_root=od)
    print(json.dumps({k: rec.get(k) for k in ("threshold_level", "success", "time_to_target_s", "caps_at_target",
                                              "best_cost", "n_fitness_evals", "total_wall_time_s")}), flush=True)


def schedule():
    import gp_common as G
    import allcpu_pdns as AP
    logs = os.path.join(HERE, "..", "logs", "e8_jobs" if os.environ.get("E8_SUBDIR", "cpu") == "cpu" else "e8_jobs_" + os.environ["E8_SUBDIR"])
    os.makedirs(logs, exist_ok=True)
    cores = [int(c) for c in args.cores.split(",")] if args.cores else list(range(args.parallel))
    jobs = []
    for pdn in args.pdns.split(","):
        cell = AP.Cell(pdn)
        levels, _ = cell.select_band(G.default_band(cell.core.BANDS))
        lvls = list(levels)
        done = done_keys(os.path.join(out_dir(args.method, args.swarm, pdn), "results_long.jsonl"))
        for lv in sorted(lvls):
            for run in range(1, args.runs + 1):
                if (lv, run) not in done:
                    jobs.append((pdn, lv, run))
    print(f"[e8] {len(jobs)} CPU jobs ({args.method}, {args.swarm}), {len(cores)} cores", flush=True)
    free, running = list(cores), {}
    while jobs or running:
        while jobs and free:
            pdn, lv, run = jobs.pop(0)
            c = free.pop(0)
            lf = open(os.path.join(logs, f"{args.method}_{args.swarm}_{pdn}_{lv}_run{run}.log"), "w")
            p = subprocess.Popen(["taskset", "-c", str(c), sys.executable, os.path.abspath(__file__), "--job", pdn, lv, str(run),
                                  args.method, args.swarm], stdout=lf, stderr=subprocess.STDOUT)
            running[p] = (c, lf, (pdn, lv, run), time.time())
            print(f"[e8] start {pdn} {lv} run {run} on cpu {c}", flush=True)
        time.sleep(5)
        for p in list(running):
            if p.poll() is not None:
                c, lf, j, t0 = running.pop(p)
                lf.close()
                free.append(c)
                print(f"[e8] end {j} rc={p.returncode} {time.time() - t0:.0f}s", flush=True)
    print("[e8] all CPU jobs finished", flush=True)


if __name__ == "__main__":
    if args.job:
        run_job(*args.job)
    else:
        schedule()
