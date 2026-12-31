"""
cpu_scaling_lib.py -- shared by e14 (why multicore scaling falls short) and e15 (core sweep in steps of 2).

Worker processes are single-threaded (BLAS = 1), one per physical core. Costs are consumed in particle order, so the search path
does not depend on the number of workers. All search times are run_pso's own total_wall_time_s (the search only): plots and
result files written afterwards are NOT included (e12's wall_s included them, 1.3-5.7 s per run).
"""
import json
import multiprocessing as mp
import os
import resource
import shutil
import subprocess
import sys
import threading
import time
from multiprocessing.connection import wait as conn_wait

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

START_TIMEOUT = 1800          # s, loading a PDN and its library in 32 processes at once is slow
REUSE_ENV = {"MALLOC_MMAP_MAX_": "0", "MALLOC_TRIM_THRESHOLD_": str(1 << 40), "MALLOC_TOP_PAD_": str(1 << 26)}
BLOCK = 16                    # frequencies per block of the 'blocked' evaluation


# ------------------------------------------------------------------ machine
def sockets():
    """{socket: [logical cpu, ...]}, first hyperthread of every physical core; siblings() gives the second one"""
    out, seen, base = {}, set(), "/sys/devices/system/cpu"
    for c in sorted(int(d[3:]) for d in os.listdir(base) if d.startswith("cpu") and d[3:].isdigit()):
        try:
            pkg = int(open(f"{base}/cpu{c}/topology/physical_package_id").read())
            core = int(open(f"{base}/cpu{c}/topology/core_id").read())
        except OSError:
            continue
        if (pkg, core) not in seen:
            seen.add((pkg, core))
            out.setdefault(pkg, []).append(c)
    return out


def sibling(cpu):
    """the other hyperthread of the same core, or cpu itself"""
    try:
        s = open(f"/sys/devices/system/cpu/cpu{cpu}/topology/thread_siblings_list").read().strip().replace("-", ",").split(",")
        return next((int(x) for x in s if int(x) != cpu), cpu)
    except OSError:
        return cpu


def core_list(W, placement):
    """packed: fill socket 0, then socket 1. spread: alternate sockets. remote: packed cores (memory is placed on the other socket)."""
    s = sockets()
    keys = sorted(s)
    if placement == "spread":
        order = [s[k][i] for i in range(max(map(len, s.values()))) for k in keys if i < len(s[k])]
    else:
        order = [c for k in keys for c in s[k]]
    if W > len(order):
        raise ValueError(f"W={W} > {len(order)} physical cores")
    return order[:W]


def other_socket_core(cpu):
    """the core with the same position on another socket (cpu itself on a one-socket machine)"""
    s = sockets()
    pos = next(v.index(cpu) for v in s.values() if cpu in v)
    return next((v[pos % len(v)] for v in s.values() if cpu not in v), cpu)


def pin(cpu):
    os.sched_setaffinity(0, {cpu})


def machine_info():
    def rd(p):
        try:
            return open(p).read().strip()
        except OSError:
            return None
    d = dict(time=time.strftime("%F %T"), sockets=sockets(), thp=rd("/sys/kernel/mm/transparent_hugepage/enabled"),
             governor=rd("/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor"), perf_paranoid=rd("/proc/sys/kernel/perf_event_paranoid"),
             perf=shutil.which("perf"), loadavg=rd("/proc/loadavg"))
    for i in range(4):
        b = f"/sys/devices/system/cpu/cpu0/cache/index{i}"
        d[f"cache_{rd(b + '/level')}_{rd(b + '/type')}"] = rd(b + "/size")
    try:
        import numpy  # noqa: F401
        import threadpoolctl
        d["blas"] = threadpoolctl.threadpool_info()
    except Exception as e:                                            # noqa: BLE001
        d["blas"] = repr(e)
    return d


class Monitor(threading.Thread):
    """clock of the used cores (/proc/cpuinfo) and CPU use by everything else (/proc/stat), once a second"""

    def __init__(self, cpus):
        super().__init__(daemon=True)
        self.cpus, self.mhz, self.halt = set(cpus), [], threading.Event()

    def run(self):
        while not self.halt.wait(1.0):
            cur, vals = None, []
            with open("/proc/cpuinfo") as fh:
                for line in fh:
                    if line.startswith("processor"):
                        cur = int(line.split(":")[1])
                    elif line.startswith("cpu MHz") and cur in self.cpus:
                        vals.append(float(line.split(":")[1]))
            if vals:
                self.mhz.append(sum(vals) / len(vals))

    def result(self):
        self.halt.set()
        self.join()
        return sum(self.mhz) / len(self.mhz) if self.mhz else float("nan")


PERF_EVENTS = ("cycles:u", "instructions:u", "LLC-load-misses:u", "LLC-store-misses:u")


def perf_start(pids, seconds):
    if not shutil.which("perf"):
        return None
    try:
        return subprocess.Popen(["perf", "stat", "-x", ",", "-e", ",".join(PERF_EVENTS), "-p", ",".join(map(str, pids)),
                                 "sleep", str(seconds)], stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
    except OSError:
        return None


def perf_read(p):
    """event totals; {} when perf is missing or not permitted"""
    if p is None:
        return {}
    try:
        err = p.communicate(timeout=60)[1]
    except subprocess.TimeoutExpired:
        p.kill()
        return {}
    out = {}
    for line in err.splitlines():
        f = line.split(",")
        for e in PERF_EVENTS:
            if len(f) > 2 and f[2] == e:
                try:
                    out[e.replace(":u", "")] = float(f[0])
                except ValueError:
                    pass
    return out


# ------------------------------------------------------------------ problem and evaluation variants
def setup(pdn, swarm):
    import gp_common as G
    import allcpu_pdns as AP
    P, I = (int(x) for x in swarm.split("x"))
    cell = AP.Cell(pdn, P, I)
    core = cell.core
    if hasattr(core, "_mask_cache"):
        core._mask_cache.clear()
    core.PATIENCE, core.PATIENCE_TOL, core.TIME_LIMIT_S = 6, 1e-3, 1e9           # the stop rule of e10/e12
    cell.select_band(G.default_band(core.BANDS))
    return cell


def eval_staged(core, prob, config, t):
    """core.peaks_all_bands(..., 'solve') written out, with the time of every stage added to t[0..4]:
    copy Y | add capacitors | build right-hand side | solve | magnitude and band maximum"""
    import numpy as np
    c0 = time.perf_counter()
    A = prob.y.copy()
    c1 = time.perf_counter()
    d = core.library()["d"]
    for cap, port in config:
        A[:, port, port] += d[cap]
    c2 = time.perf_counter()
    E = np.zeros((prob.F, prob.N, prob.n_obs))
    for k in range(prob.n_obs):
        E[:, k, k] = 1.0
    E = E.astype(np.complex128)
    c3 = time.perf_counter()
    X = np.linalg.solve(A, E)
    c4 = time.perf_counter()
    Z = np.abs(np.stack([X[:, k, k] for k in range(prob.n_obs)], axis=1))
    out = {b: Z[core.band_mask(b)].max(axis=0) for b in core.BANDS}
    c5 = time.perf_counter()
    for i, v in enumerate((c1 - c0, c2 - c1, c3 - c2, c4 - c3, c5 - c4)):
        t[i] += v
    return out


def eval_blocked(core, prob, config, block=BLOCK):
    """the same solves, `block` frequencies at a time, so that the working arrays stay in the core's own cache"""
    import numpy as np
    d = core.library()["d"]
    E = np.zeros((block, prob.N, prob.n_obs), dtype=np.complex128)
    for k in range(prob.n_obs):
        E[:, k, k] = 1.0
    Z = np.empty((prob.F, prob.n_obs))
    try:
        for a in range(0, prob.F, block):
            b = min(a + block, prob.F)
            A = prob.y[a:b].copy()
            for cap, port in config:
                A[:, port, port] += d[cap][a:b]
            X = np.linalg.solve(A, E[:b - a])
            for k in range(prob.n_obs):
                Z[a:b, k] = np.abs(X[:, k, k])
    except np.linalg.LinAlgError:
        return {b: np.full(prob.n_obs, 1e200) for b in core.BANDS}
    return {b: Z[core.band_mask(b)].max(axis=0) for b in core.BANDS}


def evaluator(variant, core, prob):
    if variant == "blocked":
        return lambda c: eval_blocked(core, prob, c)
    return lambda c: core.peaks_all_bands(prob, c, "solve")          # 'base' and 'reuse' run the production function


class variant_env:
    """'reuse': glibc keeps freed memory instead of returning it to the kernel (read by malloc when a process starts)"""

    def __init__(self, variant):
        self.on = variant == "reuse"

    def __enter__(self):
        if self.on:
            os.environ.update(REUSE_ENV)

    def __exit__(self, *a):
        if self.on:
            for k in REUSE_ENV:
                os.environ.pop(k, None)


# ------------------------------------------------------------------ worker pool with exact time accounting
def _search_worker(conn, pdn, swarm, variant, cpu):
    try:
        pin(cpu)
        if variant == "null":
            f = None
        else:
            cell = setup(pdn, swarm)
            f = evaluator(variant, cell.core, cell.prob)
            f([(0, int(cell.prob.pads[0]))])                                          # warm-up
        conn.send("ready")
        while True:
            msg = conn.recv()
            if msg is None:
                return
            t0 = time.perf_counter()
            out = [f(c) if f else None for c in msg]
            conn.send((out, time.perf_counter() - t0))
    except EOFError:
        return
    except Exception as e:                                                            # noqa: BLE001
        conn.send(repr(e))


class Pool:
    """map(fn, configs) for run_pso. schedule: static = contiguous chunks (as e12), dynamic = one particle at a time."""

    def __init__(self, W, pdn, swarm, variant, cpus, schedule="static"):
        self.W, self.schedule, self.iters, self._end = W, schedule, [], None
        ctx = mp.get_context("spawn")
        self.conns, self.procs = [], []
        with variant_env(variant):
            for i in range(W):
                a, b = ctx.Pipe()
                p = ctx.Process(target=_search_worker, args=(b, pdn, swarm, variant, cpus[i]), daemon=True)
                p.start()
                b.close()
                self.conns.append(a)
                self.procs.append(p)
        for c in self.conns:
            if not c.poll(START_TIMEOUT):
                self.shutdown()
                raise TimeoutError("worker did not start")
            self._get(c, "ready")

    def _get(self, c, expect=None):
        r = c.recv()
        if isinstance(r, str) and r != expect:
            self.shutdown()
            raise RuntimeError(f"worker: {r}")
        return r

    def map(self, fn, configs):
        t0 = time.perf_counter()
        configs = list(configs)
        n, W = len(configs), self.W
        busy, count, out = [0.0] * W, [0] * W, [None] * n
        if self.schedule == "static":
            cuts = [round(i * n / W) for i in range(W + 1)]
            for i, c in enumerate(self.conns):
                if cuts[i + 1] > cuts[i]:
                    c.send(configs[cuts[i]:cuts[i + 1]])
            for i, c in enumerate(self.conns):
                if cuts[i + 1] > cuts[i]:
                    r, busy[i] = self._get(c)
                    out[cuts[i]:cuts[i + 1]] = r
                    count[i] = cuts[i + 1] - cuts[i]
        else:
            nxt, job, idx = 0, {}, {c: i for i, c in enumerate(self.conns)}
            for c in self.conns[:n]:
                c.send([configs[nxt]])
                job[c] = nxt
                nxt += 1
            while job:
                for c in conn_wait(list(job)):
                    r, t = self._get(c)
                    out[job.pop(c)] = r[0]
                    busy[idx[c]] += t
                    count[idx[c]] += 1
                    if nxt < n:
                        c.send([configs[nxt]])
                        job[c] = nxt
                        nxt += 1
        t1 = time.perf_counter()
        self.iters.append(dict(n=n, map=t1 - t0, outside=0.0 if self._end is None else t0 - self._end, busy=sum(busy),
                               busy_max=max(busy), count_max=max(count)))
        self._end = t1
        return out

    def shutdown(self):
        for c in self.conns:
            try:
                c.send(None)
            except (OSError, ValueError):
                pass
        for p in self.procs:
            p.join(timeout=10)
            if p.is_alive():
                p.terminate()


def accounting(iters, wall, W):
    """Core-time budget W * wall = busy + idle, split without remainder (all in core-seconds):
      busy        time inside evaluations (useful work + slowdown; split in the summary with the 1-core time)
      uneven      idle because particles do not divide evenly over the cores (the particle ceiling)
      variation   idle because equal shares take unequal time (stragglers)
      comm        idle while particles are sent and costs collected
      serial      idle while the main process updates the swarm, plus the remainder of the search time"""
    s = {k: sum(d[k] for d in iters) for k in ("map", "outside", "busy", "busy_max")}
    uneven = sum(d["busy"] / d["n"] * (W * d["count_max"] - d["n"]) for d in iters)
    return dict(core_s=W * wall, busy=s["busy"], uneven=uneven, variation=W * s["busy_max"] - s["busy"] - uneven,
                comm=W * (s["map"] - s["busy_max"]), serial=W * (wall - s["map"]))


def run_search(pdn, swarm, W, placement, variant, schedule, out_dir, max_caps, run=1, main_free=False):
    """one distributed search; returns a flat record"""
    cell = setup(pdn, swarm)
    cpus = core_list(W, placement)
    main_cpu = cpus[0]
    if main_free:                                                     # main process on a core that no worker uses
        spare = [c for c in core_list(sum(map(len, sockets().values())), "packed") if c not in cpus]
        main_cpu = spare[-1] if spare else sibling(cpus[0])
    pin(main_cpu)
    pool = Pool(W, pdn, swarm, variant, cpus, schedule)
    try:
        mon = Monitor(cpus)
        mon.start()
        os.makedirs(out_dir, exist_ok=True)
        r = cell.core.run_pso(cell.prob, "solve", run, os.path.join(out_dir, f"run_{run}"), os.path.join(out_dir, "results_long.jsonl"),
                              pool=pool, out_root=out_dir, level="patience", max_caps=max_caps)
        mhz = mon.result()
    finally:
        pool.shutdown()
    wall = r["total_wall_time_s"]
    return dict(search_s=wall, evals=r["n_fitness_evals"], best_cost=r["best_cost"], best_n_caps=r["best_n_caps"], iters=len(pool.iters),
                mhz=mhz, loadavg=open("/proc/loadavg").read().split()[0], main_cpu=main_cpu, **accounting(pool.iters, wall, W))


# ------------------------------------------------------------------ independent workers (no coordination)
KINDS = ("base", "staged", "reuse", "blocked", "resident", "triad")


def _free_worker(kind, pdn, k, seconds, cpu, mem_cpu, seed, barrier, q):
    """resident: repeated solves of one 16-matrix block (private cache only: shows the clock). triad: a = b + s c on 3 x 64 MB
    (memory only). others: real evaluations of random placements."""
    try:
        import numpy as np
        pin(mem_cpu)                                                  # first touch: Y and the library live on this core's socket
        t = [0.0] * 5
        if kind == "triad":
            pin(cpu)
            n = 8 << 20
            a, b, c = np.zeros(n), np.ones(n), np.full(n, 2.0)

            def f(i):
                np.multiply(c, 3.0, out=a)
                np.add(a, b, out=a)
        else:
            cell = setup(pdn, "50x15")
            core, prob = cell.core, cell.prob
            g = np.random.default_rng(seed)
            C = core.library()["d"].shape[0]
            k = min(k, len(prob.pads))
            cfg = [list(zip(g.integers(0, C, k).tolist(), g.choice(prob.pads, k, replace=False).tolist())) for _ in range(64)]
            pin(cpu)
            if kind == "resident":
                A, E = prob.y[:BLOCK].copy(), np.zeros((BLOCK, prob.N, prob.n_obs), dtype=np.complex128)
                E[:, 0, 0] = 1.0

                def f(i):
                    np.linalg.solve(A, E)
            elif kind == "staged":
                def f(i):
                    eval_staged(core, prob, cfg[i % 64], t)
            else:
                ev = evaluator(kind, core, prob)

                def f(i):
                    ev(cfg[i % 64])
        for i in range(2):
            f(i)
        t[:] = [0.0] * 5
        barrier.wait(START_TIMEOUT)
        u0 = resource.getrusage(resource.RUSAGE_SELF)
        t0, n = time.perf_counter(), 0
        while time.perf_counter() - t0 < seconds or n == 0:
            f(n)
            n += 1
        el = time.perf_counter() - t0
        u1 = resource.getrusage(resource.RUSAGE_SELF)
        q.put(dict(n=n, el=el, minflt=u1.ru_minflt - u0.ru_minflt, sys=u1.ru_stime - u0.ru_stime,
                   nivcsw=u1.ru_nivcsw - u0.ru_nivcsw, stages=[v / n for v in t]))
    except Exception as e:                                            # noqa: BLE001
        barrier.abort()
        q.put(dict(error=repr(e)))


def run_free(kind, pdn, W, placement, seconds, k=8):
    ctx = mp.get_context("spawn")
    cpus = core_list(W, placement)
    mem = [other_socket_core(c) if placement == "remote" else c for c in cpus]
    bar, q = ctx.Barrier(W + 1), ctx.Queue()
    with variant_env(kind):
        ps = [ctx.Process(target=_free_worker, args=(kind, pdn, k, seconds, cpus[i], mem[i], 100 + i, bar, q), daemon=True) for i in range(W)]
        for p in ps:
            p.start()
    try:
        try:
            bar.wait(START_TIMEOUT)
        except threading.BrokenBarrierError:
            raise RuntimeError(f"worker failed: {q.get(timeout=30)}")
        mon = Monitor(cpus)
        mon.start()
        perf = perf_start([p.pid for p in ps], max(1.0, seconds - 1))
        res = [q.get(timeout=seconds + 600) for _ in range(W)]
        mhz, pc = mon.result(), perf_read(perf)
        bad = [r for r in res if "error" in r]
        if bad:
            raise RuntimeError(str(bad[0]))
    finally:
        for p in ps:
            p.join(timeout=20)
            if p.is_alive():
                p.terminate()
    n = sum(r["n"] for r in res)
    per = [r["el"] / r["n"] for r in res]
    rec = dict(s_per_op=sum(per) / W, s_per_op_min=min(per), s_per_op_max=max(per), ops_per_s=sum(1 / x for x in per), ops=n, mhz=mhz,
               minflt_per_op=sum(r["minflt"] for r in res) / n, sys_share=sum(r["sys"] for r in res) / sum(r["el"] for r in res),
               nivcsw_per_s=sum(r["nivcsw"] for r in res) / sum(r["el"] for r in res), loadavg=open("/proc/loadavg").read().split()[0])
    if kind == "staged":
        for i, nm in enumerate(("copy", "stamp", "rhs", "solve", "reduce")):
            rec["t_" + nm] = sum(r["stages"][i] for r in res) / W
    if kind == "triad":
        rec["gb_per_s"] = rec["ops_per_s"] * 5 * (8 << 20) * 8 / 1e9          # c, a (write); a, b, a (write)
    for e, v in pc.items():
        rec["perf_" + e] = v
    return rec


# ------------------------------------------------------------------ records
def append(path, rec):
    with open(path, "a") as fh:
        fh.write(json.dumps(rec, default=float) + "\n")


def load(path):
    if not os.path.exists(path):
        return []
    return [r for r in (json.loads(x) for x in open(path) if x.strip()) if "error" not in r]


def ceiling(P, W):
    return P / -(-P // W)
