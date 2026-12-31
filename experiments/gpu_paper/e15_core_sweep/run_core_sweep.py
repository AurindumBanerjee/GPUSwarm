"""
e15 -- CPU core sweep in steps of 2: one PSO search on W = 1, 2, 4, 6, ..., 32 cores, repeated, with error bars.

Same search and pool as e12 (contiguous shares, cores filled socket 0 first), but: every even core count, repeats in random order,
search time only (e12 also counted the plots written after the search), and the core-time budget of every run (cpu_scaling_lib).
The particle ceiling P / ceil(P / W) is a staircase (50 particles: 10 at W = 10-12, 12.5 at 14-16, 16.7 at 18-24, 25 at 26-32);
steps of 2 show whether the measured speedup follows that staircase or bends at the socket boundary (16 -> 18).

  python run_core_sweep.py                    # PDN 1-4, 50x15, first 6 capacitor counts, 3 repeats
  python run_core_sweep.py --summary
Resumable. Outputs: out/e15_core_sweep/{machine.json, results.jsonl, sweep.csv, sweep_<swarm>_c<max caps>.png}
"""
import argparse
import json
import os
import random
import sys
import traceback

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "common"))
import cpu_scaling_lib as L            # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--pdns", default="pdn1,pdn2,pdn3,pdn4")
ap.add_argument("--workers", default="1," + ",".join(str(w) for w in range(2, 33, 2)))
ap.add_argument("--swarm", default="50x15")
ap.add_argument("--max-caps", type=int, default=6, help="capacitor counts per search; 0 = full early-stopping search")
ap.add_argument("--reps", type=int, default=3)
ap.add_argument("--summary", action="store_true")
args = ap.parse_args()
OUT = os.path.join(os.environ.get("GP_OUT", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "out")), "e15_core_sweep")
os.makedirs(OUT, exist_ok=True)
JL = os.path.join(OUT, "results.jsonl")
KEY = ["pdn", "swarm", "max_caps", "W", "rep"]


def run():
    L.append(os.path.join(OUT, "machine.json"), {**L.machine_info(), "args": vars(args)})
    have = {tuple(r[k] for k in KEY) for r in L.load(JL)}
    jobs = []
    random.seed(15)
    for rep in range(1, args.reps + 1):
        b = [dict(pdn=p, swarm=args.swarm, max_caps=args.max_caps, W=int(w), rep=rep) for p in args.pdns.split(",") for w in args.workers.split(",")]
        random.shuffle(b)
        jobs += [j for j in b if tuple(j[k] for k in KEY) not in have]
    bad = 0
    for i, j in enumerate(jobs):
        try:
            d = os.path.join(OUT, "runs", f"{j['swarm']}_c{j['max_caps']}", j["pdn"], f"W{j['W']}_rep{j['rep']}")
            rec = {**j, **L.run_search(j["pdn"], j["swarm"], j["W"], "packed", "base", "static", d, j["max_caps"] or None)}
        except Exception as e:                                        # noqa: BLE001
            traceback.print_exc()
            rec, bad = {**j, "error": repr(e)[:300]}, bad + 1
        L.append(JL, rec)
        print(f"[e15] {i + 1}/{len(jobs)}", json.dumps(rec, default=float), flush=True)
    return bad


def summary():
    import pandas as pd
    D = pd.DataFrame(L.load(JL))
    if D.empty:
        return
    key = ["pdn", "swarm", "max_caps"]
    one = D[D.W == 1].groupby(key).search_s.median()
    D["speedup"] = [one.get((r.pdn, r.swarm, r.max_caps), float("nan")) / r.search_s for r in D.itertuples()]
    g = D.groupby(key + ["W"])
    t = g.agg(reps=("rep", "size"), search_s=("search_s", "median"), speedup=("speedup", "median"), speedup_min=("speedup", "min"),
              speedup_max=("speedup", "max"), core_s=("core_s", "median"), busy=("busy", "median"), uneven=("uneven", "median"),
              variation=("variation", "median"), comm=("comm", "median"), serial=("serial", "median"), mhz=("mhz", "median")).reset_index()
    t["efficiency"] = t.speedup / t.W
    t["ceiling"] = [L.ceiling(int(r.swarm.split("x")[0]), r.W) for r in t.itertuples()]
    t["share_of_ceiling"] = t.speedup / t.ceiling
    b1 = t[t.W == 1].set_index(key).busy
    t["eval_slowdown"] = [r.busy / b1.get((r.pdn, r.swarm, r.max_caps), float("nan")) for r in t.itertuples()]
    same = D.groupby(key).agg(e=("evals", "nunique"), c=("best_cost", "nunique"))
    t["same_search"] = [bool((same.loc[(r.pdn, r.swarm, r.max_caps)] == 1).all()) for r in t.itertuples()]
    t.to_csv(os.path.join(OUT, "sweep.csv"), index=False)
    print(t[key + ["W", "reps", "search_s", "speedup", "speedup_min", "speedup_max", "ceiling", "efficiency", "eval_slowdown", "same_search"]].round(3).to_string())
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    for (sw, mc), d in t.groupby(["swarm", "max_caps"]):
        fig, axs = plt.subplots(1, 2, figsize=(8.4, 3.3))
        W = sorted(d.W.unique())
        axs[0].plot(W, W, "k--", lw=0.8, label="ideal")
        ws = range(1, max(W) + 1)
        axs[0].step(ws, [L.ceiling(int(sw.split("x")[0]), w) for w in ws], "k:", where="mid", lw=0.9, label="particle ceiling")
        for p, x in d.groupby("pdn"):
            axs[0].errorbar(x.W, x.speedup, yerr=[x.speedup - x.speedup_min, x.speedup_max - x.speedup], marker="o", ms=3, capsize=2, label=p.replace("pdn", "PDN "))
            axs[1].plot(x.W, x.eval_slowdown, marker="o", ms=3, label=p.replace("pdn", "PDN "))
        for ax, yl in zip(axs, ("speedup over 1 core", "time per evaluation / 1 core")):
            ax.axvline(len(next(iter(L.sockets().values()))), color="0.7", lw=0.8)
            ax.set(xlabel="CPU cores", ylabel=yl)
            ax.legend(fontsize=6)
            ax.grid(alpha=0.3)
        fig.tight_layout()
        fig.savefig(os.path.join(OUT, f"sweep_{sw}_c{mc}.png"), dpi=200)


if __name__ == "__main__":
    bad = 0 if args.summary else run()
    summary()
    print("wrote", OUT, "failed runs:", bad)
    sys.exit(1 if bad else 0)
