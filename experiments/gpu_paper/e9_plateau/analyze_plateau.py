"""
analyze_plateau.py -- apply stop rules afterwards to the e9 runs (run_plateau.py, which never stops early).

Stop rule "patience p": AllCPU's own rule (allcpu_core.run_pso): stop after p capacitor counts without a relative gain > PATIENCE_TOL
(1e-3) in the best cost of a count. p = 6 (GPUAll on PDN 3/4), 12, and "none" (all counts). Because the rule only truncates a run, the
truncated run is the run that rule would have produced. Evaluations = counts x particles x iterations; time = run-log timestamp of the
last count kept. Target levels are the ones in GPUAll/targets_gpuall.json (stored in cell.json by the runner).
Outputs: out/e9_plateau/{plateau_runs.csv, plateau_summary.csv, plateau_curves.csv, plateau_levels.csv, figures/plateau_<pdn>.png}
"""
import json
import os
import sys
from datetime import datetime

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "common"))
import numpy as np                     # noqa: E402
import pandas as pd                    # noqa: E402
import matplotlib                      # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt        # noqa: E402
import gp_common as G                  # noqa: E402

OUT = G.outdir("e9_plateau")
TOL = 1e-3
RULES = [("6", 6), ("12", 12), ("none", None)]


def stop_index(curve, patience):
    """index of the last capacitor count visited under the patience rule"""
    ref, no_gain = np.inf, 0
    for i, c in enumerate(curve):
        if c < ref * (1.0 - TOL):
            ref, no_gain = c, 0
        else:
            no_gain += 1
        if patience is not None and no_gain >= patience:
            return i
    return len(curve) - 1


def count_times(run_log):
    """seconds from RUN_START to the end of each capacitor count, from the run log"""
    t0, out = None, {}
    if os.path.exists(run_log):
        for line in open(run_log):
            try:
                t = datetime.strptime(line[:23], "%Y-%m-%d %H:%M:%S,%f")
            except ValueError:
                continue
            if "RUN_START" in line:
                t0, out = t, {}
            elif "n_caps=" in line and t0 is not None:
                out[int(line.split("n_caps=")[1].split()[0])] = (t - t0).total_seconds()
    return out


runs, curves, hits = [], [], []
for pdn in G.PDNS:
    pdir = os.path.join(OUT, pdn)
    if not os.path.isdir(pdir):
        continue
    for sw in sorted(os.listdir(pdir)):
        base = os.path.join(pdir, sw)
        res = os.path.join(base, "results_long.jsonl")
        if not os.path.exists(res):
            continue
        cell = json.load(open(os.path.join(base, "cell.json")))
        P, I = (int(x) for x in sw.split("x"))
        for line in open(res):
            r = json.loads(line)
            k, caps, c = r["run_id"], r["curve_caps"], np.array(r["curve_peak_ohm"], float)
            best_so_far = np.minimum.accumulate(c)
            times = count_times(os.path.join(base, f"run_{k}", f"run_{k}.log"))
            for n, v, b in zip(caps, c, best_so_far):
                curves.append(dict(pdn=pdn, swarm=sw, run=k, n_caps=n, cost=v, best_so_far=b, t_s=times.get(n, np.nan)))
            for name, p in RULES:
                i = stop_index(c, p)
                runs.append(dict(pdn=pdn, swarm=sw, run=k, patience=name, best=float(best_so_far[i]), stop_caps=caps[i],
                                 best_caps=caps[int(np.argmin(c[:i + 1]))], evals=caps[i] * P * I, time_s=times.get(caps[i], np.nan),
                                 final_best=float(best_so_far[-1])))
            for lv, thr in cell["levels"].items():
                j = np.nonzero(best_so_far <= thr)[0]
                for name, p in RULES:
                    ok = len(j) > 0 and j[0] <= stop_index(c, p)
                    hits.append(dict(pdn=pdn, swarm=sw, level=lv, thr=thr, patience=name, run=k, hit=bool(ok),
                                     first_caps=caps[j[0]] if ok else np.nan))

if not runs:
    sys.exit("no e9 records found")
R = pd.DataFrame(runs)
R.to_csv(os.path.join(OUT, "plateau_runs.csv"), index=False)
S = R.groupby(["pdn", "swarm", "patience"]).agg(n=("run", "size"), best_min=("best", "min"), best_median=("best", "median"),
                                                best_max=("best", "max"), stop_caps_median=("stop_caps", "median"),
                                                evals_median=("evals", "median"), time_median_s=("time_s", "median")).reset_index()
gap = (R.best / R.final_best - 1.0).groupby([R.pdn, R.swarm, R.patience]).median()
S["lost_vs_all_counts_pct"] = [100 * gap[(a, b, c)] for a, b, c in zip(S.pdn, S.swarm, S.patience)]
S.to_csv(os.path.join(OUT, "plateau_summary.csv"), index=False)
C = pd.DataFrame(curves)
C.to_csv(os.path.join(OUT, "plateau_curves.csv"), index=False)
H = pd.DataFrame(hits).groupby(["pdn", "swarm", "level", "thr", "patience"]).agg(
    runs=("run", "size"), hits=("hit", "sum"), first_caps_median=("first_caps", "median")).reset_index()
H.to_csv(os.path.join(OUT, "plateau_levels.csv"), index=False)

figs = os.path.join(OUT, "figures")
os.makedirs(figs, exist_ok=True)
for pdn, cp in C.groupby("pdn"):
    fig, ax = plt.subplots(figsize=(7, 4.2))
    for sw, s in cp.groupby("swarm"):
        g = s.groupby("n_caps").best_so_far
        line, = ax.plot(g.median().index, g.median().values, label=f"{sw} median of {s.run.nunique()}")
        ax.fill_between(g.min().index, g.min().values, g.max().values, color=line.get_color(), alpha=0.18, linewidth=0)
    lv = json.load(open(os.path.join(OUT, pdn, sorted(os.listdir(os.path.join(OUT, pdn)))[0], "cell.json")))["levels"]
    for name, v in lv.items():
        ax.axhline(v, color="0.5", linewidth=0.7, linestyle="--")
        ax.annotate(name, xy=(1.0, v), xycoords=("axes fraction", "data"), fontsize=7, va="center")
    ax.set_yscale("log")
    ax.set_xlabel("capacitor count")
    ax.set_ylabel("best peak so far (PDN 3: ratio to rail references)" if pdn == "pdn3" else "best peak so far (ohm)")
    ax.set_title(f"{pdn}: run to plateau (band = min-max)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(figs, f"plateau_{pdn}.png"), dpi=160)
    plt.close(fig)

pd.set_option("display.width", 200)
print(S.to_string(index=False))
print()
print(H[H.patience == "none"].to_string(index=False))
print("wrote", OUT)
