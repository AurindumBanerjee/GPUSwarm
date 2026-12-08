"""
paper_outputs.py -- paper-facing e9 results from the tables of analyze_plateau.py (run that first).

Writes into out/paper/ (or --outdir), one set per swarm (--swarm, <sw> below):
  e9_plateau_<sw>.csv                   best-so-far against capacitor count: median / min / max over seeds, per PDN
  e9_plateau_<sw>_stops.csv             where patience 6, 12 and none stop (capacitors) and the best value there
  e9_plateau_<sw>_targets.csv           for every target level: seeds reaching it, and at how many capacitors
  e9_plateau_<sw>_below_reference.csv   every seed whose best goes below the board's reference level
  e9_plateau_<sw>_pdn3_seeds.csv        PDN 3: ratio per seed and capacitor count (at that count, and best so far)
  e9_plateau_<sw>.pdf                   one panel per board: median curve and min-max band, target levels as horizontal lines
Refuses to write if a board or seed is missing or a run did not visit every capacitor count (--partial overrides, for testing).
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "common"))
import numpy as np                     # noqa: E402
import pandas as pd                    # noqa: E402
import matplotlib                      # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt        # noqa: E402
from matplotlib.ticker import LogLocator, MaxNLocator, NullFormatter, ScalarFormatter   # noqa: E402
import gp_common as G                  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--swarm", default="50x15")
ap.add_argument("--runs", type=int, default=10)
ap.add_argument("--partial", action="store_true")
ap.add_argument("--outdir", default="")
args = ap.parse_args()
IN = os.path.join(G.OUT, "e9_plateau")
OUT = args.outdir or G.outdir("paper")
os.makedirs(OUT, exist_ok=True)
SW = [args.swarm]
TAG = f"e9_plateau_{args.swarm}"
# how each stored floor was obtained (GPUAll/targets_gpuall.json; spreads from the floor_pass log, GPUAll/run_gpuall.py rule)
REF_SOURCE = {"pdn1": "lowest peak reached in earlier studies (PSO_REF21)",
              "pdn2": "lowest peak reached in earlier long runs (PSO_PCB28)",
              "pdn3": "ratio 1; per rail from 3 untargeted searches: best (mer1, pll1v0, mphyvdd), median (mer2, pll1v8)",
              "pdn4": "median of 3 untargeted searches (spread 14.5 %)"}

C = pd.read_csv(os.path.join(IN, "plateau_curves.csv"))
R = pd.read_csv(os.path.join(IN, "plateau_runs.csv"), dtype={"patience": str})
C = C[C.swarm.isin(SW)]
R = R[R.swarm.isin(SW)]
cells, problems = {}, []
for pdn in G.PDNS:
    for sw in SW:
        p = os.path.join(IN, pdn, sw, "cell.json")
        if not os.path.exists(p):
            problems.append(f"{pdn} {sw}: not run")
            continue
        cells[(pdn, sw)] = json.load(open(p))
        c = C[(C.pdn == pdn) & (C.swarm == sw)]
        n = cells[(pdn, sw)]["n_pads"]
        per_run = c.groupby("run").n_caps.count()
        if len(per_run) != args.runs:
            problems.append(f"{pdn} {sw}: {len(per_run)}/{args.runs} seeds")
        if (per_run != n).any():
            problems.append(f"{pdn} {sw}: runs with fewer than {n} capacitor counts: {per_run[per_run != n].to_dict()}")
for x in problems:
    print("INCOMPLETE", x)
if problems and not args.partial:
    sys.exit("e9 is not complete: nothing written")

curve = C.groupby(["pdn", "swarm", "n_caps"]).best_so_far.agg(["median", "min", "max", "count"]).reset_index()
curve = curve.rename(columns={"median": "best_median", "min": "best_min", "max": "best_max", "count": "seeds"})
curve["unit"] = np.where(curve.pdn == "pdn3", "ratio", "ohm")
curve.to_csv(os.path.join(OUT, TAG + ".csv"), index=False)

stops = R.groupby(["pdn", "swarm", "patience"]).agg(
    seeds=("run", "size"), stop_caps_median=("stop_caps", "median"), stop_caps_min=("stop_caps", "min"),
    stop_caps_max=("stop_caps", "max"), best_median=("best", "median"), best_min=("best", "min"), best_max=("best", "max"),
    time_median_s=("time_s", "median")).reset_index()
stops.to_csv(os.path.join(OUT, TAG + "_stops.csv"), index=False)

rows = []
for (pdn, sw), cell in cells.items():
    c = C[(C.pdn == pdn) & (C.swarm == sw)]
    for lv, thr in sorted(cell["levels"].items()):
        for pat in ("6", "12", "none"):
            first = []
            seeds = 0
            for run, s in c.groupby("run"):
                seeds += 1
                stop = R[(R.pdn == pdn) & (R.swarm == sw) & (R.run == run) & (R.patience == pat)].stop_caps.iloc[0]
                hit = s[(s.best_so_far <= thr) & (s.n_caps <= stop)].n_caps
                if len(hit):
                    first.append(int(hit.min()))
            rows.append(dict(pdn=pdn, swarm=sw, level=lv, threshold=thr, patience=pat, seeds=seeds, reached=len(first),
                             fraction=len(first) / seeds if seeds else np.nan,
                             caps_median=float(np.median(first)) if first else np.nan,
                             caps_min=min(first) if first else np.nan, caps_max=max(first) if first else np.nan))
targets = pd.DataFrame(rows)
targets.to_csv(os.path.join(OUT, TAG + "_targets.csv"), index=False)

below = []
for (pdn, sw), cell in cells.items():
    ref = float(cell["floor"])
    for run, s in C[(C.pdn == pdn) & (C.swarm == sw)].groupby("run"):
        s = s.sort_values("n_caps")
        best = s.best_so_far.min()
        if best < ref:
            below.append(dict(pdn=pdn, swarm=sw, run=run, unit="ratio" if pdn == "pdn3" else "ohm", reference=ref, best=best,
                              below_pct=100 * (1 - best / ref), first_caps_below=int(s[s.best_so_far < ref].n_caps.iloc[0]),
                              best_caps=int(s[s.best_so_far <= best].n_caps.iloc[0]), reference_source=REF_SOURCE[pdn]))
below = pd.DataFrame(below, columns=["pdn", "swarm", "run", "unit", "reference", "best", "below_pct", "first_caps_below",
                                    "best_caps", "reference_source"])
below.to_csv(os.path.join(OUT, TAG + "_below_reference.csv"), index=False)
p3 = C[C.pdn == "pdn3"].sort_values(["run", "n_caps"])[["run", "n_caps", "cost", "best_so_far"]]
p3.rename(columns={"cost": "ratio_at_count", "best_so_far": "ratio_best_so_far"}).to_csv(os.path.join(OUT, TAG + "_pdn3_seeds.csv"), index=False)

plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "Nimbus Roman", "STIXGeneral", "DejaVu Serif"],
                     "mathtext.fontset": "stix", "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8, "xtick.labelsize": 8,
                     "ytick.labelsize": 8, "legend.fontsize": 8, "pdf.fonttype": 42, "axes.linewidth": 0.6, "lines.linewidth": 1.1})
STYLE = {SW[0]: ("#1f4e9c", "-")}
if len(SW) > 1:
    STYLE[SW[1]] = ("#c0392b", "--")
TITLE = {"pdn1": "PDN 1", "pdn2": "PDN 2", "pdn3": "PDN 3", "pdn4": "PDN 4"}
fig, axes = plt.subplots(2, 2, figsize=(7.16, 4.8))
for ax, pdn in zip(axes.ravel(), G.PDNS):
    for sw in SW:
        s = curve[(curve.pdn == pdn) & (curve.swarm == sw)]
        if s.empty:
            continue
        col, ls = STYLE.get(sw, ("0.2", "-"))
        ax.plot(s.n_caps, s.best_median, color=col, linestyle=ls, label=sw.replace("x", r"$\times$"))
        ax.fill_between(s.n_caps, s.best_min, s.best_max, color=col, alpha=0.18, linewidth=0)
    cell = next((v for (p, _), v in cells.items() if p == pdn), None)
    if cell:
        for lv, v in sorted(cell["levels"].items()):
            ax.axhline(v, color="0.35", linewidth=0.6, linestyle=":")
            ax.annotate(lv, xy=(1.005, v), xycoords=("axes fraction", "data"), va="center", ha="left", annotation_clip=False)
    if pdn in ("pdn1", "pdn4"):
        ax.set_yscale("log")
        ax.yaxis.set_major_locator(LogLocator(base=10, subs=(1.0, 2.0, 3.0, 4.0, 5.0, 7.0) if pdn == "pdn1" else (1.0, 2.0, 5.0)))
        ax.yaxis.set_major_formatter(ScalarFormatter())
        ax.yaxis.set_minor_formatter(NullFormatter())
    ax.set_title(TITLE[pdn])
    ax.set_xlabel("Number of capacitors")
    ax.set_ylabel("Best cost (ratio to rail references)" if pdn == "pdn3" else r"Best peak impedance ($\Omega$)")
    ax.margins(x=0.01)
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
axes[0, 0].legend(frameon=False, title="Swarm (median, min to max over seeds)", title_fontsize=8)
fig.tight_layout(w_pad=2.2, h_pad=1.0)
fig.savefig(os.path.join(OUT, TAG + ".pdf"))
fig.savefig(os.path.join(OUT, TAG + ".preview.png") if args.outdir else os.devnull, dpi=200, format="png")
plt.close(fig)

pd.set_option("display.width", 200)
print(stops.to_string(index=False))
print(targets[targets.patience == "none"].to_string(index=False))
print("SEEDS BELOW REFERENCE")
print(below.drop(columns="reference_source").to_string(index=False))
print("PDN3 best ratio per seed")
for run, s in p3.groupby("run"):
    i = s.cost.idxmin()
    print(f"  seed {run}: {s.cost.loc[i]:.4f} at {s.n_caps.loc[i]} capacitors")
print("wrote", OUT)
