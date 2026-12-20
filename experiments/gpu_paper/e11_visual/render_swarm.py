"""
e11 -- render a recorded PSO search (record_swarm.py output) as MP4 and GIF.

Panels (16:9):
  left         impedance view: bare PDN (grey), every particle's current curve (faint), global best so far (bold), target if any
  right top    every particle's cost per iteration (dots), global best (line), stage boundaries (capacitor count N)
  right bottom candidate ports occupied by the global-best placement
One frame per PSO iteration; pauses on the last frame. Needs matplotlib and ffmpeg (falls back to a GIF via Pillow without ffmpeg).

  python render_swarm.py <recording.pkl> [--fps 12] [--out <dir>] [--every 1] [--gif-width 960] [--max-frames N]
"""
import argparse
import os
import pickle
import shutil
import subprocess

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection

ap = argparse.ArgumentParser()
ap.add_argument("pkl")
ap.add_argument("--fps", type=int, default=12)
ap.add_argument("--out", default=None)
ap.add_argument("--every", type=int, default=1, help="use every n-th iteration")
ap.add_argument("--gif-width", type=int, default=960)
ap.add_argument("--max-frames", type=int, default=0)
ap.add_argument("--hold", type=float, default=3.0, help="seconds to hold the last frame")
args = ap.parse_args()

D = pickle.load(open(args.pkl, "rb"))
meta, frames = D["meta"], D["frames"][::args.every]
if args.max_frames:
    frames = frames[:args.max_frames]
out = args.out or os.path.dirname(os.path.abspath(args.pkl))
stem = os.path.splitext(os.path.basename(args.pkl))[0]
f = np.asarray(meta["freq"])
bare = np.asarray(meta["bare"])
ratio = meta.get("unit") == "ratio"
ylab = "cost (peak / reference, max over rails)" if ratio else "|Z| at the observation port (Ω)"
pads = list(np.asarray(meta["pads"]))
thr = meta.get("threshold")

plt.rcParams.update({"font.family": "serif", "font.size": 13, "axes.grid": True, "grid.alpha": 0.25})
C_BARE, C_SWARM, C_BEST, C_TGT = "#7f7f7f", "#4c8bd6", "#c8411b", "#2a9d3c"

fig = plt.figure(figsize=(16, 9), dpi=120, facecolor="white")
gs = fig.add_gridspec(2, 2, width_ratios=[1.55, 1], height_ratios=[1.6, 1], wspace=0.22, hspace=0.38,
                      left=0.06, right=0.98, top=0.88, bottom=0.08)
axZ, axC, axP = fig.add_subplot(gs[:, 0]), fig.add_subplot(gs[0, 1]), fig.add_subplot(gs[1, 1])

allc = np.concatenate([fr["curves"].ravel() for fr in frames])
lo = max(np.nanpercentile(allc, 0.5), 1e-12) * 0.7
hi = max(bare.max(), np.nanpercentile(allc, 99.5)) * 1.4
axZ.set_xscale("log"); axZ.set_yscale("log")
axZ.set_xlim(f.min(), f.max()); axZ.set_ylim(lo, hi)
axZ.set_xlabel("frequency (Hz)"); axZ.set_ylabel(ylab)
axZ.plot(f, bare, color=C_BARE, lw=2.0, label="bare PDN (no capacitors)")
if thr is not None:
    axZ.axhline(thr, color=C_TGT, lw=1.6, ls="--", label=f"target {thr:.4g}")
swarm = LineCollection([], colors=C_SWARM, linewidths=0.8, alpha=0.18)
axZ.add_collection(swarm)
best_line, = axZ.plot([], [], color=C_BEST, lw=2.6, label="global best so far")
axZ.plot([], [], color=C_SWARM, lw=1.5, alpha=0.6, label="particles (current iteration)")
axZ.legend(loc="lower left", fontsize=11, framealpha=0.9)

n_it = len(frames)
costs_all = np.concatenate([fr["cost"] for fr in frames])
finite = costs_all[np.isfinite(costs_all) & (costs_all < 1e100)]
axC.set_xlim(0, n_it); axC.set_yscale("log")
axC.set_ylim(finite.min() * 0.95, min(np.percentile(finite, 99), finite.max()) * 1.1)
axC.set_xlabel("PSO iteration (all stages)"); axC.set_ylabel("cost")
axC.set_title("particle costs and global best", fontsize=13)
dots = axC.scatter([], [], s=6, color=C_SWARM, alpha=0.35)
gline, = axC.plot([], [], color=C_BEST, lw=2.2)
if thr is not None:
    axC.axhline(thr, color=C_TGT, lw=1.3, ls="--")
prev = None
for i, fr in enumerate(frames):
    if fr["n_caps"] != prev:
        axC.axvline(i, color="k", lw=0.5, alpha=0.25)
        if fr["n_caps"] % 2 == 1 or fr["n_caps"] < 4:
            axC.text(i + 0.5, axC.get_ylim()[1], f"N={fr['n_caps']}", fontsize=8, va="top", color="#555")
        prev = fr["n_caps"]

axP.set_xlim(-0.6, len(pads) - 0.4); axP.set_ylim(-0.6, 0.6)
axP.set_yticks([]); axP.grid(False)
axP.set_xticks(range(len(pads)))
axP.set_xticklabels([str(p + 1) for p in pads], fontsize=8 if len(pads) <= 30 else 5, rotation=0 if len(pads) <= 30 else 90)
axP.set_xlabel("candidate port (observation port excluded)")
axP.set_title("ports used by the global best", fontsize=13)
cells = axP.scatter(range(len(pads)), [0] * len(pads), s=380 if len(pads) <= 30 else 60, marker="s",
                    c=["#e6e6e6"] * len(pads), edgecolors="#999")
title = fig.suptitle("", fontsize=18)
info = fig.text(0.06, 0.925, "", fontsize=12, color="#333")

xs, ys, gx, gy = [], [], [], []
best_cost, best_curve, best_ports = np.inf, None, ()
tmp = os.path.join(out, f".{stem}_frames")
os.makedirs(tmp, exist_ok=True)
for i, fr in enumerate(frames):
    c = fr["cost"]
    ok = np.isfinite(c) & (c < 1e100)
    j = int(np.argmin(np.where(ok, c, np.inf)))
    if c[j] < best_cost:
        best_cost, best_curve, best_ports = float(c[j]), fr["curves"][j], tuple(int(q) for q in fr["ports"][j])
    segs = [np.column_stack([f, np.clip(cv, lo, hi)]) for cv in fr["curves"]]
    swarm.set_segments(segs)
    best_line.set_data(f, np.clip(best_curve, lo, hi))
    xs += [i] * int(ok.sum()); ys += list(c[ok])
    gx.append(i); gy.append(best_cost)
    dots.set_offsets(np.column_stack([xs, ys]))
    gline.set_data(gx, gy)
    cells.set_facecolors([C_BEST if p in best_ports else "#e6e6e6" for p in pads])
    title.set_text(f"PSO on PDN {meta['pdn'][-1]} ({meta['n_ports']} ports): adding capacitors one at a time")
    unit = "" if ratio else " Ω"
    info.set_text(f"capacitors N = {fr['n_caps']}   iteration {fr['it'] + 1}   "
                  f"global best = {best_cost:.4g}{unit}   swarm {meta['swarm']}, "
                  + ("early stopping (6 counts, 0.1 %)" if thr is None else f"target {thr:.4g}{unit}"))
    fig.savefig(os.path.join(tmp, f"f{i:05d}.png"), dpi=120)
n = len(frames)
for h in range(int(args.hold * args.fps)):                     # hold the last frame
    shutil.copy(os.path.join(tmp, f"f{n - 1:05d}.png"), os.path.join(tmp, f"f{n + h:05d}.png"))

mp4, gif = os.path.join(out, stem + ".mp4"), os.path.join(out, stem + ".gif")
if shutil.which("ffmpeg"):
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", str(args.fps), "-i", os.path.join(tmp, "f%05d.png"),
                    "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20", "-vf", "scale=1920:-2", mp4], check=True)
    pal = os.path.join(tmp, "pal.png")
    vf = f"fps={min(args.fps, 10)},scale={args.gif_width}:-1:flags=lanczos"
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", mp4, "-vf", vf + ",palettegen=max_colors=128", pal], check=True)
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", mp4, "-i", pal, "-lavfi", vf + "[x];[x][1:v]paletteuse=dither=bayer",
                    gif], check=True)
else:
    from PIL import Image
    ims = [Image.open(os.path.join(tmp, f"f{k:05d}.png")).convert("P") for k in range(0, n + int(args.hold * args.fps), 2)]
    w = args.gif_width
    ims = [im.resize((w, int(im.height * w / im.width))) for im in ims]
    ims[0].save(gif, save_all=True, append_images=ims[1:], duration=int(2000 / args.fps), loop=0)
    mp4 = None
shutil.rmtree(tmp)
print("wrote", mp4, gif)
