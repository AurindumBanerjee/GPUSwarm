"""
target_levels.py -- absolute target levels of PDN 3 / PDN 4 on band B5G, as stored in the GPUAll records, checked against the rule
level = floor + g (bare - floor), g = 0.5 / 0.25 / 0.10 for T3 / T2 / T1 (floors from GPUAll/targets_gpuall.json).
PDN 3 is in ratio units (cost = max over rails of peak / rail floor; floor = 1); its bare cost is core.cost_of(bare_peaks, 'B5G') with
the B5G weights. Read-only on all inputs; CPU only. Writes out/paper/target_levels.csv (pdn, band, level, threshold, unit, floor, bare, g).
Needs the environment of run_paper.sh (ALLCPU_TARGETS = GPUAll/targets_gpuall.json).
"""
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "common"))
import pandas as pd                    # noqa: E402
import gp_common as G                  # noqa: E402
import allcpu_pdns as AP               # noqa: E402

BAND = "B5G"
GS = {"T1": 0.1, "T2": 0.25, "T3": 0.5}
rows, bad = [], 0
for pdn in ("pdn3", "pdn4"):
    rec = os.path.join(G.ROOT, "GPUAll", "out_5g_murata", pdn, "50x15", "woodbury_batch", "results_long.jsonl")
    stored = {}
    for r in map(json.loads, open(rec)):
        if r["rank_band"] == BAND:
            stored.setdefault(r["threshold_level"], set()).add(r["threshold_ohm"])
    cell = AP.Cell(pdn)
    cell.core._mask_cache.clear()
    levels, info = cell.select_band(BAND)
    bare = float(cell.core.cost_of(cell.bare_peaks(), BAND))
    floor, unit = float(info["floor"]), info["unit"]
    print(f"{pdn}: floor {floor!r} {unit}, bare cost {bare!r} {unit}")
    for lv in sorted(stored):
        assert len(stored[lv]) == 1, f"{pdn} {lv}: several stored thresholds {stored[lv]}"
        thr = stored[lv].pop()
        rule = floor + GS[lv] * (bare - floor)
        rel = abs(thr - rule) / thr
        bad += rel > 1e-9
        print(f"  {lv}: stored {thr!r}  rule {rule!r}  rel {rel:.1e}  {'match' if rel <= 1e-9 else 'MISMATCH'}")
        rows.append(dict(pdn=pdn, band=BAND, level=lv, threshold=thr, unit=unit, floor=floor, bare=bare, g=GS[lv]))
out = os.path.join(G.outdir("paper"), "target_levels.csv")
pd.DataFrame(rows).to_csv(out, index=False)
print("wrote", out, "mismatches:", bad)
sys.exit(1 if bad else 0)
