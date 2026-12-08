"""e9 (post-hoc patience 6, evaluator `fast`) against e10 (live patience 6) for seeds 1-4 at 50x15, run by run.
Compares stop capacitor count, best capacitor count, evaluations and best cost. Output: out/e10_patience/e9_vs_e10.csv"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "common"))
import pandas as pd                    # noqa: E402
import gp_common as G                  # noqa: E402

e9 = pd.read_csv(os.path.join(G.OUT, "e9_plateau", "plateau_runs.csv"), dtype={"patience": str})
e9 = e9[(e9.swarm == "50x15") & (e9.patience == "6") & (e9.run <= 4)]
e10 = pd.read_csv(os.path.join(G.OUT, "e10_patience", "per_run.csv"))
rows = []
for arm in ("fast", "woodbury_batch", "gpu_numpy", "cpu_solve"):
    m = e9.merge(e10[e10.arm == arm], on=["pdn", "swarm", "run"], suffixes=("_e9", "_e10"))
    for r in m.itertuples():
        rel = abs(r.best_e9 - r.best_e10) / abs(r.best_e10)
        same = (r.stop_caps_e9 == r.stop_caps_e10 and r.best_caps_e9 == r.best_caps_e10 and r.evals_e9 == r.evals_e10)
        rows.append(dict(arm=arm, pdn=r.pdn, run=r.run, stop_e9=r.stop_caps_e9, stop_e10=r.stop_caps_e10,
                         best_caps_e9=r.best_caps_e9, best_caps_e10=r.best_caps_e10, evals_e9=r.evals_e9, evals_e10=r.evals_e10,
                         best_e9=r.best_e9, best_e10=r.best_e10, rel_best=rel, same_counts=same, match=same and rel <= 1e-9))
d = pd.DataFrame(rows).sort_values(["arm", "pdn", "run"])
d.to_csv(os.path.join(G.OUT, "e10_patience", "e9_vs_e10.csv"), index=False)
print(d.groupby("arm")[["same_counts", "match"]].agg(["sum", "count"]).to_string())
print("rows that do not match:")
print(d[~d.match].to_string(index=False) if (~d.match).any() else "none")
