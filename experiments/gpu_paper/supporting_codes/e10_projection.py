"""
Projected total wall time of the e10 gpu_numpy arm after its first PDN 3 run (used by run_e10_gpu_queue.sh).
Evaluations per run come from an exact arm already finished on the same search (woodbury_batch, else cpu_solve). The time per
evaluation is the one just measured on PDN 3; other boards are scaled by their gpu_numpy cost relative to PDN 3 in the GPUAll
records (GPUAll/out_5g_murata/<pdn>/50x15/gpu_numpy, same band), or taken as PDN 3's where there is no record.
Prints one line; exit code 0 = at most --limit-h, 10 = over it, 1 = could not project.
"""
import argparse
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "common"))
import gp_common as G                  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--limit-h", type=float, default=6.0)
args = ap.parse_args()


def records(path):
    if not os.path.exists(path):
        return []
    with open(path) as fh:
        return [json.loads(line) for line in fh if line.strip()]


def e10(arm, pdn):
    return records(os.path.join(G.OUT, "e10_patience", arm, "50x15", pdn, "results_long.jsonl"))


first = [r for r in e10("gpu_numpy", "pdn3") if r["run_id"] == 1]
if not first:
    print("no gpu_numpy pdn3 run 1 record: cannot project")
    sys.exit(1)
rate3 = first[0]["total_wall_time_s"] / first[0]["n_fitness_evals"]
root = os.environ.get("GPUSWARM_ROOT", os.path.join(HERE, "..", "..", ".."))


def reference_rate(pdn, band):
    rs = [r for r in records(os.path.join(root, "GPUAll", "out_5g_murata", pdn, "50x15", "gpu_numpy", "results_long.jsonl"))
          if r.get("rank_band") == band]
    return sum(r["total_wall_time_s"] for r in rs) / sum(r["n_fitness_evals"] for r in rs) if rs else None


ref3 = reference_rate("pdn3", first[0]["rank_band"])
total, parts = 0.0, []
for pdn in ("pdn3", "pdn4", "pdn2", "pdn1"):
    runs = e10("woodbury_batch", pdn) or e10("cpu_solve", pdn)
    if len(runs) < 4:
        print(f"only {len(runs)} reference runs for {pdn}: cannot project")
        sys.exit(1)
    ref = reference_rate(pdn, runs[0]["rank_band"])
    rate = rate3 * ref / ref3 if ref and ref3 else rate3
    t = sum(r["n_fitness_evals"] for r in runs) * rate
    total += t
    parts.append(f"{pdn} {t / 3600:.2f} h ({1e3 * rate:.1f} ms/eval)")
over = total > args.limit_h * 3600
print(f"projected gpu_numpy total {total / 3600:.2f} h (limit {args.limit_h:g} h, {'OVER' if over else 'within'}): " + ", ".join(parts))
sys.exit(10 if over else 0)
