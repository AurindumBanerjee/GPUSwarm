"""
e14 -- why does one PSO search on W cores stay below the particle ceiling? All hypotheses are listed in README.md.

  --part free      W independent workers, no coordination: production evaluation, its stages, and controlled variants
  --part search    distributed searches with a complete account of the core-time budget, and controlled changes to the pool
  --part summary   tables and figure from the records (also runs at the end of the other parts)
Configurations run in random order within each repeat, so slow drifts of the machine do not look like an effect of W.
Resumable. Outputs: out/e14_scaling_diag/{machine.json, free.jsonl, search.jsonl, free_summary.csv, budget.csv, hypotheses.csv, diag.png}
"""
import argparse
import json
import os
import random
import sys
import traceback

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "common"))
import cpu_scaling_lib as L            # noqa: E402

FREE = {  # kind: {placement: worker counts}
    "staged": {"packed": [1, 2, 4, 8, 12, 16, 20, 24, 32], "spread": [2, 4, 8, 16, 24], "remote": [1, 8, 16]},
    "base": {"packed": [1, 16, 32]},              # production function: checks that the staged copy costs the same
    "reuse": {"packed": [1, 8, 16, 32], "spread": [16]},
    "blocked": {"packed": [1, 8, 16, 32], "spread": [16]},
    "resident": {"packed": [1, 4, 8, 16, 24, 32], "spread": [16]},
}
TRIAD = {"packed": [1, 2, 4, 8, 12, 16, 20, 24, 32], "spread": [2, 4, 8, 16, 24]}
SEARCH = [  # label, swarm, variant, schedule, placement, main_free, worker counts
    ("static", "50x15", "base", "static", "packed", False, [1, 8, 16, 32]),
    ("spread", "50x15", "base", "static", "spread", False, [8, 16]),
    ("dynamic", "50x15", "base", "dynamic", "packed", False, [16, 32]),
    ("main_free", "50x15", "base", "static", "packed", True, [16, 32]),
    ("reuse", "50x15", "reuse", "static", "packed", False, [1, 16, 32]),
    ("blocked", "50x15", "blocked", "static", "packed", False, [1, 16, 32]),
    ("even", "64x15", "base", "static", "packed", False, [1, 16, 32]),            # 64 particles divide evenly: ceiling = W
]


def out_dir():
    d = os.path.join(os.environ.get("GP_OUT", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "out")), "e14_scaling_diag")
    os.makedirs(d, exist_ok=True)
    return d


def run_jobs(jobs, path, keys, fn):
    have = {tuple(r[k] for k in keys) for r in L.load(path)}
    todo = [j for j in jobs if tuple(j[k] for k in keys) not in have]
    todo.sort(key=lambda j: j["rep"])
    random.seed(14)
    order = []
    for rep in sorted({j["rep"] for j in todo}):
        b = [j for j in todo if j["rep"] == rep]
        random.shuffle(b)
        order += b
    bad = 0
    for i, j in enumerate(order):
        try:
            rec = {**j, **fn(j)}
        except Exception as e:                                        # noqa: BLE001
            traceback.print_exc()
            rec, bad = {**j, "error": repr(e)[:300]}, bad + 1
        L.append(path, rec)
        print(f"[e14] {i + 1}/{len(order)}", json.dumps(rec, default=float), flush=True)
    return bad


def part_free(a, OUT):
    mx = sum(map(len, L.sockets().values()))
    jobs = [dict(pdn=p, kind=k, placement=pl, W=W, rep=r) for r in range(1, a.reps + 1) for p in a.pdns.split(",")
            for k, d in FREE.items() for pl, Ws in d.items() for W in Ws if W <= mx]
    jobs += [dict(pdn="-", kind="triad", placement=pl, W=W, rep=r) for r in range(1, a.reps + 1) for pl, Ws in TRIAD.items() for W in Ws if W <= mx]
    return run_jobs(jobs, os.path.join(OUT, "free.jsonl"), ["pdn", "kind", "placement", "W", "rep"],
                    lambda j: L.run_free(j["kind"], j["pdn"], j["W"], j["placement"], a.seconds))


def part_search(a, OUT):
    mx = sum(map(len, L.sockets().values()))
    jobs = [dict(pdn=p, label=lb, swarm=sw, variant=v, schedule=sc, placement=pl, main_free=mf, W=W, max_caps=a.max_caps, rep=r)
            for r in range(1, a.reps + 1) for p in a.pdns.split(",") for lb, sw, v, sc, pl, mf, Ws in SEARCH for W in Ws if W <= mx]

    def fn(j):
        d = os.path.join(OUT, "runs", j["pdn"], f"{j['label']}_W{j['W']}_rep{j['rep']}")
        return L.run_search(j["pdn"], j["swarm"], j["W"], j["placement"], j["variant"], j["schedule"], d, j["max_caps"], main_free=j["main_free"])
    return run_jobs(jobs, os.path.join(OUT, "search.jsonl"), ["pdn", "label", "W", "max_caps", "rep"], fn)


def summary(OUT):
    import pandas as pd
    H = []                                                            # hypothesis rows

    def h(name, pdn, W, measure, value):
        H.append(dict(hypothesis=name, pdn=pdn, W=W, measure=measure, value=value))
    F, S = pd.DataFrame(L.load(os.path.join(OUT, "free.jsonl"))), pd.DataFrame(L.load(os.path.join(OUT, "search.jsonl")))
    f = b = None
    if len(F):
        num = [c for c in F.columns if c not in ("pdn", "kind", "placement", "W", "rep", "loadavg")]
        g = F.groupby(["pdn", "kind", "placement", "W"])
        f = g[num].median()
        f["reps"] = g.size()
        f["s_per_op_spread"] = (g.s_per_op.max() - g.s_per_op.min()) / g.s_per_op.median()
        ref = lambda i, c: f[c].get((i[0], i[1], "packed", 1), float("nan"))
        f["slowdown"] = [f.s_per_op[i] / ref(i, "s_per_op") for i in f.index]           # time per operation, relative to 1 core
        f["throughput_x"] = [f.ops_per_s[i] / ref(i, "ops_per_s") for i in f.index]
        f["mhz_rel"] = [f.mhz[i] / ref(i, "mhz") for i in f.index]
        for c in [c for c in f.columns if c.startswith("t_")]:
            f["slow_" + c[2:]] = [f[c][i] / ref(i, c) for i in f.index]
        if "perf_cycles" in f:
            f["ipc"] = f.perf_instructions / f.perf_cycles
        if "perf_LLC-load-misses" in f and "perf_LLC-store-misses" in f:     # not counted on every machine
            f["llc_miss_per_kinstr"] = 1e3 * (f["perf_LLC-load-misses"] + f["perf_LLC-store-misses"]) / f.perf_instructions
        f.reset_index().to_csv(os.path.join(OUT, "free_summary.csv"), index=False)
        for (pdn, kind, pl, W) in f.index:
            r = f.loc[(pdn, kind, pl, W)]
            if W == 1 and not (kind == "staged" and pl == "remote"):
                continue
            if pl == "packed":
                if kind == "resident":
                    h("H1 clock / private-core limits", pdn, W, "slowdown of cache-resident solves", r.slowdown)
                if kind == "triad":
                    h("H2 memory bandwidth", pdn, W, "total copy bandwidth relative to 1 core", r.throughput_x)
                if kind == "staged":
                    h("H2 memory bandwidth", pdn, W, "slowdown of the evaluation", r.slowdown)
                    for s in ("copy", "rhs", "solve", "reduce"):
                        h("H2 memory bandwidth", pdn, W, f"slowdown of stage: {s}", r["slow_" + s])
                    h("H3 page faults", pdn, W, "share of time in the kernel", r.sys_share)
                    h("H12 interference", pdn, W, "involuntary context switches per core-second", r.nivcsw_per_s)
                if kind == "blocked":
                    h("H2 memory bandwidth", pdn, W, "slowdown of the evaluation in cache-sized blocks", r.slowdown)
                if kind == "reuse":
                    h("H3 page faults", pdn, W, "slowdown with memory reused", r.slowdown)
            if kind == "staged" and pl == "spread" and (pdn, kind, "packed", W) in f.index:
                h("H4 socket sharing", pdn, W, "time per evaluation, one socket first / alternating", f.s_per_op[(pdn, kind, "packed", W)] / r.s_per_op)
            if kind == "staged" and pl == "remote":
                h("H5 remote memory", pdn, W, "time per evaluation, matrix on other socket / own socket", r.s_per_op / f.s_per_op[(pdn, kind, "packed", W)])
        print(f[["reps", "s_per_op", "s_per_op_spread", "slowdown", "throughput_x", "mhz_rel", "sys_share"]].round(4).to_string())
    if len(S):
        num = ["search_s", "evals", "core_s", "busy", "uneven", "variation", "comm", "serial", "mhz"]
        key = ["pdn", "swarm", "label", "max_caps", "W"]
        g = S.groupby(key)
        b = g[num].median()
        b["reps"] = g.size()
        # searches of one PDN and swarm must be the same search, whatever the pool or variant
        same = S.groupby(["pdn", "swarm", "max_caps"]).agg(e=("evals", "nunique"), c=("best_cost", "nunique"))
        b["same_search"] = [bool((same.loc[(i[0], i[1], i[3])] == 1).all()) for i in b.index]
        own = {"spread": "static", "dynamic": "static", "main_free": "static"}         # these use the static 1-core run as reference
        one = lambda i, c: b[c].get((i[0], i[1], own.get(i[2], i[2]), i[3], 1), float("nan"))
        base1 = lambda i: b.search_s.get((i[0], "50x15", "static", i[3], 1), float("nan")) if i[1] == "50x15" else float("nan")
        b["speedup"] = [one(i, "search_s") / b.search_s[i] for i in b.index]
        b["speedup_vs_production_1core"] = [base1(i) / b.search_s[i] for i in b.index]
        b["ceiling"] = [L.ceiling(int(i[1].split("x")[0]), i[4]) for i in b.index]
        b["useful"] = [one(i, "busy") for i in b.index]
        b["slowdown"] = b.busy - b.useful
        parts = ["useful", "slowdown", "uneven", "variation", "comm", "serial"]
        tot = b[parts].sum(axis=1)                                    # medians of repeats need not add up exactly
        for c in parts:
            b["share_" + c] = b[c] / tot
        b.reset_index().to_csv(os.path.join(OUT, "budget.csv"), index=False)
        nm = dict(slowdown="H1-H5 slower evaluations (total)", uneven="H6 uneven shares (ceiling)", variation="H7 stragglers", comm="H8 communication", serial="H9 serial swarm update")
        for i in b.index:
            if i[4] == 1:
                continue
            if i[2] == "static":
                for c, n in nm.items():
                    h(n, i[0], i[4], "share of core time", b["share_" + c][i])
            st = (i[0], "50x15", "static", i[3], i[4])
            if i[2] in ("dynamic", "main_free", "spread", "reuse", "blocked") and st in b.index:
                n = dict(dynamic="H7 stragglers", main_free="H10 main process shares a core", spread="H4 socket sharing", reuse="H3 page faults", blocked="H2 memory bandwidth")[i[2]]
                h(n, i[0], i[4], f"search: speedup with '{i[2]}' / static", b.speedup[i] / b.speedup[st])
                h(n, i[0], i[4], f"search: time static / '{i[2]}'", b.search_s[st] / b.search_s[i])
            if i[2] == "even" and st in b.index:
                h("H6 uneven shares (ceiling)", i[0], i[4], "search: efficiency 64 particles / 50 particles", b.speedup[i] / b.speedup[st])
        print(b[["reps", "search_s", "speedup", "ceiling"] + ["share_" + c for c in parts] + ["same_search"]].round(3).to_string())
    if H:
        pd.DataFrame(H).sort_values(["hypothesis", "measure", "pdn", "W"]).to_csv(os.path.join(OUT, "hypotheses.csv"), index=False)
    if f is None or b is None:
        return
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    pdns = [p for p in sorted({i[0] for i in b.index}) if (p, "staged", "packed", 1) in f.index]
    if not pdns:
        return
    fig, axs = plt.subplots(2, len(pdns), figsize=(4 * len(pdns), 6.6), squeeze=False)
    for ax, p in zip(axs[0], pdns):
        for kind, lab in (("staged", "evaluation"), ("reuse", "memory reused"), ("blocked", "cache-sized blocks"), ("resident", "cache-resident solves")):
            d = f.slowdown.get(p)
            if (kind, "packed") in d.index.droplevel(2):
                d = d[kind]["packed"]
                ax.plot(d.index, d.values, marker="o", ms=3, label=lab)
        ax.axvline(len(next(iter(L.sockets().values()))), color="0.7", lw=0.8, ls="--")
        ax.set(title=p.replace("pdn", "PDN "), xlabel="busy cores", ylabel="time per operation / 1 core")
        ax.legend(fontsize=6)
    for ax, p in zip(axs[1], pdns):
        d = b[[i[0] == p and i[2] == "static" for i in b.index]]
        lo = 0
        for c in parts:
            ax.bar([str(i[4]) for i in d.index], d["share_" + c].values, bottom=lo, label=c)
            lo = lo + d["share_" + c].values
        ax.set(xlabel="cores", ylabel="share of core time", ylim=(0, 1.02))
        ax.legend(fontsize=6)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "diag.png"), dpi=200)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", choices=["free", "search", "summary"], required=True)
    ap.add_argument("--pdns", default="pdn1,pdn2,pdn3,pdn4")
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--seconds", type=float, default=15.0, help="free: measuring time per configuration")
    ap.add_argument("--max-caps", type=int, default=3, help="search: capacitor counts per search")
    a = ap.parse_args()
    OUT = out_dir()
    if a.part != "summary":
        L.append(os.path.join(OUT, "machine.json"), {**L.machine_info(), "args": vars(a)})
    bad = part_free(a, OUT) if a.part == "free" else part_search(a, OUT) if a.part == "search" else 0
    summary(OUT)
    print("wrote", OUT, "failed configurations:", bad)
    sys.exit(1 if bad else 0)
