import json
from collections import defaultdict

import numpy as np

from enai.base.replay import ROOT, out_dir

SUITES = [("warehouse", "Warehouse, 6M"), ("mazes", "Mazes, 6M"), ("random", "Random, 6M"),
          ("warehouse_2m", "Warehouse, 2M (scenarios from the 2M reference run)")]
OUT = ROOT / "results" / "night" / "night.md"


def ci(x, scale=1.0, d=2):
    x = np.asarray(x, dtype=float) * scale
    if len(x) == 0:
        return "-"
    h = 1.96 * x.std(ddof=1) / np.sqrt(len(x)) if len(x) > 1 else 0.0
    return f"{x.mean():.{d}f} ± {h:.{d}f}"


def load(path):
    if not path.exists():
        return []
    rows = [json.loads(l) for l in open(path)]
    for r in rows:
        r.setdefault("stream", 0)
    return rows


def per_scenario(rows, key):
    acc = defaultdict(list)
    for r in rows:
        acc[(r["n"], r["seed"], r["rho"], r["method"])].append(key(r))
    return {k: float(np.mean(v)) for k, v in acc.items()}


def streams_of(rows):
    by = defaultdict(set)
    for r in rows:
        by[(r["n"], r["seed"], r["rho"], r["method"])].add(r["stream"])
    return by


METRICS_I = [("reach_all", 100, 1), ("reach_frac", 100, 1), ("reach_cost", 1, 2)]
METRICS_II = [("strict_all", 100, 1), ("healthy_cost", 1, 2)]


def table(L, rows, groups, metrics, header, cert_only, lacam_free):
    L += [header, "|" + "---|" * (header.count("|") - 1)]
    S = streams_of(rows)
    for n, rho in groups:
        sel = [r for r in rows if r["n"] == n and r["rho"] == rho and (r["certified"] or not cert_only)]
        vals = {m: per_scenario(sel, lambda r, m=m: float(r[m])) for m, _, _ in metrics}
        seeds = sorted({r["seed"] for r in sel})
        for meth in ("B1", "M1"):
            ks = [(n, s, rho, meth) for s in seeds if (n, s, rho, meth) in vals[metrics[0][0]]]
            if not ks:
                continue
            ns = sorted({len(S[k]) for k in ks})
            L.append(f"| {n} | {float(rho):.0%} | {meth} | {len(ks)} | {'/'.join(map(str, ns))} | "
                     + " | ".join(ci([vals[m][k] for k in ks], sc, d) for m, sc, d in metrics) + " |")
        both = [s for s in seeds if (n, s, rho, "B1") in vals[metrics[0][0]] and (n, s, rho, "M1") in vals[metrics[0][0]]]
        if both:
            L.append(f"| {n} | {float(rho):.0%} | M1 - B1 | {len(both)} | paired | " + " | ".join(
                ci([vals[m][(n, s, rho, 'M1')] - vals[m][(n, s, rho, 'B1')] for s in both], sc, d)
                for m, sc, d in metrics) + " |")
        if float(rho) == 0 and lacam_free:
            lf = {r["seed"]: r for r in lacam_free if r["n"] == n and r.get("costs")}
            if lf:
                lc = [float(np.mean(lf[s]["costs"])) for s in seeds if s in lf]
                cells = ["-"] * (len(metrics) - 1) + [ci(lc)]
                L.append(f"| {n} | 0% | LaCAM, no breakdown | {len(lc)} | - | " + " | ".join(cells) + " |")
                bc = per_scenario(sel, lambda r: float(r[metrics[-1][0]]))
                pair = [bc[(n, s, rho, "B1")] - float(np.mean(lf[s]["costs"])) for s in seeds
                        if s in lf and (n, s, rho, "B1") in bc]
                L.append(f"| {n} | 0% | B1 - LaCAM | {len(pair)} | paired | " + " | ".join(["-"] * (len(metrics) - 1) + [ci(pair)]) + " |")
    L.append("")


def lacam_certified(L, rows, groups):
    L += ["| N | rho | certified instances | LaCAM cost per healthy robot | M1 - LaCAM (paired) | B1 - LaCAM (paired) |",
          "|---|---|---|---|---|---|"]
    for n, rho in groups:
        if float(rho) == 0:
            continue
        sel = [r for r in rows if r["n"] == n and r["rho"] == rho and r["certified"] and "lacam_cost" in r]
        if not sel:
            continue
        hc = per_scenario(sel, lambda r: float(r["healthy_cost"]))
        lc = {r["seed"]: r["lacam_cost"] for r in sel}
        seeds = sorted(lc)
        diff = lambda m: [hc[(n, s, rho, m)] - lc[s] for s in seeds if (n, s, rho, m) in hc]
        L.append(f"| {n} | {float(rho):.0%} | {len(seeds)} | {ci(list(lc.values()))} | {ci(diff('M1'))} | {ci(diff('B1'))} |")
    L.append("")


def variability(L, rows, groups):
    L += ["| N | rho | method | streams | all reachable at goal per stream (%) | cost per stream | "
          "within-scenario SD of cost | scenarios whose success flips across streams |",
          "|---|---|---|---|---|---|---|---|"]
    for n, rho in groups:
        for meth in ("B1", "M1"):
            sel = [r for r in rows if r["n"] == n and r["rho"] == rho and r["method"] == meth]
            streams = sorted({r["stream"] for r in sel})
            if len(streams) < 2:
                continue
            seeds = sorted({r["seed"] for r in sel if all(any(q["seed"] == r["seed"] and q["stream"] == s for q in sel) for s in streams)})
            by = {(r["seed"], r["stream"]): r for r in sel}
            succ = [np.mean([by[(s, k)]["reach_all"] for s in seeds]) * 100 for k in streams]
            cost = [np.mean([by[(s, k)]["reach_cost"] for s in seeds]) for k in streams]
            sd = np.mean([np.std([by[(s, k)]["reach_cost"] for k in streams], ddof=1) for s in seeds])
            flips = sum(len({by[(s, k)]["reach_all"] for k in streams}) > 1 for s in seeds)
            L.append(f"| {n} | {float(rho):.0%} | {meth} | {','.join(map(str, streams))} | "
                     f"{' / '.join(f'{x:.1f}' for x in succ)} | {' / '.join(f'{x:.2f}' for x in cost)} | {sd:.2f} | {flips}/{len(seeds)} |")
    L.append("")


def stalled(L, rows, groups):
    L += ["| N | rho | method | stalled reachable per instance | stalled goal-occupied per instance |", "|---|---|---|---|---|"]
    for n, rho in groups:
        sel = [r for r in rows if r["n"] == n and r["rho"] == rho]
        a = per_scenario(sel, lambda r: r["stalled"]["reachable"])
        b = per_scenario(sel, lambda r: r["stalled"]["goal_occupied"])
        for meth in ("B1", "M1"):
            ks = [k for k in a if k[3] == meth]
            if ks:
                L.append(f"| {n} | {float(rho):.0%} | {meth} | {ci([a[k] for k in ks])} | {ci([b[k] for k in ks])} |")
    L.append("")


def main():
    L = ["# Night run: multi-stream pilot", "",
         "Each scenario is run with up to three sampling streams (reseed at t0 from seed, N and stream; stream 0 is the",
         "seed used in Phase C). Per scenario the streams are averaged first; then mean ± 95% CI over scenarios",
         "(1.96·sd/√n). M1 - B1 is paired by scenario. 'streams' gives the number of streams per scenario.",
         "rho = 0: no breakdowns, B1 only, same replay protocol. LaCAM, no breakdown: all robots from their t0 positions,",
         "10 s limit, anytime, not optimal; cost uses the same last-arrival rule.", ""]
    for suite, title in SUITES:
        d = out_dir(suite)
        rows = load(d / "raw.jsonl") + load(d / "raw_rho0.jsonl")
        if not rows:
            L += [f"## {title}", "", "No results.", ""]
            continue
        lf = load(d / "lacam_free.jsonl")
        groups = sorted({(r["n"], r["rho"]) for r in rows}, key=lambda g: (g[0], float(g[1])))
        L += [f"## {title}", ""]
        L += ["### View (i): all instances, reachable robots", ""]
        table(L, rows, groups, METRICS_I, "| N | rho | method | scenarios | streams | all reachable at goal (%) | "
              "reachable at goal (%) | cost per reachable robot |", False, lf)
        L += ["### View (ii): certified instances, all healthy robots", ""]
        table(L, rows, groups, METRICS_II, "| N | rho | method | scenarios | streams | all healthy at goal (%) | "
              "cost per healthy robot |", True, lf)
        L += ["### LaCAM on certified instances (Phase B solution)", ""]
        lacam_certified(L, rows, groups)
        L += ["### Stalled robots", ""]
        stalled(L, rows, groups)
        L += ["### Variability across streams", "",
              "Means over scenarios that have all listed streams; SD is per scenario across streams, then averaged.", ""]
        variability(L, rows, groups)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
