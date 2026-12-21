import json
from collections import Counter, defaultdict

import numpy as np

from enai.core_report import CORE, RHOS, free_value, reachable_sets
from enai.night_report import ci, load
from enai.replay import ROOT

OUT = ROOT / "results" / "overnight2" / "rq2.md"
SETS = [("warehouse", "Warehouse", (64, 128)), ("mazes", "Mazes", (32, 48))]
BINS = [(1, 1, "1"), (2, 2, "2"), (3, 3, "3"), (4, 5, "4-5"), (6, 10, "6-10"), (11, 10 ** 9, ">10")]


def dbin(d):
    if d is None:
        return "none"
    return next(lab for lo, hi, lab in BINS if lo <= d <= hi)


def main():
    L = ["# RQ2: where does M1 fail?", "",
         "Rows: results/core/*/raw.jsonl (B1 and global-reported M1, streams 0-2). One episode = (scenario, stream).",
         "Not at goal = reachable robot not at goal at the end. Stalled = not at goal and no progress in the last 32 "
         "steps. d = static BFS distance from the stalled robot to the nearest broken robot.", ""]
    for suite, name, ns in SETS:
        rows = [r for r in load(CORE / suite / "raw.jsonl") if r["method"] in ("B1", "M1")]
        R = reachable_sets(suite, ns)
        zero = {(r["n"], r["seed"], r["stream"]): r for r in rows if r["rho"] == "0"}
        L += [f"## {name}", "",
              "### Failed episodes", "",
              "| N | rho | method | episodes | failed | failed and no-breakdown run also fails (same robots) | "
              "not at goal / failed ep. | stalled / failed ep. | stalled share |",
              "|---|---|---|---|---|---|---|---|---|"]
        dist = {}
        for n in ns:
            for rho in RHOS:
                for m in ("B1", "M1"):
                    eps = [r for r in rows if r["n"] == n and r["rho"] == rho and r["method"] == m]
                    fail = [r for r in eps if not r["reach_all"]]
                    both = 0
                    for r in fail:
                        z = zero.get((n, r["seed"], r["stream"]))
                        key = f"{n}/{r['seed']}/{rho}"
                        if z is not None and key in R and free_value(z, R[key])[0] == 0:
                            both += 1
                    notg = [sum(1 for i in R[f"{n}/{r['seed']}/{rho}"] if r["cost"][str(i)] >= r["budget"]
                                and not r["reach_all"]) for r in fail]
                    st = [sum(1 for d in r["stalled_detail"] if d["cls"] == "reachable") for r in fail]
                    share = sum(st) / max(1, sum(notg))
                    L.append(f"| {n} | {float(rho):.0%} | {m} | {len(eps)} | {len(fail)} | {both} | "
                             f"{np.mean(notg) if fail else 0:.2f} | {np.mean(st) if fail else 0:.2f} | {share:.2f} |")
                    c = Counter(dbin(d["d_broken"]) for r in fail for d in r["stalled_detail"] if d["cls"] == "reachable")
                    dist[(n, rho, m)] = c
        L += ["", "### Stalled robots in failed episodes, distance to nearest broken robot", "",
              "| N | rho | method | " + " | ".join(f"d={b[2]}" for b in BINS) + " | share d<=2 |",
              "|---|---|---|" + "---|" * (len(BINS) + 1)]
        for (n, rho, m), c in dist.items():
            tot = sum(c.values())
            near = (c["1"] + c["2"]) / tot if tot else float("nan")
            L.append(f"| {n} | {float(rho):.0%} | {m} | " + " | ".join(str(c[b[2]]) for b in BINS) + f" | {near:.2f} |")
        L += ["", "### Certified instances: cost gap to LaCAM (per healthy robot, steps from t0)", "",
              "Mean over streams per scenario, then mean ± 95% CI over certified scenarios. "
              "'success only' keeps scenario-streams where the method succeeded.", "",
              "| N | rho | method | certified scenarios | gap (all) | success-only episodes | gap (success only) |",
              "|---|---|---|---|---|---|---|"]
        for n in ns:
            for rho in RHOS:
                for m in ("B1", "M1"):
                    eps = [r for r in rows if r["n"] == n and r["rho"] == rho and r["method"] == m
                           and r.get("lacam_cost") is not None]
                    by = defaultdict(list)
                    for r in eps:
                        by[r["seed"]].append(r["healthy_cost"] - r["lacam_cost"])
                    gaps = np.array([np.mean(v) for v in by.values()])
                    ok = [r["healthy_cost"] - r["lacam_cost"] for r in eps if r["reach_all"]]
                    L.append(f"| {n} | {float(rho):.0%} | {m} | {len(by)} | {ci(gaps, 1, 2) if len(gaps) else '-'} | "
                             f"{len(ok)} | {ci(np.array(ok), 1, 2) if ok else '-'} |")
        L.append("")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text("\n".join(L))
    print(OUT.read_text())


if __name__ == "__main__":
    main()
