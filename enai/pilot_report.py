import argparse
import json
from pathlib import Path

import numpy as np

from enai.replay import SUITES, out_dir

DESC = {"warehouse": "Warehouse (`03-warehouse`, 32 seeds)", "mazes": "Mazes (`02-mazes`, first 32 maps, seed 0)"}
APPEND = ("pilot_notes.md", "d1_reproduction.md", "d2_timing.md", "d4_failures.md")


def ci(x):
    x = np.asarray(x, dtype=float)
    if len(x) == 0:
        return "-"
    h = 1.96 * x.std(ddof=1) / np.sqrt(len(x)) if len(x) > 1 else 0.0
    return f"{x.mean():.2f} ± {h:.2f}"


def pct(x):
    x = np.asarray(x, dtype=float) * 100
    if len(x) == 0:
        return "-"
    h = 1.96 * x.std(ddof=1) / np.sqrt(len(x)) if len(x) > 1 else 0.0
    return f"{x.mean():.1f} ± {h:.1f}"


def pairs(rows, n, rho, cert_only=False):
    by = {}
    for r in rows:
        if r["n"] == n and r["rho"] == rho and (r["certified"] or not cert_only):
            by.setdefault(r["seed"], {})[r["method"]] = r
    return [(v["B1"], v.get("M1")) for k, v in sorted(by.items()) if "B1" in v]


def methods(P):
    return ((0, "B1"), (1, "M1")) if P and P[0][1] else ((0, "B1"),)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--suite", default="warehouse", choices=list(SUITES))
    p.add_argument("--title", default="Pilot: B1 vs rough M1 (Phase C)")
    p.add_argument("--append", nargs="*", default=[])
    a = p.parse_args()
    OUT = out_dir(a.suite)
    a.raw, a.extra, a.out = str(OUT / "raw.jsonl"), [str(OUT / "raw_rho0.jsonl")], str(OUT / "pilot.md")
    rows = [json.loads(l) for f in [a.raw] + [e for e in a.extra if Path(e).exists()] for l in open(f)]
    groups = sorted({(r["n"], r["rho"]) for r in rows}, key=lambda g: (g[0], float(g[1])))
    G = lambda n, rho: f"{n} | {float(rho):.0%}"

    L = [f"# {a.title}", "",
         f"{DESC[a.suite]}, MAPF-GPT-6M on mps, permanent breakdowns at one shared onset t0,",
         "128-step limit. Replay protocol: every method applies the recorded reference actions for t < t0, the sampler is",
         "reseeded at t0 with a per-episode seed shared by all methods and both rho values, then each method runs its own",
         "policy. Broken robots wait and their history shows wait in all methods.", "",
         "- B1: unmodified observation generator.",
         "- M1 (rough, reported, global): at t0 a new generator is built on the map with broken cells as obstacles; its",
         "  action history is restored by replaying the recorded last 5 steps. Goal-occupied and disconnected robots keep",
         "  observations from the unmodified generator; goals never change.",
         "- Robot classes at t0 (same for all methods): broken; goal-occupied (healthy, goal under a broken robot);",
         "  disconnected (healthy, goal BFS-unreachable for another reason); reachable (the rest).",
         "- Cost: step (counted from t0) at which the robot last reached its goal and stayed there to the end; robots that",
         "  do not reach it get the remaining budget 128 - t0. Same definition for LaCAM paths.",
         "- Episodes stop early when all healthy robots are at their goals.",
         "- Stalled: healthy, not at goal at the end, static-map distance to goal not lower than 32 steps before the end.",
         "- 95% CI = mean ± 1.96·sd/√n over instances. Paired differences are M1 - B1 per seed.", ""]

    L += ["## Instances and robot classes", "",
          "| N | rho | instances | certified | broken per instance | reachable (mean) | goal-occupied (total) | disconnected (total) |",
          "|---|---|---|---|---|---|---|---|"]
    for n, rho in groups:
        P = pairs(rows, n, rho)
        b = [x for x, _ in P]
        L.append(f"| {G(n, rho)} | {len(P)} | {sum(x['certified'] for x in b) if float(rho) else '-'} | {b[0]['k']} | "
                 f"{np.mean([x['n_class']['reachable'] for x in b]):.1f} | {sum(x['n_class']['goal_occupied'] for x in b)} | "
                 f"{sum(x['n_class']['disconnected'] for x in b)} |")

    L += ["", "## View (i): all instances, reachable robots only", "",
          "| N | rho | method | all reachable at goal (%) | reachable robots at goal (%) | cost per reachable robot |",
          "|---|---|---|---|---|---|"]
    for n, rho in groups:
        P = pairs(rows, n, rho)
        for k, m in methods(P):
            R = [p[k] for p in P]
            L.append(f"| {G(n, rho)} | {m} | {pct([r['reach_all'] for r in R])} | {pct([r['reach_frac'] for r in R])} | "
                     f"{ci([r['reach_cost'] for r in R])} |")
        if len(methods(P)) == 1:
            continue
        L.append(f"| {G(n, rho)} | M1 - B1 | {pct([m['reach_all'] - b['reach_all'] for b, m in P])} | "
                 f"{pct([m['reach_frac'] - b['reach_frac'] for b, m in P])} | "
                 f"{ci([m['reach_cost'] - b['reach_cost'] for b, m in P])} |")

    L += ["", "## View (ii): certified instances only, strict definition", "",
          "All healthy robots are reachable here. LaCAM cost comes from the Phase B solution (10 s limit, anytime, not",
          "optimal). LaCAM success is 100% by definition of the certificate and is not reported as a result.", "",
          "| N | rho | instances | method | all healthy at goal (%) | cost per healthy robot |",
          "|---|---|---|---|---|---|"]
    for n, rho in groups:
        P = pairs(rows, n, rho, cert_only=True)
        for k, m in methods(P):
            R = [p[k] for p in P]
            L.append(f"| {G(n, rho)} | {len(P)} | {m} | {pct([r['strict_all'] for r in R])} | {ci([r['healthy_cost'] for r in R])} |")
        if len(methods(P)) == 1:
            continue
        L.append(f"| {G(n, rho)} | {len(P)} | LaCAM | - | {ci([b['lacam_cost'] for b, _ in P])} |")
        L.append(f"| {G(n, rho)} | {len(P)} | M1 - B1 | {pct([m['strict_all'] - b['strict_all'] for b, m in P])} | "
                 f"{ci([m['healthy_cost'] - b['healthy_cost'] for b, m in P])} |")

    L += ["", "## Stalled robots", "",
          "Per instance, mean ± CI. Goal-occupied distance: static-map distance to goal at the end, over all such robots.", "",
          "| N | rho | method | stalled reachable | stalled goal-occupied | stalled disconnected | goal-occupied robots | goal-occupied end distance (mean, max) |",
          "|---|---|---|---|---|---|---|---|"]
    for n, rho in groups:
        P = pairs(rows, n, rho)
        for k, m in methods(P):
            R = [p[k] for p in P]
            d = [v for r in R for v in r["goal_occupied_final_dist"]]
            L.append(f"| {G(n, rho)} | {m} | {ci([r['stalled']['reachable'] for r in R])} | "
                     f"{ci([r['stalled']['goal_occupied'] for r in R])} | {ci([r['stalled']['disconnected'] for r in R])} | "
                     f"{len(d)} | " + (f"{np.mean(d):.1f}, {max(d)}" if d else "-") + " |")

    L += ["", "## Runtime", "", "| N | method | episodes | wall s per episode (mean) | steps after t0 (mean) |", "|---|---|---|---|---|"]
    for n in sorted({g[0] for g in groups}):
        for m in ("B1", "M1"):
            R = [r for r in rows if r["n"] == n and r["method"] == m and float(r["rho"]) > 0]
            L.append(f"| {n} | {m} | {len(R)} | {np.mean([r['wall_s'] for r in R]):.1f} | {np.mean([r['steps'] for r in R]):.1f} |")
    tot = sum(r["wall_s"] for r in rows) / 3600
    L += ["", f"Sum of episode wall times: {tot:.2f} h (2 worker processes on one mps device, so per-episode times include contention).",
          f"Raw per-episode rows: `results/{OUT.name}/raw.jsonl`."]
    for f in [OUT / x for x in APPEND] + [Path(x) for x in a.append]:
        if f.exists():
            L += ["", f.read_text().strip()]
    Path(a.out).write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
