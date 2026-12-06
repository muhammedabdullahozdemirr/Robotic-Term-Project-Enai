import argparse
import json
from collections import Counter
from multiprocessing import get_context

import numpy as np

from enai.replay import out_dir

WINDOW = 32
_algo = None


def _init():
    global _algo
    from enai.replay import load_algo
    _algo = load_algo("6M", "mps")


def job(args):
    from enai.m1 import bfs, m1_rough, robot_classes
    from enai.replay import continuation, load_scenario
    n, seed, rho, cost_ref = args
    sc = load_scenario(n, seed)
    broken = sc["broken"][rho]
    tr = continuation(_algo, sc, broken, on_t0=m1_rough)
    P, gl, static = tr["positions"], tr["goals"], tr["obstacles"]
    cls = robot_classes(static, P[0], gl, broken)
    final, past = P[-1], P[max(0, len(P) - 1 - WINDOW)]
    healthy = [i for i in range(n) if cls[i] != "broken"]
    cost = {}
    for i in healthy:
        k = len(P) - 1
        if final[i] == gl[i]:
            while k > 0 and P[k - 1][i] == gl[i]:
                k -= 1
        else:
            k = sc["max_steps"] - sc["t0"]
        cost[str(i)] = k
    same = cost == cost_ref
    go = [i for i in healthy if cls[i] == "goal_occupied"]
    out = []
    for i in healthy:
        d = bfs(static, gl[i])
        if final[i] == gl[i] or d[final[i]] < d[past[i]]:
            continue
        free = static.copy()
        dist = bfs(free, final[i])
        db = min(int(dist[final[b]]) if dist[final[b]] >= 0 else 10 ** 6 for b in broken)
        others = [j for j in go if j != i]
        dg = min((int(dist[final[j]]) for j in others if dist[final[j]] >= 0), default=None)
        man_b = min(abs(final[i][0] - final[b][0]) + abs(final[i][1] - final[b][1]) for b in broken)
        out.append(dict(robot=i, cls=cls[i], d_broken=db, d_goal_occupied=dg, man_broken=man_b,
                        d_goal_end=int(d[final[i]])))
    return dict(n=n, seed=seed, rho=rho, same_as_raw=same, n_goal_occupied=len(go), stalled=out)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--n", type=int, default=128)
    p.add_argument("--workers", type=int, default=2)
    a = p.parse_args()
    out = out_dir("warehouse")
    rows = [json.loads(l) for l in open(out / "raw.jsonl")]
    fails = [(r["n"], r["seed"], r["rho"], r["cost"]) for r in rows
             if r["n"] == a.n and r["method"] == "M1" and not r["strict_all"]]
    print(f"{len(fails)} failed M1 episodes", flush=True)
    with get_context("spawn").Pool(a.workers, initializer=_init) as pool:
        res = list(pool.imap(job, fails))
    with open(out / "d4_failures.jsonl", "w") as f:
        for r in res:
            f.write(json.dumps(r) + "\n")
    report(res, out)


def near(s, r):
    nb = s["d_broken"] <= r
    ng = s["d_goal_occupied"] is not None and s["d_goal_occupied"] <= r
    return "both" if nb and ng else "broken only" if nb else "goal-occupied only" if ng else "neither"


def report(res, out):
    L = ["## D4: remaining M1 failures (Warehouse, N = 128)", "",
         "Episodes where M1 leaves at least one healthy robot off its goal. Trajectories are recomputed with the same",
         "deterministic replay; `same as raw` checks that per-robot costs equal the Phase C rows. Stalled robots as in",
         "Phase C. Distances are shortest-path lengths on the static map from the stalled robot's final cell to the",
         "nearest broken robot and to the nearest other goal-occupied robot (final cells).", "",
         f"Episodes: {len(res)} ({Counter(r['rho'] for r in res)}), same as raw: {sum(r['same_as_raw'] for r in res)}/{len(res)}.", ""]
    S = [s for r in res for s in r["stalled"]]
    for cl in ("reachable", "goal_occupied", "disconnected"):
        X = [s for s in S if s["cls"] == cl]
        if not X:
            continue
        L += [f"### Stalled {cl.replace('_', '-')} robots: {len(X)}", "",
              "| radius | near broken only | near goal-occupied only | near both | neither |", "|---|---|---|---|---|"]
        for rad in (1, 2, 3, 5):
            c = Counter(near(s, rad) for s in X)
            L.append(f"| <= {rad} | " + " | ".join(f"{c[k]} ({c[k] / len(X):.0%})" for k in
                                                ("broken only", "goal-occupied only", "both", "neither")) + " |")
        db = np.array([s["d_broken"] for s in X])
        dg = np.array([s["d_goal_occupied"] for s in X if s["d_goal_occupied"] is not None])
        L += ["", f"Distance to nearest broken robot: median {np.median(db):.0f}, mean {db.mean():.1f}, max {db.max()}."
              + (f" To nearest other goal-occupied robot: median {np.median(dg):.0f}, mean {dg.mean():.1f}, max {dg.max()}."
                 if len(dg) else " No other goal-occupied robot in these episodes.")
              + f" Distance to own goal at the end: median {np.median([s['d_goal_end'] for s in X]):.0f}.", ""]
    (out / "d4_failures.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
