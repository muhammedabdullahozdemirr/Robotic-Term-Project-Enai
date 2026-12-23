import argparse
import json
import time
from collections import Counter, deque
from multiprocessing import get_context

import numpy as np

from enai.base.replay import ROOT, SUITES, load_scenario, make_env, out_dir

R = 5
MOVES = [(-1, 0), (1, 0), (0, -1), (0, 1)]


def static_grid(sc):
    _, obs = make_env(sc["n"], sc.get("env_seed", sc["seed"]), map_name=sc["map"])
    g = np.asarray(obs[0]["global_obstacles"], dtype=int)
    return g[R:-R, R:-R]


def post_instance(sc, rho, grid):
    t0 = sc["t0"]
    broken = sc["broken"][rho]
    at = [(x - R, y - R) for x, y in sc["positions"][t0]]
    gl = [(x - R, y - R) for x, y in sc["goals"]]
    healthy = [i for i in range(sc["n"]) if i not in set(broken)]
    g = grid.copy()
    for b in broken:
        g[at[b]] = 1
    return dict(grid=g, healthy=healthy, broken_cells=[at[b] for b in broken],
                starts=[at[i] for i in healthy], goals=[gl[i] for i in healthy])


def bfs(grid, src):
    h, w = grid.shape
    dist = np.full(grid.shape, -1)
    if grid[src]:
        return dist
    dist[src] = 0
    q = deque([src])
    while q:
        x, y = q.popleft()
        for dx, dy in MOVES:
            nx, ny = x + dx, y + dy
            if 0 <= nx < h and 0 <= ny < w and not grid[nx, ny] and dist[nx, ny] < 0:
                dist[nx, ny] = dist[x, y] + 1
                q.append((nx, ny))
    return dist


def free_neighbors(grid, cell):
    h, w = grid.shape
    return sum(0 <= cell[0] + dx < h and 0 <= cell[1] + dy < w and not grid[cell[0] + dx, cell[1] + dy]
               for dx, dy in MOVES)


def lacam_job(args):
    from enai.eval.lacam import solve
    grid, starts, goals, limit = args
    res = solve(grid.tolist(), starts, goals, limit)
    ok = res["paths"] is not None and [p[0] for p in res["paths"]] == list(starts) and [p[-1] for p in res["paths"]] == list(goals)
    costs = None
    if ok:
        costs = []
        for path in res["paths"]:
            c = len(path) - 1
            while c > 0 and path[c - 1] == path[-1]:
                c -= 1
            costs.append(c)
    return dict(status=res["status"], wall_s=round(res["wall_s"], 2), makespan=res["makespan"], endpoints_ok=ok,
                costs=costs)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--agents", type=int, nargs="+", default=[64, 128])
    p.add_argument("--seeds", type=int, default=32)
    p.add_argument("--start", type=int, default=0)
    p.add_argument("--rhos", nargs="+", default=["0.05", "0.1"])
    p.add_argument("--time_limit", type=float, default=10.0)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--suite", default="warehouse", choices=list(SUITES))
    a = p.parse_args()

    rows, jobs = [], []
    for n in a.agents:
        for seed in range(a.start, a.start + a.seeds):
            sc = load_scenario(n, seed, a.suite)
            if sc["t0"] is None:
                continue
            grid = static_grid(sc)
            for rho in a.rhos:
                inst = post_instance(sc, rho, grid)
                unreachable = [i for s, g, i in zip(inst["starts"], inst["goals"], inst["healthy"]) if bfs(inst["grid"], s)[g] < 0]
                under = [i for g, i in zip(inst["goals"], inst["healthy"]) if g in set(inst["broken_cells"])]
                rows.append(dict(n=n, seed=seed, rho=rho, t0=sc["t0"], k=len(sc["broken"][rho]), healthy=inst["healthy"],
                                 budget=sc["max_steps"] - sc["t0"], bfs_unreachable=len(unreachable),
                                 goal_under_broken=len(under),
                                 free_nbrs=[free_neighbors(inst["grid"], c) for c in inst["broken_cells"]]))
                jobs.append((inst["grid"], inst["starts"], inst["goals"], a.time_limit) if not unreachable else None)

    t = time.perf_counter()
    todo = [i for i, j in enumerate(jobs) if j is not None]
    with get_context("spawn").Pool(a.workers) as pool:
        for i, res in zip(todo, pool.imap(lacam_job, [jobs[i] for i in todo])):
            rows[i]["lacam"] = res
            print(json.dumps({k: rows[i][k] for k in ("n", "seed", "rho")} | {k: v for k, v in res.items() if k != "costs"}), flush=True)
    wall = time.perf_counter() - t

    for r in rows:
        lc = r.get("lacam")
        if r["bfs_unreachable"]:
            r["reason"] = "bfs_unreachable"
        elif lc["status"] != "OK" or not lc["endpoints_ok"]:
            r["reason"] = "timeout" if lc["wall_s"] >= 0.95 * a.time_limit else "lacam_failed"
        elif lc["makespan"] > r["budget"]:
            r["reason"] = "makespan_long"
        else:
            r["reason"] = None
        r["certified"] = r["reason"] is None

    out = out_dir(a.suite)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "feasibility.jsonl", "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    write_report(rows, a, wall, out)


def write_report(rows, a, wall, out):
    L = ["# Pilot feasibility (Phase B)", "",
         f"{a.suite.capitalize()}, first {a.seeds} seeds, post-breakdown instance at t0: map + broken robot cells as obstacles,",
         "healthy robots start at their t0 positions, goals unchanged. LaCAM (no goal reassignment), "
         f"time limit {a.time_limit:g} s, {a.workers} parallel workers. Certified = LaCAM solves all healthy robots "
         "and makespan <= 128 - t0.", "",
         "LaCAM is anytime: it refines until the time limit, so results depend slightly on timing and may differ between runs.", "",
         "No certificate does not mean unsolvable: LaCAM is incomplete within a time limit and not makespan-optimal.", "",
         "| N | rho | k | instances | certified | no cert: BFS-unreachable | no cert: timeout | no cert: LaCAM failed | no cert: makespan long |",
         "|---|---|---|---|---|---|---|---|---|"]
    groups = sorted({(r["n"], r["rho"]) for r in rows})
    for n, rho in groups:
        g = [r for r in rows if r["n"] == n and r["rho"] == rho]
        c = Counter(r["reason"] for r in g)
        L.append(f"| {n} | {float(rho):.0%} | {g[0]['k']} | {len(g)} | {sum(r['certified'] for r in g)} | "
                 f"{c['bfs_unreachable']} | {c['timeout']} | {c['lacam_failed']} | {c['makespan_long']} |")
    L += ["", "## BFS", "",
          "| N | rho | instances with unreachable robots | unreachable robots (total) | of which goal under a broken robot |",
          "|---|---|---|---|---|"]
    for n, rho in groups:
        g = [r for r in rows if r["n"] == n and r["rho"] == rho]
        L.append(f"| {n} | {float(rho):.0%} | {sum(r['bfs_unreachable'] > 0 for r in g)} | "
                 f"{sum(r['bfs_unreachable'] for r in g)} | {sum(r['goal_under_broken'] for r in g)} |")
    L += ["", "## LaCAM", "",
          "| N | rho | solved | makespan mean (min-max) | budget 128-t0 mean (min-max) | wall s mean (max) |",
          "|---|---|---|---|---|---|"]
    for n, rho in groups:
        g = [r for r in rows if r["n"] == n and r["rho"] == rho and "lacam" in r]
        s = [r for r in g if r["lacam"]["status"] == "OK" and r["lacam"]["endpoints_ok"]]
        ms = [r["lacam"]["makespan"] for r in s]
        bd = [r["budget"] for r in g]
        ws = [r["lacam"]["wall_s"] for r in g]
        L.append(f"| {n} | {float(rho):.0%} | {len(s)}/{len(g)} | "
                 f"{np.mean(ms):.1f} ({min(ms)}-{max(ms)}) | {np.mean(bd):.1f} ({min(bd)}-{max(bd)}) | "
                 f"{np.mean(ws):.1f} ({max(ws):.1f}) |" if ms else f"| {n} | {float(rho):.0%} | 0/{len(g)} | - | - | - |")
    L += ["", "## Free 4-neighbors of broken cells", "",
          "Counted on the static map with all broken cells as obstacles.", "",
          "| N | rho | broken cells | 0 | 1 | 2 | 3 | 4 |", "|---|---|---|---|---|---|---|---|"]
    for n, rho in groups:
        c = Counter(v for r in rows if r["n"] == n and r["rho"] == rho for v in r["free_nbrs"])
        tot = sum(c.values())
        L.append(f"| {n} | {float(rho):.0%} | {tot} | " + " | ".join(f"{c[i]} ({c[i] / tot:.0%})" for i in range(5)) + " |")
    L += ["", f"LaCAM total wall time: {wall / 60:.1f} min. Raw rows: `{out.relative_to(ROOT)}/feasibility.jsonl`."]
    (out / "feasibility.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
