import argparse
import json
import time
from multiprocessing import get_context

import numpy as np

from enai.base.replay import SUITES, out_dir, suite_model
WINDOW = 32
METHODS = ("B1", "M1")
_algo = None


def _init(model, device):
    global _algo
    from enai.base.replay import load_algo
    _algo = load_algo(model, device)


def episode_metrics(traj, sc, broken, cls):
    from enai.method.m1 import bfs
    P, gl, static = traj["positions"], traj["goals"], traj["obstacles"]
    budget, final = sc["max_steps"] - sc["t0"], P[-1]
    healthy = [i for i in range(sc["n"]) if cls[i] != "broken"]
    cost, reached, stalled, dist_end = {}, {}, {}, {}
    for i in healthy:
        reached[i] = final[i] == gl[i]
        if reached[i]:
            k = len(P) - 1
            while k > 0 and P[k - 1][i] == gl[i]:
                k -= 1
            cost[i] = k
        else:
            cost[i] = budget
        d = bfs(static, gl[i])
        dist_end[i] = int(d[final[i]])
        past = P[max(0, len(P) - 1 - WINDOW)][i]
        stalled[i] = bool((not reached[i]) and d[final[i]] >= d[past])
    by = lambda c: [i for i in healthy if cls[i] == c]
    R = by("reachable")
    stalled_detail = []
    for i in healthy:
        if stalled[i]:
            d = bfs(static, final[i])
            ds = [int(d[final[b]]) for b in broken if d[final[b]] >= 0]
            stalled_detail.append(dict(robot=i, cls=cls[i], d_broken=min(ds) if ds else None))
    return dict(
        n_class={c: len(by(c)) for c in ("reachable", "goal_occupied", "disconnected")} | {"broken": len(broken)},
        reach_all=all(reached[i] for i in R), reach_frac=float(np.mean([reached[i] for i in R])),
        reach_cost=float(np.mean([cost[i] for i in R])),
        strict_all=all(reached[i] for i in healthy), healthy_cost=float(np.mean([cost[i] for i in healthy])),
        stalled={c: sum(stalled[i] for i in by(c)) for c in ("reachable", "goal_occupied", "disconnected")},
        stalled_detail=stalled_detail,
        goal_occupied_final_dist=[dist_end[i] for i in by("goal_occupied")],
        steps=len(P) - 1, budget=budget,
        cost={str(i): cost[i] for i in healthy},
        chosen_ne_applied=sum(c != a for C, A in zip(traj["chosen"], traj["applied"]) for c, a in zip(C, A)))


def run_job(job):
    from enai.method.belief import m1_global
    from enai.method.m1 import robot_classes
    from enai.base.replay import continuation, load_scenario
    n, seed, rho, feas, methods, suite, stream = job
    sc = load_scenario(n, seed, suite)
    broken = sc["broken"][rho] if float(rho) > 0 else []
    rows = []
    for method in methods:
        t = time.perf_counter()
        traj = continuation(_algo, sc, broken, on_t0=m1_global if method == "M1" else None, stream=stream)
        wall = time.perf_counter() - t
        cls = robot_classes(traj["obstacles"], traj["positions"][0], traj["goals"], broken)
        row = dict(suite=suite, stream=stream, n=n, seed=seed, rho=rho, method=method, t0=sc["t0"], k=len(broken),
                   wall_s=round(wall, 2),
                   certified=feas["certified"], reason=feas["reason"])
        row |= episode_metrics(traj, sc, broken, cls)
        if feas["certified"] and feas.get("lacam"):
            lc = dict(zip(feas["healthy"], feas["lacam"]["costs"]))
            row["lacam_cost"] = float(np.mean([lc[int(i)] for i in row["cost"]]))
            row["lacam_makespan"] = feas["lacam"]["makespan"]
        rows.append(row)
    return rows


def safe_job(job):
    import traceback
    try:
        return run_job(job)
    except Exception as e:
        n, seed, rho, _, methods, suite, stream = job
        return [dict(error=repr(e), trace=traceback.format_exc()[-2000:], suite=suite, stream=stream, n=n, seed=seed,
                     rho=rho, methods=methods)]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--agents", type=int, nargs="+", default=[128, 64])
    p.add_argument("--seeds", type=int, default=32)
    p.add_argument("--start", type=int, default=0)
    p.add_argument("--rhos", nargs="+", default=["0.05", "0.1"])
    p.add_argument("--model")
    p.add_argument("--stream", type=int, default=0)
    p.add_argument("--device", default="mps")
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--methods", nargs="+", default=list(METHODS))
    p.add_argument("--suite", default="warehouse", choices=list(SUITES))
    p.add_argument("--out")
    a = p.parse_args()
    out = out_dir(a.suite)
    a.out = a.out or str(out / "raw.jsonl")
    a.model = a.model or suite_model(a.suite)

    feas = {(r["n"], r["seed"], r["rho"]): r for r in map(json.loads, open(out / "feasibility.jsonl"))}
    done = set()
    try:
        for r in map(json.loads, open(a.out)):
            if r.get("stream", 0) == a.stream:
                done.add((r["n"], r["seed"], r["rho"], r["method"]))
    except FileNotFoundError:
        pass
    no_breakdown = dict(certified=True, reason=None)
    jobs = [(n, s, rho, feas[(n, s, rho)] if float(rho) > 0 else no_breakdown, a.methods, a.suite, a.stream)
            for n in a.agents for s in range(a.start, a.start + a.seeds) for rho in a.rhos
            if (n, s, "0.1") in feas and not all((n, s, rho, m) in done for m in a.methods)]
    print(f"{len(jobs)} jobs", flush=True)
    t = time.perf_counter()
    with get_context("spawn").Pool(a.workers, initializer=_init, initargs=(a.model, a.device)) as pool:
        for k, rows in enumerate(pool.imap_unordered(safe_job, jobs), 1):
            if "error" in rows[0]:
                with open(a.out + ".errors.jsonl", "a") as f:
                    f.write(json.dumps(rows[0]) + "\n")
                print(f"[{k}/{len(jobs)}] ERROR {rows[0]['n']}/{rows[0]['seed']}/{rows[0]['rho']} {rows[0]['error']}",
                      flush=True)
                continue
            with open(a.out, "a") as f:
                for r in rows:
                    f.write(json.dumps(r, default=lambda o: o.item()) + "\n")
            print(f"[{k}/{len(jobs)}] {time.perf_counter() - t:.0f}s " + " ".join(
                f"{r['n']}/{r['seed']}/{r['rho']}/{r['method']} reach={r['reach_frac']:.2f} cost={r['reach_cost']:.1f}"
                for r in rows), flush=True)
    print(f"TOTAL {time.perf_counter() - t:.0f}s", flush=True)


if __name__ == "__main__":
    main()
