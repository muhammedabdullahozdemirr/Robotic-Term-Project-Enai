import argparse
import json
import time
import traceback
from multiprocessing import get_context

from enai.run.runner import episode_metrics
from enai.base.replay import SUITES, out_dir, suite_model

_algo = None


def _init(model, device):
    global _algo
    from enai.base.replay import load_algo
    _algo = load_algo(model, device)


def run_episode(algo, sc, broken, method, stream, T, R):
    from enai.method.belief import m1_global
    from enai.base.replay import continuation
    from enai.method.variants import variant_hook
    store = {}
    hook = None if method == "B1" else m1_global if method == "M1" else variant_hook(method, T, R, store)
    t = time.perf_counter()
    traj = continuation(algo, sc, broken, on_t0=hook, stream=stream)
    wall = time.perf_counter() - t
    return traj, wall, store


def run_job(job):
    from enai.method.m1 import robot_classes
    from enai.base.replay import load_scenario
    n, seed, rho, feas, methods, suite, stream, T, R = job
    sc = load_scenario(n, seed, suite)
    broken = sc["broken"][rho] if float(rho) > 0 else []
    rows, det = [], []
    for method in methods:
        traj, wall, store = run_episode(_algo, sc, broken, method, stream, T, R)
        cls = robot_classes(traj["obstacles"], traj["positions"][0], traj["goals"], broken)
        row = dict(suite=suite, stream=stream, n=n, seed=seed, rho=rho, method=method, t0=sc["t0"], k=len(broken),
                   wall_s=round(wall, 2), step_s=round(wall / max(1, len(traj["chosen"])), 4),
                   certified=feas["certified"], reason=feas["reason"])
        row |= episode_metrics(traj, sc, broken, cls)
        if "tracker" in store:
            row["detect"] = store["tracker"].summary()
            row["max_gens"] = store["belief"].max_gens
            det.append(dict(suite=suite, stream=stream, n=n, seed=seed, rho=rho, method=method,
                            events=store["tracker"].events))
        rows.append(row)
    return rows, det


def safe_job(job):
    try:
        return run_job(job)
    except Exception as e:
        n, seed, rho, _, methods, suite, stream, *_ = job
        return [dict(error=repr(e), trace=traceback.format_exc()[-2000:], suite=suite, stream=stream, n=n,
                     seed=seed, rho=rho, methods=methods)], []


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--agents", type=int, nargs="+", default=[128, 64])
    p.add_argument("--seeds", type=int, default=32)
    p.add_argument("--start", type=int, default=0)
    p.add_argument("--rhos", nargs="+", default=["0.05", "0.1"])
    p.add_argument("--stream", type=int, default=0)
    p.add_argument("--device", default="mps")
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--methods", nargs="+", default=["LR", "GI", "LI"])
    p.add_argument("--suite", default="warehouse", choices=list(SUITES))
    p.add_argument("--T", type=int, default=5)
    p.add_argument("--R", type=int, default=5)
    p.add_argument("--only", nargs="*", help="n:seed pairs")
    p.add_argument("--out", required=True)
    a = p.parse_args()
    feas = {(r["n"], r["seed"], r["rho"]): r for r in map(json.loads, open(out_dir(a.suite) / "feasibility.jsonl"))}
    done = set()
    try:
        for r in map(json.loads, open(a.out)):
            if r.get("stream", 0) == a.stream:
                done.add((r["n"], r["seed"], r["rho"], r["method"]))
    except FileNotFoundError:
        pass
    only = {tuple(map(int, x.split(":"))) for x in a.only} if a.only else None
    free = dict(certified=True, reason=None)
    jobs = []
    for n in a.agents:
        for s in range(a.start, a.start + a.seeds):
            if only and (n, s) not in only:
                continue
            if (n, s, "0.1") not in feas:
                continue
            for rho in a.rhos:
                todo = [m for m in a.methods if (n, s, rho, m) not in done]
                if todo:
                    jobs.append((n, s, rho, feas[(n, s, rho)] if float(rho) > 0 else free, todo, a.suite, a.stream,
                                 a.T, a.R))
    print(f"{len(jobs)} jobs", flush=True)
    t = time.perf_counter()
    model = suite_model(a.suite)
    with get_context("spawn").Pool(a.workers, initializer=_init, initargs=(model, a.device)) as pool:
        for k, (rows, det) in enumerate(pool.imap_unordered(safe_job, jobs), 1):
            if "error" in rows[0]:
                with open(a.out + ".errors.jsonl", "a") as f:
                    f.write(json.dumps(rows[0]) + "\n")
                print(f"[{k}/{len(jobs)}] ERROR {rows[0]['n']}/{rows[0]['seed']}/{rows[0]['rho']} {rows[0]['error']}",
                      flush=True)
                continue
            with open(a.out, "a") as f:
                for r in rows:
                    f.write(json.dumps(r, default=lambda o: o.item()) + "\n")
            if det:
                with open(a.out.replace(".jsonl", "") + "_detect.jsonl", "a") as f:
                    for d in det:
                        f.write(json.dumps(d) + "\n")
            print(f"[{k}/{len(jobs)}] {time.perf_counter() - t:.0f}s " + " ".join(
                f"{r['n']}/{r['seed']}/{r['rho']}/{r['method']} reach={r['reach_frac']:.2f} cost={r['reach_cost']:.1f}"
                f" step={r['step_s']}" for r in rows), flush=True)
    print(f"TOTAL {time.perf_counter() - t:.0f}s", flush=True)


if __name__ == "__main__":
    main()
