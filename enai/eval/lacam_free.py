import argparse
import json
from multiprocessing import get_context

from enai.eval.feasibility import R, lacam_job, static_grid
from enai.base.replay import SUITES, load_scenario, out_dir


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--suite", default="warehouse", choices=list(SUITES))
    p.add_argument("--agents", type=int, nargs="+", default=[64, 128])
    p.add_argument("--seeds", type=int, default=32)
    p.add_argument("--start", type=int, default=0)
    p.add_argument("--time_limit", type=float, default=10.0)
    p.add_argument("--workers", type=int, default=4)
    a = p.parse_args()
    path = out_dir(a.suite) / "lacam_free.jsonl"
    done = set()
    if path.exists():
        done = {(r["n"], r["seed"]) for r in map(json.loads, open(path))}
    keys, jobs = [], []
    for n in a.agents:
        for seed in range(a.start, a.start + a.seeds):
            if (n, seed) in done:
                continue
            sc = load_scenario(n, seed, a.suite)
            if sc["t0"] is None:
                continue
            t0 = sc["t0"]
            starts = [(x - R, y - R) for x, y in sc["positions"][t0]]
            goals = [(x - R, y - R) for x, y in sc["goals"]]
            keys.append((n, seed, t0, sc["max_steps"] - t0))
            jobs.append((static_grid(sc), starts, goals, a.time_limit))
    with get_context("spawn").Pool(a.workers) as pool:
        for (n, seed, t0, budget), res in zip(keys, pool.imap(lacam_job, jobs)):
            row = dict(suite=a.suite, n=n, seed=seed, t0=t0, budget=budget) | res
            with open(path, "a") as f:
                f.write(json.dumps(row) + "\n")
            print(json.dumps({k: v for k, v in row.items() if k != "costs"}), flush=True)


if __name__ == "__main__":
    main()
