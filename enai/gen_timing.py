import argparse
import json
import time

import numpy as np

from enai.m1 import fault_grid
from enai.replay import SUITES, load_algo, make_env, out_dir, positions, goals

HIST = 5


def measure(algo, n, map_name, env_seed, rho, rng):
    _, obs = make_env(n, env_seed, map_name=map_name)
    static = np.asarray(obs[0]["global_obstacles"], dtype=int)
    pos, gl = positions(obs), goals(obs)
    broken = rng.choice(n, max(1, round(rho * n)), replace=False)
    grid = fault_grid(static, [pos[b] for b in broken]).tolist()
    t = time.perf_counter()
    gen = algo._ObservationGenerator(grid, algo.input_parameters)
    t_build = time.perf_counter() - t
    t = time.perf_counter()
    gen.create_agents(pos, gl)
    for _ in range(HIST):
        gen.update_agents(pos, gl, [0] * n)
    t_restore = time.perf_counter() - t
    t = time.perf_counter()
    gen.update_agents(pos, gl, [0] * n)
    gen.generate_observations()
    t_step = time.perf_counter() - t
    return t_build, t_restore, t_step


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--instances", type=int, default=32)
    p.add_argument("--rho", type=float, default=0.1)
    a = p.parse_args()
    algo = load_algo("6M", "cpu")
    rng = np.random.default_rng(0)
    cases = [("warehouse", 64), ("warehouse", 128), ("mazes", 32), ("mazes", 48)]
    rows = []
    for suite, n in cases:
        S = SUITES[suite]
        T = np.array([measure(algo, n, S["map"](i), S["env_seed"](i), a.rho, rng) for i in range(a.instances)]) * 1000
        r = dict(suite=suite, n=n, instances=a.instances, build_ms=T[:, 0].tolist(), restore_ms=T[:, 1].tolist(),
                 step_ms=T[:, 2].tolist())
        rows.append(r)
        print(suite, n, " ".join(f"{k} mean={np.mean(T[:, j]):.2f} max={np.max(T[:, j]):.2f}"
                                  for j, k in enumerate(("build", "restore", "step"))), flush=True)
    out = out_dir("warehouse")
    with open(out / "d2_timing.jsonl", "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    L = ["## D2: observation generator setup time", "",
         f"One new generator per instance on the map with {a.rho:.0%} of robot cells as obstacles, CPU, single process.",
         "build = constructor (map preprocessing); restore = create_agents + 5 update_agents (cost2go for all robots,",
         "history); step = one update_agents + generate_observations for all robots. Times in ms over the first",
         f"{a.instances} instances (Warehouse seeds / Mazes maps), start positions.", "",
         "| map | N | build mean (max) | restore mean (max) | build + restore mean (max) | one step mean (max) | N x (build + restore) mean |",
         "|---|---|---|---|---|---|---|"]
    for r in rows:
        b, s, st = map(np.array, (r["build_ms"], r["restore_ms"], r["step_ms"]))
        L.append(f"| {r['suite']} | {r['n']} | {b.mean():.2f} ({b.max():.2f}) | {s.mean():.2f} ({s.max():.2f}) | "
                 f"{(b + s).mean():.2f} ({(b + s).max():.2f}) | {st.mean():.2f} ({st.max():.2f}) | {r['n'] * (b + s).mean():.0f} |")
    (out / "d2_timing.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
