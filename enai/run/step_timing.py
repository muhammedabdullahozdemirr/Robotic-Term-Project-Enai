import argparse
import json
import time

from enai.method.ablations import abl_hook, continuation_hist
from enai.method.belief import m1_global
from enai.base.replay import continuation, load_algo, load_scenario
from enai.method.variants import variant_hook

HOOKS = {
    "B1": lambda: (continuation, None),
    "M1": lambda: (continuation, m1_global),
    "GN": lambda: (continuation_hist, abl_hook("GN")),
    "HD": lambda: (continuation_hist, abl_hook("HD")),
    "LR": lambda: (continuation, variant_hook("LR")),
    "GI": lambda: (continuation, variant_hook("GI")),
    "LI": lambda: (continuation, variant_hook("LI")),
}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--suite", default="warehouse")
    p.add_argument("--n", type=int, default=128)
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    p.add_argument("--rho", default="0.1")
    p.add_argument("--device", default="mps")
    p.add_argument("--methods", nargs="+", default=list(HOOKS))
    p.add_argument("--out", required=True)
    a = p.parse_args()
    algo = load_algo("6M", a.device)
    sc = load_scenario(a.n, a.seeds[0], a.suite)
    continuation(algo, sc, sc["broken"][a.rho])
    for s in a.seeds:
        sc = load_scenario(a.n, s, a.suite)
        br = sc["broken"][a.rho]
        for m in a.methods:
            run, hook = HOOKS[m]()
            t = time.perf_counter()
            traj = run(algo, sc, br, on_t0=hook)
            wall = time.perf_counter() - t
            steps = len(traj["chosen"])
            row = dict(suite=a.suite, n=a.n, seed=s, rho=a.rho, method=m, device=a.device, steps=steps,
                       wall_s=round(wall, 3), step_s=round(wall / max(1, steps), 4))
            print(json.dumps(row), flush=True)
            with open(a.out, "a") as f:
                f.write(json.dumps(row) + "\n")


if __name__ == "__main__":
    main()
