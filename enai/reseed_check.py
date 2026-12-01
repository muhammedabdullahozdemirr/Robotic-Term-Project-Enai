import argparse
import json
from multiprocessing import get_context

import numpy as np

from enai.replay import out_dir

_algo = None


def _init():
    global _algo
    from enai.replay import load_algo
    _algo = load_algo("6M", "mps")


def job(args):
    from enai.replay import continuation, load_scenario
    n, seed, salt = args
    sc = load_scenario(n, seed)
    sc["reseed"] = int(np.random.SeedSequence([seed, n, salt]).generate_state(1)[0])
    tr = continuation(_algo, sc, [])
    final, gl = tr["positions"][-1], tr["goals"]
    frac = sum(p == g for p, g in zip(final, gl)) / n
    return dict(n=n, seed=seed, salt=salt, success=frac == 1.0, at_goal=frac, ep_len=sc["t0"] + len(tr["applied"]))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--n", type=int, default=128)
    p.add_argument("--salts", type=int, nargs="+", default=[2027, 2028])
    p.add_argument("--seeds", type=int, default=32)
    a = p.parse_args()
    jobs = [(a.n, s, salt) for salt in a.salts for s in range(a.seeds)]
    path = out_dir("warehouse") / "reseed_check.jsonl"
    with get_context("spawn").Pool(2, initializer=_init) as pool, open(path, "w") as f:
        for r in pool.imap_unordered(job, jobs):
            f.write(json.dumps(r) + "\n")
            print(json.dumps(r), flush=True)


if __name__ == "__main__":
    main()
