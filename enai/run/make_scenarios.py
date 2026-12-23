import argparse
import json
import time

from enai.base.replay import SUITES, load_algo, make_scenario, out_dir, save_scenario, scenario_path, suite_model


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--agents", type=int, nargs="+", default=[64, 128])
    p.add_argument("--seeds", type=int, default=32)
    p.add_argument("--start", type=int, default=0)
    p.add_argument("--rhos", type=float, nargs="+", default=[0.05, 0.1])
    p.add_argument("--model")
    p.add_argument("--device", default="mps")
    p.add_argument("--suite", default="warehouse", choices=list(SUITES))
    a = p.parse_args()
    a.model = a.model or suite_model(a.suite)

    algo = load_algo(a.model, a.device)
    log = out_dir(a.suite) / "scenarios" / "index.jsonl"
    log.parent.mkdir(parents=True, exist_ok=True)
    for n in a.agents:
        for seed in range(a.start, a.start + a.seeds):
            if scenario_path(n, seed, a.suite).exists():
                continue
            t = time.perf_counter()
            sc = make_scenario(algo, n, seed, a.rhos, a.model, a.suite)
            save_scenario(sc)
            row = dict(n=n, seed=seed, t0=sc["t0"], drawn_t0=sc["drawn_t0"], wall_s=round(time.perf_counter() - t, 2))
            row |= dict(unusable=sc["unusable"]) if sc["t0"] is None else dict(
                eligible=len(sc["eligible"]), broken={k: len(v) for k, v in sc["broken"].items()})
            with open(log, "a") as f:
                f.write(json.dumps(row) + "\n")
            print(json.dumps(row), flush=True)


if __name__ == "__main__":
    main()
