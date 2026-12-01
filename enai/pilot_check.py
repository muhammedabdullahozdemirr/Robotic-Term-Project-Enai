import json
import time

from enai.replay import ROOT, continuation, load_algo, load_scenario, make_scenario

CASES = [(64, s) for s in range(4)] + [(128, s) for s in range(4)]


def main():
    algo = load_algo()
    out = dict(reference=[], continuation=[], timing=[])
    for n, seed in CASES:
        saved = load_scenario(n, seed)
        again = make_scenario(algo, n, seed, [0.05, 0.1])
        same = again["reseed"] == saved["reseed"] and again["actions"] == saved["actions"] and [[tuple(p) for p in s] for s in again["positions"]] == saved["positions"]
        out["reference"].append(dict(n=n, seed=seed, t0=saved["t0"], same_as_file=same))
        for rho in ("0.05", "0.1"):
            runs = []
            for _ in range(2):
                t = time.perf_counter()
                tr = continuation(algo, saved, saved["broken"][rho])
                runs.append((tr, time.perf_counter() - t))
            same_c = runs[0][0]["applied"] == runs[1][0]["applied"] and runs[0][0]["positions"] == runs[1][0]["positions"]
            out["continuation"].append(dict(n=n, seed=seed, rho=rho, same_twice=same_c))
            for tr, dt in runs:
                out["timing"].append(dict(n=n, rho=rho, t0=saved["t0"], steps_after_t0=len(tr["applied"]), wall_s=round(dt, 2)))
        print(json.dumps(out["reference"][-1]), flush=True)
    path = ROOT / "results" / "pilot" / "phase_a_check.json"
    path.write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
