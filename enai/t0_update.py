import argparse
import json
import shutil

from enai.replay import SUITES, load_algo, make_scenario, out_dir, save_scenario, scenario_path, suite_model

AGENTS = {"warehouse": (64, 128), "mazes": (32, 48), "random": (32, 64), "warehouse_2m": (128,)}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--suites", nargs="+", default=list(AGENTS))
    p.add_argument("--rhos", type=float, nargs="+", default=[0.05, 0.1])
    a = p.parse_args()
    log = out_dir("warehouse").parent / "t0_update.jsonl"
    algos = {}
    for suite in a.suites:
        for n in AGENTS[suite]:
            k = int(round(max(a.rhos) * n))
            for seed in range(32):
                path = scenario_path(n, seed, suite)
                old = json.loads(path.read_text())
                if old.get("t0") is not None and len(old["eligible"]) >= k:
                    continue
                model = suite_model(suite)
                algos.setdefault(model, load_algo(model))
                sc = make_scenario(algos[model], n, seed, a.rhos, model, suite)
                backup = path.parent.parent / "scenarios_before_t0_rule" / path.name
                backup.parent.mkdir(exist_ok=True)
                if not backup.exists():
                    shutil.copy(path, backup)
                save_scenario(sc)
                row = dict(suite=suite, n=n, seed=seed, old_t0=old["t0"], old_eligible=len(old["eligible"]), k=k,
                           new_t0=sc["t0"], new_eligible=len(sc["eligible"]) if sc["t0"] is not None else None,
                           unusable=sc.get("unusable"))
                with open(log, "a") as f:
                    f.write(json.dumps(row) + "\n")
                print(json.dumps(row), flush=True)


if __name__ == "__main__":
    main()
