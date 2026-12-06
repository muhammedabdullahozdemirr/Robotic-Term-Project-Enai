import json
from collections import defaultdict

import numpy as np

from enai.m1 import robot_classes
from enai.night_report import ci, load
from enai.replay import ROOT, load_scenario, make_env, out_dir

GROUPS = [("warehouse", "Warehouse", (64, 128)), ("mazes", "Mazes", (32, 48))]
OUT = ROOT / "results" / "repro_check"


def full_grid(sc):
    _, obs = make_env(sc["n"], sc.get("env_seed", sc["seed"]), map_name=sc["map"])
    return np.asarray(obs[0]["global_obstacles"], dtype=int)


def main():
    rows_out, L = [], ["| suite | N | robot set | method | scenarios | all reachable at goal (%) | cost per reachable robot |",
                       "|---|---|---|---|---|---|---|"]
    ambiguous, checks = 0, [0, 0]
    for suite, title, ns in GROUPS:
        d = out_dir(suite)
        z = {(r["n"], r["seed"], r["stream"]): r for r in load(d / "raw_rho0.jsonl")}
        br = load(d / "raw.jsonl")
        for n in ns:
            for rho in ("0.05", "0.1"):
                acc = defaultdict(lambda: defaultdict(list))
                for seed in range(32):
                    sc = load_scenario(n, seed, suite)
                    broken = sc["broken"][rho]
                    cls = robot_classes(full_grid(sc), sc["positions"][sc["t0"]], sc["goals"], broken)
                    R = [i for i in range(n) if cls[i] == "reachable"]
                    for r in br:
                        if r["n"] == n and r["seed"] == seed and r["rho"] == rho:
                            checks[0] += 1
                            checks[1] += r["n_class"]["reachable"] == len(R)
                            acc[seed][r["method"]].append((float(r["reach_all"]), r["reach_cost"]))
                    for s in (0, 1, 2):
                        z0 = z.get((n, seed, s))
                        if z0 is None:
                            continue
                        c, b = z0["cost"], z0["budget"]
                        reached = [c[str(i)] < b or z0["reach_all"] for i in R]
                        last = round(z0["reach_frac"] * n) - sum(v < b for v in c.values())
                        ambiguous += 0 < sum(not x for x in reached) <= last
                        acc[seed]["rho0"].append((float(all(reached)), float(np.mean([c[str(i)] for i in R]))))
                per = {m: {s: np.mean(acc[s][m], axis=0) for s in acc if acc[s][m]} for m in ("rho0", "B1", "M1")}
                for m, lab in (("rho0", "no breakdown"), ("B1", "B1"), ("M1", "M1")):
                    v = np.array(list(per[m].values()))
                    L.append(f"| {title} | {n} | {float(rho):.0%} reachable | {lab} | {len(v)} | {ci(v[:, 0], 100, 1)} | {ci(v[:, 1])} |")
                for m in ("B1", "M1"):
                    sd = [s for s in per[m] if s in per["rho0"]]
                    dd = np.array([per[m][s] - per["rho0"][s] for s in sd])
                    L.append(f"| {title} | {n} | {float(rho):.0%} reachable | {m} - no breakdown | {len(sd)} | "
                             f"{ci(dd[:, 0], 100, 1)} | {ci(dd[:, 1])} |")
                for s in per["rho0"]:
                    rows_out.append(dict(suite=suite, n=n, rho=rho, seed=s,
                                         **{m: per[m][s].tolist() for m in per if s in per[m]}))
    L += ["", f"Class check: reachable count equals the stored n_class in {checks[1]}/{checks[0]} breakdown rows.",
          f"rho=0 episodes where robots that arrived at the last step could flip success: {ambiguous}."]
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / "paired_rho0.jsonl", "w") as f:
        for r in rows_out:
            f.write(json.dumps(r) + "\n")
    (OUT / "paired_rho0_table.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
