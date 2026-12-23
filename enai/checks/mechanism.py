import argparse
import json

import numpy as np

from enai.method.ablations import AblObs, run_ablation
from enai.method.m1 import bfs
from enai.base.replay import MAP_NAME, WAIT, load_algo, load_scenario, make_env, positions, tokens_hash

OUT = "results/overnight3"


def check_tokens(algo_by_mode, sc, broken, steps=8):
    n, t0 = sc["n"], sc["t0"]
    for al in algo_by_mode.values():
        al.reset_states()
    env, obs = make_env(n, sc.get("env_seed", sc["seed"]), sc["max_steps"], sc.get("map", MAP_NAME))
    for t in range(t0):
        for al in algo_by_mode.values():
            assert tokens_hash(al._prepare_inputs(0, obs)) == sc["obs_hashes"][t]
            al._last_actions[0] = list(sc["actions"][t])
        obs, *_ = env.step(list(sc["actions"][t]))
    pos = positions(obs)
    bos = {}
    for m, al in algo_by_mode.items():
        bos[m] = AblObs(al, obs, sc, m, broken)
        for i in range(n):
            bos[m].set_belief(i, {j: pos[j] for j in broken}, pos)
    res = []
    bset = set(broken)
    for t in range(t0, t0 + steps):
        pos = positions(obs)
        out = {m: [list(map(int, x)) for x in bos[m].prepare(al, obs)] for m, al in algo_by_mode.items()}
        bo = bos["M1"]
        C, W, K = bo.C2G, bo.W, bo.K
        gn_other = hd_other = 0
        gn_slots = hd_blocks = 0
        for i in range(n):
            nb = bo.neighbours(pos, i)
            bad = [a for a, j in enumerate(nb) if j != i and j in bset]
            exp_gn = list(out["M1"][i])
            if bo.key[i] is not None:
                for a in bad:
                    exp_gn[C + a * W + W - 1] = 50
                gn_slots += sum(out["M1"][i][C + a * W + W - 1] != 50 for a in bad)
            gn_other += sum(x != y for x, y in zip(out["GN"][i], exp_gn))
            keep = [out["M1"][i][C + a * W:C + (a + 1) * W] for a, j in enumerate(nb) if j == i or j not in bset]
            exp_hd = out["M1"][i][:C] + [x for b in keep for x in b] + [66] * (W * (K - len(keep))) + \
                out["M1"][i][C + K * W:]
            hd_blocks += len(bad)
            hd_other += sum(x != y for x, y in zip(out["HD"][i], exp_hd))
        res.append(dict(t=t, gn_changed_slots=int(gn_slots), gn_unexpected=int(gn_other),
                        hd_hidden_blocks=hd_blocks, hd_unexpected=int(hd_other)))
        chosen = [int(x) for x in algo_by_mode["M1"]._forward_batch(out["M1"])]
        applied = [WAIT if i in bset else c for i, c in enumerate(chosen)]
        for al in algo_by_mode.values():
            al._last_actions[0] = list(applied)
        obs, *_ = env.step(applied)
    return res


def wait_stats(traj, broken):
    static, gl = traj["obstacles"], traj["goals"]
    bset = set(broken)
    cells = [traj["positions"][0][j] for j in broken]
    dists = [bfs(static, c) for c in cells]
    near = dict(steps=0, waits=0)
    far = dict(steps=0, waits=0)
    for k, ch in enumerate(traj["chosen"]):
        P = traj["positions"][k]
        for i, a in enumerate(ch):
            if i in bset or P[i] == gl[i]:
                continue
            ds = [int(d[P[i]]) for d in dists if d[P[i]] >= 0]
            dmin = min(ds) if ds else None
            box = near if dmin is not None and dmin <= 2 else far
            box["steps"] += 1
            box["waits"] += int(a == WAIT)
    return near, far


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--part", choices=["a", "b"], required=True)
    p.add_argument("--seeds", type=int, default=8)
    p.add_argument("--device", default="cpu")
    a = p.parse_args()
    if a.part == "a":
        algos = {m: load_algo("6M", a.device) for m in ("M1", "GN", "HD")}
        with open(f"{OUT}/check_a.jsonl", "w") as f:
            for suite, n, seed in (("mazes", 32, 0), ("mazes", 48, 1), ("warehouse", 64, 0), ("warehouse", 128, 1)):
                sc = load_scenario(n, seed, suite)
                for r in check_tokens(algos, sc, sc["broken"]["0.1"]):
                    f.write(json.dumps(dict(suite=suite, n=n, seed=seed) | r) + "\n")
                print(suite, n, seed, "done", flush=True)
        return
    algo = load_algo("6M", a.device)
    path = f"{OUT}/mechanism.jsonl"
    done = set()
    try:
        done = {(r["suite"], r["n"], r["seed"], r["mode"]) for r in map(json.loads, open(path))}
    except FileNotFoundError:
        pass
    for suite, n in (("warehouse", 128), ("mazes", 48)):
        for seed in range(a.seeds):
            sc = load_scenario(n, seed, suite)
            br = sc["broken"]["0.1"]
            for mode in ("M1", "GN", "HD"):
                if (suite, n, seed, mode) in done:
                    continue
                traj = run_ablation(algo, sc, br, mode)
                near, far = wait_stats(traj, br)
                gl = traj["goals"]
                fin = traj["positions"][-1]
                ok = all(fin[i] == gl[i] for i in range(n) if i not in set(br))
                with open(path, "a") as f:
                    f.write(json.dumps(dict(suite=suite, n=n, seed=seed, rho="0.1", mode=mode, near=near, far=far,
                                            steps=len(traj["chosen"]), all_healthy_at_goal=ok)) + "\n")
                print(suite, n, seed, mode, near, far, flush=True)


if __name__ == "__main__":
    main()
