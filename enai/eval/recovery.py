import json
from collections import defaultdict

import numpy as np

from enai.eval.records import ci, load
from enai.base.replay import ROOT

CORE = ROOT / "results" / "episodes"
SETS = [("warehouse", "Warehouse", (64, 128), 0.5), ("mazes", "Mazes", (32, 48), 0.25)]
RHOS = ("0.05", "0.1")
METHODS = ("B1", "M1", "LR", "GI", "LI")
NAMES = dict(free="no breakdown (same robots)", B1="B1", M1="M1 global-reported", LR="M1 local-reported",
             GI="M1 global-inferred", LI="M1 local-inferred")
NA = "henüz yok"


def reachable_sets(suite, ns):
    path = CORE / suite / "reachable.json"
    cache = json.load(open(path)) if path.exists() else {}
    from enai.method.m1 import robot_classes
    from enai.base.replay import load_scenario, make_env
    grids = {}
    for n in ns:
        for seed in range(32):
            for rho in RHOS:
                key = f"{n}/{seed}/{rho}"
                if key in cache:
                    continue
                sc = load_scenario(n, seed, suite)
                if sc["t0"] is None:
                    continue
                g = (sc["map"], sc.get("env_seed", seed))
                if g not in grids:
                    _, obs = make_env(n, sc.get("env_seed", seed), map_name=sc["map"])
                    grids[g] = np.asarray(obs[0]["global_obstacles"], dtype=int)
                cls = robot_classes(grids[g], sc["positions"][sc["t0"]], sc["goals"], sc["broken"][rho])
                cache[key] = [i for i in range(n) if cls[i] == "reachable"]
    json.dump(cache, open(path, "w"))
    return cache


def free_value(z, R):
    c, b = z["cost"], z["budget"]
    reached = [c[str(i)] < b or z["reach_all"] for i in R]
    return float(all(reached)), float(np.mean([c[str(i)] for i in R]))


def collect(suite, ns):
    rows = load(CORE / suite / "raw.jsonl") + load(CORE / suite / "variants.jsonl")
    R = reachable_sets(suite, ns)
    ep = defaultdict(dict)
    zero = {}
    for r in rows:
        if r["rho"] == "0":
            zero[(r["n"], r["seed"], r["method"], r["stream"])] = r
        else:
            ep[(r["n"], r["rho"], r["method"], r["seed"])][r["stream"]] = (float(r["reach_all"]), r["reach_cost"])
    for (n, seed, m, s), z in zero.items():
        if m != "B1":
            continue
        for rho in RHOS:
            key = f"{n}/{seed}/{rho}"
            if key in R:
                ep[(n, rho, "free", seed)][s] = free_value(z, R[key])
    return rows, ep


def per_scenario(ep, n, rho, m, streams=None):
    out = {}
    for (n_, rho_, m_, seed), d in ep.items():
        if (n_, rho_, m_) == (n, rho, m):
            v = [d[s] for s in d if streams is None or s in streams.get(seed, ())]
            if v:
                out[seed] = np.mean(v, axis=0)
    return out


def paired(ep, n, rho, a, b):
    sa = {seed: set(d) for (n_, r_, m_, seed), d in ep.items() if (n_, r_, m_) == (n, rho, a)}
    sb = {seed: set(d) for (n_, r_, m_, seed), d in ep.items() if (n_, r_, m_) == (n, rho, b)}
    common = {s: sa[s] & sb[s] for s in sa if s in sb and sa[s] & sb[s]}
    A, B = per_scenario(ep, n, rho, a, common), per_scenario(ep, n, rho, b, common)
    seeds = sorted(set(A) & set(B))
    return np.array([A[s] - B[s] for s in seeds]).reshape(-1, 2), seeds


def boot_ratio(num, den, rng, k=2000):
    if len(num) < 2:
        return None
    idx = rng.integers(0, len(num), (k, len(num)))
    d = den[idx].mean(1)
    r = np.where(np.abs(d) > 1e-9, num[idx].mean(1) / np.where(np.abs(d) > 1e-9, d, 1), np.nan)
    r = r[~np.isnan(r)]
    return np.percentile(r, [2.5, 97.5]) if len(r) else None


def cell(v, scale=1.0, d=1):
    return ci(v, scale, d) if len(v) else NA
