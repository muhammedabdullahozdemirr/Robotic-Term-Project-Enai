import argparse
import json
from collections import Counter, defaultdict

import numpy as np

from enai.eval.records import ci, load
from enai.base.replay import ROOT

CORE = ROOT / "results" / "episodes"
OUT = ROOT / "results" / "overnight" / "analysis.md"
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


def main():
    argparse.ArgumentParser().parse_args()
    rng = np.random.default_rng(0)
    L = ["# Overnight analysis", "",
         "Episode success = all reachable robots at goal. Cost = mean cost per reachable robot (steps from t0).",
         "Mean over streams inside a scenario first, then mean ± 95% CI over scenarios.",
         f"'{NA}' = no rows yet.", ""]
    stalled_rows, det_rows = [], []
    for suite, title, ns, h2 in SETS:
        rows, ep = collect(suite, ns)
        stalled_rows += rows
        det_rows += [r for r in rows if "detect" in r]
        L += [f"## {title}", ""]
        L += ["### Coverage (rows per stream, 32 = complete)", "",
              "| N | rho | method | stream 0 | stream 1 | stream 2 |", "|---|---|---|---|---|---|"]
        cnt = Counter((r["n"], r["rho"], r["method"], r["stream"]) for r in rows)
        for n in ns:
            for rho, ms in (("0", ("B1", "GI", "LI")), ("0.05", METHODS), ("0.1", METHODS)):
                for m in ms:
                    L.append(f"| {n} | {rho} | {m} | " + " | ".join(str(cnt.get((n, rho, m, s), 0)) for s in range(3)) + " |")
        L += ["", "### Success and cost", "",
              "| N | rho | method | scenarios | success (%) | cost |", "|---|---|---|---|---|---|"]
        for n in ns:
            for rho in RHOS:
                for m in ("free",) + METHODS:
                    v = np.array(list(per_scenario(ep, n, rho, m).values())).reshape(-1, 2)
                    L.append(f"| {n} | {float(rho):.0%} | {NAMES[m]} | {len(v)} | {cell(v[:, 0], 100)} | {cell(v[:, 1])} |")
        L += ["", "### Paired differences (success in points, cost in steps)", "",
              "| N | rho | difference | scenarios | success | cost |", "|---|---|---|---|---|---|"]
        for n in ns:
            for rho in RHOS:
                for a, b in [("M1", "B1"), ("LR", "M1"), ("GI", "M1"), ("LI", "M1"), ("free", "B1")]:
                    d, _ = paired(ep, n, rho, a, b)
                    L.append(f"| {n} | {float(rho):.0%} | {a} - {b} | {len(d)} | {cell(d[:, 0], 100)} | {cell(d[:, 1])} |")
        L += ["", "### Recovered share (M - B1) / (no breakdown - B1), success", "",
              "| N | rho | method | scenarios | share | bootstrap 95% |", "|---|---|---|---|---|---|"]
        shares = {}
        for n in ns:
            for rho in RHOS:
                for m in ("M1", "LR", "GI", "LI"):
                    num, s1 = paired(ep, n, rho, m, "B1")
                    den, s2 = paired(ep, n, rho, "free", "B1")
                    common = sorted(set(s1) & set(s2))
                    if not common:
                        L.append(f"| {n} | {float(rho):.0%} | {m} | 0 | {NA} | {NA} |")
                        continue
                    nu = np.array([num[s1.index(s), 0] for s in common])
                    de = np.array([den[s2.index(s), 0] for s in common])
                    share = nu.mean() / de.mean() if abs(de.mean()) > 1e-9 else float("nan")
                    shares[(n, rho, m)] = share
                    b = boot_ratio(nu, de, rng)
                    bs = f"[{b[0]:.2f}, {b[1]:.2f}]" if b is not None else "-"
                    L.append(f"| {n} | {float(rho):.0%} | {m} | {len(common)} | {share:.2f} | {bs} |")
        L += ["", "### Hypotheses", "",
              "| N | rho | check | value | 95% CI | met (point) | met (CI) |", "|---|---|---|---|---|---|---|"]
        for n in ns:
            for rho in RHOS:
                d, _ = paired(ep, n, rho, "free", "B1")
                if rho == "0.05":
                    if len(d):
                        m_, h_ = 100 * d[:, 0].mean(), 196 * d[:, 0].std(ddof=1) / np.sqrt(len(d)) if len(d) > 1 else 0
                        L.append(f"| {n} | 5% | H1: B1 loses >= 20 pts | {m_:.1f} | ± {h_:.1f} | {m_ >= 20} | {m_ - h_ >= 20} |")
                    else:
                        L.append(f"| {n} | 5% | H1: B1 loses >= 20 pts | {NA} | | | |")
                s = shares.get((n, rho, "M1"))
                L.append(f"| {n} | {float(rho):.0%} | H2: M1 recovers >= {h2:.2f} of loss | "
                         f"{'%.2f' % s if s is not None else NA} | see share table | "
                         f"{s >= h2 if s is not None else ''} | |")
                c, _ = paired(ep, n, rho, "M1", "B1")
                if len(c):
                    m_ = c[:, 1].mean()
                    h_ = 1.96 * c[:, 1].std(ddof=1) / np.sqrt(len(c)) if len(c) > 1 else 0
                    L.append(f"| {n} | {float(rho):.0%} | H2: M1 cost < B1 cost | {m_:.2f} | ± {h_:.2f} | {m_ < 0} | {m_ + h_ < 0} |")
                else:
                    L.append(f"| {n} | {float(rho):.0%} | H2: M1 cost < B1 cost | {NA} | | | |")
        L.append("")
    L += ["## Stalled robots (robots not at goal whose distance did not shrink in the last 32 steps)", "",
          "BFS distance on the static map from the stalled robot to the nearest broken robot.", "",
          "| suite | N | rho | method | episodes | stalled per episode | d=1 | d=2 | d=3 | d=4-5 | d=6-10 | d>10 | no broken |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    g = defaultdict(list)
    for r in stalled_rows:
        if "stalled_detail" in r:
            g[(r["suite"], r["n"], r["rho"], r["method"])].append(r)
    for (suite, n, rho, m), rs in sorted(g.items()):
        ds = [s["d_broken"] for r in rs for s in r["stalled_detail"]]
        bins = [sum(d == 1 for d in ds if d is not None), sum(d == 2 for d in ds if d is not None),
                sum(d == 3 for d in ds if d is not None), sum(4 <= d <= 5 for d in ds if d is not None),
                sum(6 <= d <= 10 for d in ds if d is not None), sum(d > 10 for d in ds if d is not None),
                sum(d is None for d in ds)]
        L.append(f"| {suite} | {n} | {rho} | {m} | {len(rs)} | {len(ds) / len(rs):.2f} | " + " | ".join(map(str, bins)) + " |")
    if not g:
        L.append(f"| {NA} | | | | | | | | | | | | |")
    L += ["", "## Detection", "",
          "Precision and recall: micro average over robot-steps from t0 (local: rows of healthy robots; recall against "
          "broken robots already seen). Delay: global per broken robot from t0; local per (robot, broken robot) pair "
          "from first sight after t0; undetected = remaining budget.", "",
          "| suite | N | rho | method | episodes | precision | recall | mean delay | median delay | undetected | "
          "false adds / ep | false robot-steps / ep | healthy suspected (%) | holders (%) |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    g = defaultdict(list)
    for r in det_rows:
        g[(r["suite"], r["n"], r["rho"], r["method"])].append(r["detect"])
    for (suite, n, rho, m), ds in sorted(g.items()):
        tp, npos = sum(d["tp"] for d in ds), sum(d["npos"] for d in ds)
        rn, rd = sum(d["rnum"] for d in ds), sum(d["rden"] for d in ds)
        dl = [x for d in ds for x in d["delay"]]
        hold = [d["frac_holders"] for d in ds if d["frac_holders"] is not None]
        L.append(f"| {suite} | {n} | {rho} | {m} | {len(ds)} | {tp / npos if npos else float('nan'):.3f} | "
                 f"{rn / rd if rd else float('nan'):.3f} | {np.mean(dl) if dl else float('nan'):.1f} | "
                 f"{np.median(dl) if dl else float('nan'):.0f} | {sum(d['undetected'] for d in ds)} | "
                 f"{np.mean([d['false_adds'] for d in ds]):.1f} | {np.mean([d['fp_steps'] for d in ds]):.1f} | "
                 f"{100 * np.mean([d['frac_healthy_suspected'] for d in ds]):.1f} | "
                 f"{100 * np.mean(hold) if hold else float('nan'):.1f} |")
    if not g:
        L.append(f"| {NA} | | | | | | | | | | | | | |")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
