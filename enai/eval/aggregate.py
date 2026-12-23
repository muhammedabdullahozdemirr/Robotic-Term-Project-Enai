import json
from collections import defaultdict

import numpy as np

from enai.eval.recovery import boot_ratio, free_value
from enai.eval.records import ci, load
from enai.base.replay import ROOT

CORE = ROOT / "results" / "episodes"
LOG = ROOT / "results" / "checks"
OUT = LOG / "night3.md"
RHOS = ("0.05", "0.1")
NA = "henüz yok"
NAMES = dict(free="no breakdown (same robots)", B1="B1", M1="M1 static copy", GN="M1 'no direction'",
             HD="M1 hidden", LR="local-reported", GI="global-inferred", LRH="local-reported + hidden",
             GIH="global-inferred + hidden", TB1="B1", TM1="M1 static copy", THD="M1 hidden",
             tfree="no breakdown (all robots)")


def reachable(suite, ns, seeds):
    from enai.method.m1 import robot_classes
    from enai.base.replay import load_scenario, make_env
    path = CORE / suite / "reachable.json"
    cache = json.load(open(path)) if path.exists() else {}
    grids, new = {}, False
    for n in ns:
        for seed in seeds:
            for rho in RHOS:
                key = f"{n}/{seed}/{rho}"
                if key in cache:
                    continue
                try:
                    sc = load_scenario(n, seed, suite)
                except FileNotFoundError:
                    continue
                if sc["t0"] is None:
                    continue
                g = (sc["map"], sc.get("env_seed", seed))
                if g not in grids:
                    _, obs = make_env(n, sc.get("env_seed", seed), map_name=sc["map"])
                    grids[g] = np.asarray(obs[0]["global_obstacles"], dtype=int)
                cls = robot_classes(grids[g], sc["positions"][sc["t0"]], sc["goals"], sc["broken"][rho])
                cache[key] = [i for i in range(n) if cls[i] == "reachable"]
                new = True
    if new:
        json.dump(cache, open(path, "w"))
    return cache


def episodes(suite, files, ns, seeds, temp=False):
    rows = [r for f in files for r in load(CORE / suite / f) if "error" not in r]
    ep = defaultdict(dict)
    zero = {}
    for r in rows:
        if r["rho"] == "0":
            zero[(r["n"], r["seed"], r["method"], r["stream"])] = r
            ep[(r["n"], "0", r["method"], r["seed"])][r["stream"]] = (float(r["reach_all"]), r["reach_cost"])
        else:
            ep[(r["n"], r["rho"], r["method"], r["seed"])][r["stream"]] = (float(r["reach_all"]), r["reach_cost"])
    R = None if temp else reachable(suite, ns, seeds)
    for (n, seed, m, s), z in zero.items():
        if m != "B1":
            continue
        for rho in RHOS:
            if temp:
                ep[(n, rho, "tfree", seed)][s] = (float(z["reach_all"]), z["reach_cost"])
            elif f"{n}/{seed}/{rho}" in R:
                ep[(n, rho, "free", seed)][s] = free_value(z, R[f"{n}/{seed}/{rho}"])
    return rows, ep


def per_scenario(ep, n, rho, m, streams=None, only=None):
    out = {}
    for (n_, rho_, m_, seed), d in ep.items():
        if (n_, rho_, m_) != (n, rho, m):
            continue
        ss = [s for s in d if (only is None or s in only) and (streams is None or s in streams.get(seed, ()))]
        if ss:
            out[seed] = np.mean([d[s] for s in ss], axis=0)
    return out


def paired(ep, n, rho, a, b, only=None):
    sa = {seed: set(d) for (n_, r_, m_, seed), d in ep.items() if (n_, r_, m_) == (n, rho, a)}
    sb = {seed: set(d) for (n_, r_, m_, seed), d in ep.items() if (n_, r_, m_) == (n, rho, b)}
    common = {s: sa[s] & sb[s] & (set(only) if only is not None else sa[s]) for s in sa if s in sb}
    common = {s: v for s, v in common.items() if v}
    A, B = per_scenario(ep, n, rho, a, common), per_scenario(ep, n, rho, b, common)
    seeds = sorted(set(A) & set(B))
    return np.array([A[s] - B[s] for s in seeds]).reshape(-1, 2), seeds


def streams_used(ep, n, rho, m):
    return sorted({s for (n_, r_, m_, _), d in ep.items() if (n_, r_, m_) == (n, rho, m) for s in d})


def cell(v, scale=1.0, d=1):
    return ci(v, scale, d) if len(v) else NA


def value_table(L, ep, ns, rhos, methods, only=None):
    L += ["| N | rho | method | scenarios | streams | success (%) | cost |", "|---|---|---|---|---|---|---|"]
    for n in ns:
        for rho in rhos:
            for m in methods:
                v = np.array(list(per_scenario(ep, n, rho, m, only=only).values())).reshape(-1, 2)
                st = ",".join(map(str, [s for s in streams_used(ep, n, rho, m) if only is None or s in only])) or "-"
                L.append(f"| {n} | {pct(rho)} | {NAMES[m]} | {len(v)} | {st} | {cell(v[:, 0], 100)} | {cell(v[:, 1])} |")
    L.append("")


def diff_table(L, ep, ns, rhos, pairs, only=None):
    L += ["| N | rho | difference | scenarios | success (pts) | cost (steps) |", "|---|---|---|---|---|---|"]
    for n in ns:
        for rho in rhos:
            for a, b in pairs:
                d, _ = paired(ep, n, rho, a, b, only)
                L.append(f"| {n} | {pct(rho)} | {a} − {b} | {len(d)} | {cell(d[:, 0], 100)} | {cell(d[:, 1])} |")
    L.append("")


def share_table(L, ep, ns, methods, rng, free="free", base="B1"):
    L += ["| N | rho | method | scenarios | recovered share | bootstrap 95% |", "|---|---|---|---|---|---|"]
    for n in ns:
        for rho in RHOS:
            for m in methods:
                num, s1 = paired(ep, n, rho, m, base)
                den, s2 = paired(ep, n, rho, free, base)
                common = sorted(set(s1) & set(s2))
                if not common:
                    L.append(f"| {n} | {pct(rho)} | {NAMES[m]} | 0 | {NA} | |")
                    continue
                nu = np.array([num[s1.index(s), 0] for s in common])
                de = np.array([den[s2.index(s), 0] for s in common])
                sh = nu.mean() / de.mean() if abs(de.mean()) > 1e-9 else float("nan")
                b = boot_ratio(nu, de, rng)
                L.append(f"| {n} | {pct(rho)} | {NAMES[m]} | {len(common)} | {sh:.2f} | "
                         f"{'[%.2f, %.2f]' % tuple(b) if b is not None else '-'} |")
    L.append("")


def pct(rho):
    return "0" if rho == "0" else f"{float(rho):.0%}"


def check_a(L):
    path = LOG / "check_a.jsonl"
    L += ["## Check a: tokens of static copy vs 'no direction' vs hidden", ""]
    if not path.exists():
        L += [NA, ""]
        return
    rows = [json.loads(l) for l in open(path)]
    L += ["Same state, same step: three observation builders fed the same positions and actions "
          "(M1 trajectory, t0 .. t0+7). Expected GN = M1 with greedy slot of believed-broken neighbours set to 0000 "
          "(only for robots whose M1 obs is patched); expected HD = M1 with believed-broken neighbour blocks removed, "
          "blocks shifted, '!' padding at the end. Count of tokens that differ from the expectation:", "",
          "| suite | N | seed | steps | GN slots changed | GN unexpected tokens | HD blocks hidden | HD unexpected tokens |",
          "|---|---|---|---|---|---|---|---|"]
    g = defaultdict(list)
    for r in rows:
        g[(r["suite"], r["n"], r["seed"])].append(r)
    for (s, n, seed), rs in g.items():
        L.append(f"| {s} | {n} | {seed} | {len(rs)} | {sum(r['gn_changed_slots'] for r in rs)} | "
                 f"{sum(r['gn_unexpected'] for r in rs)} | {sum(r['hd_hidden_blocks'] for r in rs)} | "
                 f"{sum(r['hd_unexpected'] for r in rs)} |")
    L.append("")


def check_b(L):
    L += ["## Check b: waiting near broken robots", ""]
    path = LOG / "mechanism.jsonl"
    if path.exists():
        rows = [json.loads(l) for l in open(path)]
        L += ["CPU re-run (not the MPS records), rho = 10%, first seeds. Wait rate = share of WAIT among chosen "
              "actions of healthy robots not at goal; near = static BFS distance <= 2 to a broken robot.", "",
              "| suite | N | mode | episodes | near: robot-steps | near: wait % | far: robot-steps | far: wait % | "
              "all healthy at goal |", "|---|---|---|---|---|---|---|---|---|"]
        g = defaultdict(list)
        for r in rows:
            g[(r["suite"], r["n"], r["mode"])].append(r)
        for (s, n, m), rs in sorted(g.items()):
            ns_, nw = sum(r["near"]["steps"] for r in rs), sum(r["near"]["waits"] for r in rs)
            fs, fw = sum(r["far"]["steps"] for r in rs), sum(r["far"]["waits"] for r in rs)
            ok = sum(r["all_healthy_at_goal"] for r in rs)
            L.append(f"| {s} | {n} | {m} | {len(rs)} | {ns_} | {100 * nw / max(ns_, 1):.1f} | {fs} | "
                     f"{100 * fw / max(fs, 1):.1f} | {ok}/{len(rs)} |")
        L.append("")
    else:
        L += [f"CPU re-run: {NA}", ""]
    L += ["Stalled robots near a broken robot (d <= 2) per episode, stream 0 MPS records:", "",
          "| suite | N | rho | M1 static | 'no direction' | hidden |", "|---|---|---|---|---|---|"]
    for suite, ns in (("warehouse", (64, 128)), ("mazes", (32, 48))):
        rows = [r for f in ("raw.jsonl", "ablations.jsonl") for r in load(CORE / suite / f)
                if r.get("stream", 0) == 0 and r["method"] in ("M1", "GN", "HD") and "stalled_detail" in r]
        for n in ns:
            for rho in RHOS:
                cells = []
                for m in ("M1", "GN", "HD"):
                    rs = [r for r in rows if r["n"] == n and r["rho"] == rho and r["method"] == m]
                    k = sum(1 for r in rs for s in r["stalled_detail"] if s["d_broken"] is not None and s["d_broken"] <= 2)
                    cells.append(f"{k / len(rs):.2f} ({len(rs)})" if rs else NA)
                L.append(f"| {suite} | {n} | {pct(rho)} | " + " | ".join(cells) + " |")
    L.append("")


def main():
    rng = np.random.default_rng(0)
    L = ["# Night 3 analysis", "",
         "Success = all reachable robots at goal; cost = mean cost per reachable robot from t0. Mean over streams "
         "inside a scenario, then mean ± 95% CI over scenarios. Differences paired per scenario on common streams.",
         f"'{NA}' = no rows yet.", ""]
    check_a(L)
    check_b(L)
    core = (("warehouse", "Warehouse", (64, 128)), ("mazes", "Mazes", (32, 48)))
    L += ["## Core scenarios: 'no direction' and hidden vs static copy (streams 0-2)", ""]
    for suite, title, ns in core:
        _, ep = episodes(suite, ("raw.jsonl", "ablations.jsonl"), ns, range(32))
        L += [f"### {title}", ""]
        value_table(L, ep, ns, RHOS, ("M1", "GN", "HD"))
        diff_table(L, ep, ns, RHOS, [("GN", "M1"), ("HD", "M1"), ("HD", "GN")])
    L += ["## Unseen scenarios (Warehouse seeds 32-63, Mazes maps 32-63), stream 0", ""]
    for suite, title, ns in (("warehouse_unseen", "Warehouse unseen", (64, 128)),
                             ("mazes_unseen", "Mazes unseen", (32, 48))):
        _, ep = episodes(suite, ("raw.jsonl", "ablations.jsonl"), ns, range(32, 64))
        L += [f"### {title}", ""]
        value_table(L, ep, ns, RHOS, ("free", "B1", "M1", "GN", "HD"))
        diff_table(L, ep, ns, RHOS, [("M1", "B1"), ("GN", "M1"), ("HD", "M1"), ("free", "B1")])
        share_table(L, ep, ns, ("M1", "GN", "HD"), rng)
    L += ["## Temporary breakdowns (d = 20), core scenarios", "",
          "Success and cost over all robots (broken robots are released and must reach their goal too).", ""]
    for suite, title, ns in core:
        _, ep = episodes(suite, ("raw.jsonl", "temporary.jsonl"), ns, range(32), temp=True)
        L += [f"### {title}", ""]
        value_table(L, ep, ns, RHOS, ("tfree", "TB1", "TM1", "THD"))
        diff_table(L, ep, ns, RHOS, [("TM1", "TB1"), ("THD", "TB1"), ("THD", "TM1"), ("tfree", "TB1")])
    L += ["## Local-reported and global-inferred with hiding (T = 5), core scenarios, stream 0", ""]
    for suite, title, ns in core:
        _, ep = episodes(suite, ("raw.jsonl", "ablations.jsonl", "variants.jsonl", "hidden_variants.jsonl"), ns,
                         range(32))
        L += [f"### {title}", ""]
        value_table(L, ep, ns, RHOS + ("0",), ("B1", "M1", "HD", "LR", "LRH", "GI", "GIH"), only={0})
        diff_table(L, ep, ns, RHOS, [("LRH", "HD"), ("GIH", "HD"), ("LRH", "LR"), ("GIH", "GI")], only={0})
        diff_table(L, ep, ns, ("0",), [("GIH", "B1"), ("GI", "B1")], only={0})
    L += ["## Random and 2M Warehouse, stream 0", ""]
    for suite, title, ns in (("random", "Random (6M)", (32, 64)), ("warehouse_2m", "Warehouse, 2M model", (128,))):
        _, ep = episodes(suite, ("raw.jsonl", "ablations.jsonl"), ns, range(32))
        L += [f"### {title}", ""]
        value_table(L, ep, ns, RHOS, ("free", "B1", "M1", "HD"))
        diff_table(L, ep, ns, RHOS, [("M1", "B1"), ("HD", "M1"), ("free", "B1")])
        share_table(L, ep, ns, ("M1", "HD"), rng)
    OUT.write_text("\n".join(L) + "\n")
    print(OUT)


if __name__ == "__main__":
    main()
