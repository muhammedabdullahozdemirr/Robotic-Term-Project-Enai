import numpy as np

from enai.core_report import CORE
from enai.night_report import ci, load
from enai.replay import ROOT

OUT = ROOT / "results" / "overnight2" / "ablations.md"
SETS = [("warehouse", "Warehouse", (64, 128)), ("mazes", "Mazes", (32, 48))]
ABL = dict(M1="M1 global-reported (greedy: static copy)", GO="greedy from blocked map", GN="greedy 'no direction'",
           CO="cost-to-go only", GY="greedy only", HD="broken hidden in neighbour tokens",
           HC="broken history = chosen action", X3="rule (iii) off")


def index(rows):
    return {(r["n"], r["seed"], r["rho"], r["method"]): r for r in rows if r.get("stream", 0) == 0}


def pair(d, n, rho, a, b, ma, mb):
    seeds = [s for s in range(32) if (n, s, rho, ma) in a and (n, s, rho, mb) in b]
    x = np.array([[a[(n, s, rho, ma)]["reach_all"] - b[(n, s, rho, mb)]["reach_all"],
                   a[(n, s, rho, ma)]["reach_cost"] - b[(n, s, rho, mb)]["reach_cost"]] for s in seeds], float)
    return x.reshape(-1, 2)


def summ(d, n, rho, m):
    v = [d[k] for k in d if k[0] == n and k[2] == rho and k[3] == m]
    if not v:
        return None
    s = np.array([float(r["reach_all"]) for r in v])
    c = np.array([r["reach_cost"] for r in v])
    return len(v), ci(s, 100, 1), ci(c, 1, 1)


def det(d, n, rho, m):
    v = [d[k] for k in d if k[0] == n and k[2] == rho and k[3] == m and "detect" in d[k]]
    if not v:
        return "-", "-", "-", "-"
    tp, npos = sum(r["detect"]["tp"] for r in v), sum(r["detect"]["npos"] for r in v)
    rn, rd = sum(r["detect"]["rnum"] for r in v), sum(r["detect"]["rden"] for r in v)
    dl = [x for r in v for x in r["detect"]["delay"]]
    fa = np.mean([r["detect"]["false_adds"] for r in v])
    return (f"{tp / npos:.3f}" if npos else "-", f"{rn / rd:.3f}" if rd else "-",
            f"{np.mean(dl):.1f}" if dl else "-", f"{fa:.1f}")


def main():
    L = ["# T sweep and ablations (stream 0)", "",
         "Episode success over reachable robots (%), cost per reachable robot. Mean ± 95% CI over scenarios "
         "(stream 0 only). Differences are paired per scenario. 'henüz yok' = no rows yet.", ""]
    for suite, name, ns in SETS:
        base = index(load(CORE / suite / "raw.jsonl"))
        T = {5: index(load(CORE / suite / "variants.jsonl"))}
        for t in (3, 8):
            T[t] = index(load(CORE / suite / f"tsweep_T{t}.jsonl"))
        ab = index(load(CORE / suite / "ablations.jsonl"))
        L += [f"## {name}", "", "### T sweep", "",
              "| N | rho | method | T | episodes | success | cost | − M1 (rho>0) / − B1 (rho=0): success | cost | "
              "precision | recall | mean delay | false adds/ep |",
              "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for n in ns:
            for rho in ("0.05", "0.1", "0"):
                ref = "M1" if rho != "0" else "B1"
                for m in ("GI", "LI"):
                    for t in (3, 5, 8):
                        s = summ(T[t], n, rho, m)
                        if s is None:
                            L.append(f"| {n} | {rho} | {m} | {t} | 0 | henüz yok | | | | | | | |")
                            continue
                        x = pair(None, n, rho, T[t], base, m, ref)
                        p, r, dl, fa = det(T[t], n, rho, m)
                        L.append(f"| {n} | {rho} | {m} | {t} | {s[0]} | {s[1]} | {s[2]} | "
                                 f"{ci(x[:, 0], 100, 1) if len(x) else '-'} | {ci(x[:, 1], 1, 2) if len(x) else '-'} | "
                                 f"{p} | {r} | {dl} | {fa} |")
        L += ["", "### Ablations (global-reported)", "",
              "| N | rho | variant | episodes | success | cost | − M1: success | − M1: cost |",
              "|---|---|---|---|---|---|---|---|"]
        for n in ns:
            for rho in ("0.05", "0.1"):
                for m, lab in ABL.items():
                    src = base if m == "M1" else ab
                    s = summ(src, n, rho, m)
                    if s is None:
                        L.append(f"| {n} | {rho} | {lab} | 0 | henüz yok | | | |")
                        continue
                    x = pair(None, n, rho, src, base, m, "M1") if m != "M1" else np.zeros((0, 2))
                    L.append(f"| {n} | {rho} | {lab} | {s[0]} | {s[1]} | {s[2]} | "
                             f"{ci(x[:, 0], 100, 1) if len(x) else '-'} | {ci(x[:, 1], 1, 2) if len(x) else '-'} |")
        L.append("")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text("\n".join(L))
    print(OUT)


if __name__ == "__main__":
    main()
