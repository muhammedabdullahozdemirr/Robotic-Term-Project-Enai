import numpy as np

from enai.core_report import CORE, RHOS, boot_ratio, collect, paired
from enai.night_report import ci, load
from enai.replay import ROOT

OUT = ROOT / "results" / "overnight2" / "h3.md"
SETS = [("warehouse", "Warehouse", (64, 128)), ("mazes", "Mazes", (32, 48))]


def main():
    rng = np.random.default_rng(0)
    L = ["# H3 and rho = 0", "",
         "Mean over available streams per scenario, then over scenarios (95% CI). Share CI by bootstrap over scenarios.",
         "", "## H3a: local-reported keeps >= half of global-reported gain: (LR - B1) / (M1 - B1)", "",
         "| suite | N | rho | scenarios | LR - B1 | M1 - B1 | share | bootstrap 95% | met (point) | met (CI) |",
         "|---|---|---|---|---|---|---|---|---|---|"]
    eps = {}
    for suite, name, ns in SETS:
        rows, ep = collect(suite, ns)
        eps[suite] = (rows, ep)
        for n in ns:
            for rho in RHOS:
                a, sa = paired(ep, n, rho, "LR", "B1")
                b, sb = paired(ep, n, rho, "M1", "B1")
                if len(a) < 2 or sa != sb:
                    L.append(f"| {name} | {n} | {rho} | {len(a)} | henüz yok | | | | | |")
                    continue
                sh = a[:, 0].mean() / b[:, 0].mean()
                bt = boot_ratio(a[:, 0], b[:, 0], rng)
                L.append(f"| {name} | {n} | {float(rho):.0%} | {len(a)} | {ci(a[:, 0], 100, 1)} | {ci(b[:, 0], 100, 1)} | "
                         f"{sh:.2f} | [{bt[0]:.2f}, {bt[1]:.2f}] | {sh >= 0.5} | {bt[0] >= 0.5} |")
    L += ["", "## H3b: at rho = 0, inferred variants lose at most 5 points vs B1 (all robots, paired)", "",
          "| suite | N | method | scenarios | streams | B1 | variant | variant - B1 | per stream: variant - B1 | "
          "met (point) | met (CI lower >= -5) |", "|---|---|---|---|---|---|---|---|---|---|---|"]
    for suite, name, ns in SETS:
        rows = load(CORE / suite / "raw.jsonl") + load(CORE / suite / "variants.jsonl")
        z = {(r["n"], r["seed"], r["stream"], r["method"]): float(r["reach_all"]) for r in rows if r["rho"] == "0"}
        for n in ns:
            for m in ("GI", "LI"):
                keys = [(s, st) for (n_, s, st, m_) in z if n_ == n and m_ == m and (n, s, st, "B1") in z]
                if not keys:
                    L.append(f"| {name} | {n} | {m} | 0 | | henüz yok | | | | | |")
                    continue
                streams = sorted({st for _, st in keys})
                seeds = sorted({s for s, _ in keys})
                dv = np.array([np.mean([z[(n, s, st, m)] - z[(n, s, st, "B1")] for st in streams if (s, st) in keys])
                               for s in seeds])
                bv = np.array([np.mean([z[(n, s, st, "B1")] for st in streams if (s, st) in keys]) for s in seeds])
                vv = bv + dv
                per = " / ".join(f"s{st}: {100 * np.mean([z[(n, s, st, m)] - z[(n, s, st, 'B1')] for s in seeds if (s, st) in keys]):+.1f}"
                                 for st in streams)
                lo = 100 * dv.mean() - 196 * dv.std(ddof=1) / np.sqrt(len(dv))
                L.append(f"| {name} | {n} | {m} | {len(seeds)} | {len(streams)} | {100 * bv.mean():.1f} | {100 * vv.mean():.1f} | "
                         f"{ci(dv, 100, 1)} | {per} | {100 * dv.mean() >= -5} | {lo >= -5} |")
    OUT.write_text("\n".join(L))
    print(OUT.read_text())


if __name__ == "__main__":
    main()
