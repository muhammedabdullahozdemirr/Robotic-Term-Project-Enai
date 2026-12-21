from collections import Counter

import matplotlib

matplotlib.use("pdf")
import matplotlib.pyplot as plt
import numpy as np

from enai.core_report import RHOS, boot_ratio, collect, paired, per_scenario
from enai.night_report import load
from enai.core_report import CORE
from enai.replay import ROOT

FIG = ROOT / "results" / "figures"
SETS = [("warehouse", "Warehouse", (64, 128)), ("mazes", "Mazes", (32, 48))]
METH = ["free", "B1", "M1", "LR", "GI", "LI"]
LABEL = dict(free="No breakdown", B1="B1", M1="M1 global-rep.", LR="M1 local-rep.", GI="M1 global-inf.",
             LI="M1 local-inf.")
COLOR = dict(free="#9c9c9c", B1="#257de0", M1="#f47230", LR="#00b894", GI="#f2a600", LI="#ee7fac")
HATCH = dict(free="", B1="////", M1="", LR="....", GI="xxxx", LI="\\\\\\\\")
MARK = dict(B1="o", M1="s", LR="^", GI="D", LI="v")
CM = 1 / 2.54
plt.rcParams.update({"font.size": 7, "axes.titlesize": 8, "axes.labelsize": 7, "legend.fontsize": 7,
                     "xtick.labelsize": 7, "ytick.labelsize": 7, "pdf.fonttype": 42, "hatch.linewidth": 0.5,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.6,
                     "font.family": "DejaVu Sans"})
BINS = [(1, 1, "1"), (2, 2, "2"), (3, 3, "3"), (4, 5, "4–5"), (6, 10, "6–10"), (11, 10 ** 9, ">10")]


def mci(v):
    v = np.asarray(v, float)
    if len(v) == 0:
        return np.nan, 0.0
    return v.mean(), 1.96 * v.std(ddof=1) / np.sqrt(len(v)) if len(v) > 1 else 0.0


def settings(ns):
    return [(n, r) for n in ns for r in RHOS]


def tick(n, r):
    return f"N={n}\nρ={float(r):.0%}"


def fig_success_cost(data):
    fig, axes = plt.subplots(2, 2, figsize=(17 * CM, 10 * CM), sharey="row")
    w = 0.13
    for c, (suite, name, ns) in enumerate(SETS):
        ep = data[suite]
        S = settings(ns)
        for row, (k, ylab, sc) in enumerate([(0, "Episode success (%)", 100), (1, "Cost per robot (steps)", 1)]):
            ax = axes[row, c]
            for j, m in enumerate(METH):
                xs, ys, es = [], [], []
                for x, (n, r) in enumerate(S):
                    v = per_scenario(ep, n, r, m)
                    if v:
                        mu, e = mci([a[k] * sc for a in v.values()])
                        xs.append(x + (j - 2.5) * w), ys.append(mu), es.append(e)
                ax.bar(xs, ys, w * 0.9, yerr=es, color=COLOR[m], hatch=HATCH[m], edgecolor="#191919",
                       linewidth=0.4, error_kw=dict(lw=0.6, capsize=1.2), label=LABEL[m])
            ax.set_xticks(range(len(S)), [tick(*s) for s in S])
            ax.set_ylabel(ylab if c == 0 else "")
            ax.grid(axis="y", lw=0.3, color="#dddddd")
            ax.set_axisbelow(True)
            if row == 0:
                ax.set_title(name)
                ax.set_ylim(0, 105)
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=6, frameon=False, bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(FIG / "core_success_cost.pdf")


def fig_share(data):
    fig, axes = plt.subplots(1, 2, figsize=(17 * CM, 6 * CM), sharey=True)
    rng = np.random.default_rng(0)
    for c, (suite, name, ns) in enumerate(SETS):
        ax, ep = axes[c], data[suite]
        S = settings(ns)
        for j, m in enumerate(["M1", "LR", "GI", "LI"]):
            for x, (n, r) in enumerate(S):
                num, _ = paired(ep, n, r, m, "B1")
                den, _ = paired(ep, n, r, "free", "B1")
                if len(num) < 2 or len(num) != len(den):
                    continue
                share = num[:, 0].mean() / den[:, 0].mean()
                lo, hi = boot_ratio(num[:, 0], den[:, 0], rng)
                xx = x + (j - 1.5) * 0.16
                ax.errorbar(xx, share, yerr=[[share - lo], [hi - share]], fmt=MARK[m], color=COLOR[m], ms=4,
                            mec="#191919", mew=0.4, lw=0.7, capsize=1.5, label=LABEL[m] if x == 0 else None)
        thr = 0.5 if suite == "warehouse" else 0.25
        ax.axhline(thr, ls="--", lw=0.6, color="#666666")
        ax.text(-0.45, thr - 0.02, f"H2 threshold {thr}", ha="left", va="top", color="#666666")
        ax.axhline(1, lw=0.4, color="#bbbbbb")
        ax.set_xticks(range(len(S)), [tick(*s) for s in S])
        ax.set_title(name)
        ax.grid(axis="y", lw=0.3, color="#dddddd")
    axes[0].set_ylabel("Recovered share of success loss")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=4, frameon=False)
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    fig.savefig(FIG / "core_recovered_share.pdf")


def dbin(d):
    return next(lab for lo, hi, lab in BINS if lo <= d <= hi)


def fig_stalled(rows):
    fig, axes = plt.subplots(2, 4, figsize=(17 * CM, 9 * CM), sharex=True)
    k = 0
    for suite, name, ns in SETS:
        for n, r in settings(ns):
            ax = axes.flat[k]
            k += 1
            for m in ["B1", "M1", "LR", "GI", "LI"]:
                rr = [x for x in rows[suite] if x["n"] == n and x["rho"] == r and x["method"] == m]
                if not rr:
                    continue
                c = Counter(dbin(d["d_broken"]) for x in rr for d in x["stalled_detail"]
                            if d["cls"] == "reachable" and d["d_broken"] is not None)
                ax.plot(range(len(BINS)), [c[b[2]] / len(rr) for b in BINS], marker=MARK[m], color=COLOR[m],
                        ms=3.5, lw=1, mec="#191919", mew=0.3, label=LABEL[m])
            ax.set_title(f"{name} N={n} ρ={float(r):.0%}", fontsize=7)
            ax.set_xticks(range(len(BINS)), [b[2] for b in BINS])
            ax.grid(axis="y", lw=0.3, color="#dddddd")
    fig.supxlabel("BFS distance to nearest broken robot (cells)", fontsize=7)
    for ax in axes[:, 0]:
        ax.set_ylabel("Stalled robots per episode")
    h, l = axes.flat[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=5, frameon=False)
    fig.tight_layout(rect=(0, 0.02, 1, 0.93))
    fig.savefig(FIG / "core_stalled_distance.pdf")


def detect_stats(rr):
    tp = sum(x["detect"]["tp"] for x in rr)
    npos = sum(x["detect"]["npos"] for x in rr)
    rn = sum(x["detect"]["rnum"] for x in rr)
    rd = sum(x["detect"]["rden"] for x in rr)
    dl = [d for x in rr for d in x["detect"]["delay"]]
    return tp / npos if npos else np.nan, rn / rd if rd else np.nan, dl


def fig_detect(rows):
    fig = plt.figure(figsize=(17 * CM, 10 * CM))
    gs = fig.add_gridspec(2, 2)
    axes = [fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1]), fig.add_subplot(gs[1, :])]
    labels = []
    for suite, name, ns in SETS:
        for n, r in settings(ns):
            labels.append((suite, n, r, f"{name[0]}{n}\n{float(r):.0%}"))
    for j, m in enumerate(["GI", "LI"]):
        P, R, D, E, xs = [], [], [], [], []
        for x, (suite, n, r, _) in enumerate(labels):
            rr = [z for z in rows[suite] if z["n"] == n and z["rho"] == r and z["method"] == m and "detect" in z]
            if not rr:
                continue
            p, rc, dl = detect_stats(rr)
            mu, e = mci(dl)
            P.append(p), R.append(rc), D.append(mu), E.append(e), xs.append(x + (j - 0.5) * 0.25)
        kw = dict(color=COLOR[m], ms=4, mec="#191919", mew=0.4, ls="none", marker=MARK[m])
        axes[0].plot(xs, P, label=LABEL[m], **kw)
        axes[1].plot(xs, R, **kw)
        axes[2].errorbar(xs, D, yerr=E, lw=0.7, capsize=1.5, **kw)
    for ax, t in zip(axes, ["Precision (robot-steps from t0)", "Recall (robot-steps from t0)",
                            "Mean detection delay (steps, ±95% CI); undetected = remaining budget"]):
        ax.set_title(t)
        ax.set_xticks(range(len(labels)), [l[3] for l in labels])
        ax.grid(axis="y", lw=0.3, color="#dddddd")
    axes[0].set_ylim(0, 1.02), axes[1].set_ylim(0, 1.02), axes[2].set_ylim(bottom=0)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=2, frameon=False)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(FIG / "core_detection.pdf")


def main():
    FIG.mkdir(parents=True, exist_ok=True)
    data, rows = {}, {}
    for suite, _, ns in SETS:
        rows_, ep = collect(suite, ns)
        data[suite], rows[suite] = ep, [r for r in rows_ if r["rho"] != "0"]
    fig_success_cost(data)
    fig_share(data)
    fig_stalled(rows)
    fig_detect(rows)
    print("ok")


if __name__ == "__main__":
    main()
