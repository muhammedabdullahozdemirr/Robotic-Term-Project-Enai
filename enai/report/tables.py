import csv
from collections import Counter, defaultdict

import matplotlib

matplotlib.use("pdf")
import matplotlib.pyplot as plt
import numpy as np

from enai.eval.recovery import boot_ratio, free_value
from enai.eval.aggregate import episodes, paired, per_scenario, reachable, streams_used
from enai.eval.records import load
from enai.base.replay import ROOT

CORE = ROOT / "results" / "episodes"
OUT = ROOT / "results" / "final"
RHOS = ("0.05", "0.1")
EXACT_MEDIAN = ("GI", "GIH", "GIN", "LR", "LRH", "LRN")
GROUPS = {"core": [("warehouse", "Warehouse", (64, 128), range(32)), ("mazes", "Mazes", (32, 48), range(32))],
          "unseen": [("warehouse_unseen", "Warehouse", (64, 128), range(32, 64)),
                     ("mazes_unseen", "Mazes", (32, 48), range(32, 64))]}
NAME = dict(free="no breakdown (same robots)", tfree="no breakdown (all robots)", B1="B1", M1="M1 static copy",
            GN="M1 no direction", HD="M1 hidden", LR="local-reported", GI="global-inferred", LI="local-inferred",
            LRH="local-reported + hidden", GIH="global-inferred + hidden", LRN="local-reported + no direction",
            GIN="global-inferred + no direction", GO="greedy from blocked map", CO="only cost-to-go changed",
            GY="only greedy changed", HC="broken robot history gets chosen action", X3="rule (iii) off",
            TB1="B1", TM1="M1 static copy", THD="M1 hidden")
COLOR = dict(free="#9c9c9c", tfree="#9c9c9c", B1="#257de0", TB1="#257de0", M1="#f47230", TM1="#f47230",
             GN="#7a5195", HD="#00b894", THD="#00b894", LR="#00b894", GI="#f2a600", LI="#ee7fac")
MARK = dict(free="X", tfree="X", B1="o", TB1="o", M1="s", TM1="s", GN="P", HD="^", THD="^", LR="^", GI="D", LI="v")
CM = 1 / 2.54
plt.rcParams.update({"font.size": 7, "axes.titlesize": 8, "axes.labelsize": 7, "legend.fontsize": 7,
                     "xtick.labelsize": 7, "ytick.labelsize": 7, "pdf.fonttype": 42,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.6,
                     "font.family": "DejaVu Sans"})


def mci(v):
    v = np.asarray(v, float)
    if len(v) == 0:
        return np.nan, np.nan, np.nan
    h = 1.96 * v.std(ddof=1) / np.sqrt(len(v)) if len(v) > 1 else np.nan
    return v.mean(), v.mean() - h, v.mean() + h


def bci(v, k=2000):
    v = np.asarray(v, float)
    if len(v) == 0:
        return np.nan, np.nan, np.nan
    if len(v) == 1:
        return v[0], np.nan, np.nan
    b = v[np.random.default_rng(0).integers(0, len(v), (k, len(v)))].mean(1)
    lo, hi = np.percentile(b, [2.5, 97.5])
    return v.mean(), lo, hi


def r3(x):
    return "" if x is None or (isinstance(x, float) and np.isnan(x)) else round(float(x), 3)


def write(name, header, rows):
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / f"{name}.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        for r in rows:
            w.writerow([r3(x) if isinstance(x, (float, np.floating)) else x for x in r])


def value(ep, n, rho, m, only=None):
    v = np.array(list(per_scenario(ep, n, rho, m, only=only).values())).reshape(-1, 2)
    st = [s for s in streams_used(ep, n, rho, m) if only is None or s in only]
    return len(v), len(st), bci(v[:, 0] * 100), mci(v[:, 1])


def diff(ep, n, rho, a, b, only=None):
    d, seeds = paired(ep, n, rho, a, b, only)
    return len(d), mci(d[:, 0] * 100), mci(d[:, 1])


def ratio(ep, n, rho, a, b, base, rng):
    d = {m: {seed: v for (n_, r_, m_, seed), v in ep.items() if (n_, r_, m_) == (n, rho, m)} for m in (a, b, base)}
    nu, de, used = [], [], set()
    for seed in sorted(set(d[a]) & set(d[b]) & set(d[base])):
        ss = sorted(set(d[a][seed]) & set(d[b][seed]) & set(d[base][seed]))
        if not ss:
            continue
        used |= set(ss)
        m = {k: np.mean([d[k][seed][s][0] for s in ss]) for k in (a, b, base)}
        nu.append(m[a] - m[base])
        de.append(m[b] - m[base])
    if not nu:
        return np.nan, np.nan, np.nan, 0, 0
    nu, de = np.array(nu), np.array(de)
    r = nu.mean() / de.mean() if abs(de.mean()) > 1e-9 else np.nan
    bb = boot_ratio(nu, de, np.random.default_rng(0))
    return (r, *(bb if bb is not None else (np.nan, np.nan)), len(nu), len(used))


def share(ep, n, rho, m, rng, free="free", base="B1"):
    return ratio(ep, n, rho, m, free, base, rng)


def detect(rows, n, rho, m, streams=None):
    v = [r for r in rows if r["n"] == n and r["rho"] == rho and r["method"] == m and "detect" in r
         and (streams is None or r["stream"] in streams)]
    if not v:
        return [np.nan] * 6
    tp, npos = sum(r["detect"]["tp"] for r in v), sum(r["detect"]["npos"] for r in v)
    rn, rd = sum(r["detect"]["rnum"] for r in v), sum(r["detect"]["rden"] for r in v)
    dl = [x for r in v for x in r["detect"]["delay"]]
    und = sum(r["detect"]["undetected"] for r in v)
    det = [x for r in v for x in sorted(r["detect"]["delay"])[:len(r["detect"]["delay"]) - r["detect"]["undetected"]]]
    med = (np.median(det) if det else np.nan) if m in EXACT_MEDIAN else np.nan
    fa = np.mean([r["detect"]["false_adds"] for r in v])
    return [tp / npos if npos else np.nan, rn / rd if rd else np.nan, np.mean(dl) if dl else np.nan, med,
            und / len(dl) if dl else np.nan, fa]


def pct(rho):
    return 0 if rho == "0" else round(float(rho) * 100)


def ticklab(title, n, rho):
    return f"{title[0]}{n}\n{pct(rho)}%"


def points(ax, xs, rows, key, methods, width=0.6):
    k = len(methods)
    for j, m in enumerate(methods):
        pts = [(x, r) for x, r in zip(xs, rows) if r.get(m) is not None]
        if not pts:
            continue
        off = (j - (k - 1) / 2) * width / k
        x = [p[0] + off for p in pts]
        y = [p[1][m][key][0] for p in pts]
        e = np.array([[p[1][m][key][0] - p[1][m][key][1], p[1][m][key][2] - p[1][m][key][0]] for p in pts]).T
        e = np.nan_to_num(e)
        ax.errorbar(x, y, yerr=e, ls="none", marker=MARK.get(m, "o"), ms=3.5, mew=0.4, mec="#191919", lw=0.7,
                    capsize=1.2, color=COLOR.get(m, "#555555"), label=NAME[m])


def grid(ax):
    ax.grid(axis="y", lw=0.3, color="#dddddd")
    ax.set_axisbelow(True)


def t1(rng):
    methods = ("free", "B1", "M1", "GN", "HD")
    rows, plot = [], {}
    for group, sets in GROUPS.items():
        plot[group] = []
        for suite, title, ns, seeds in sets:
            _, ep = episodes(suite, ("raw.jsonl", "ablations.jsonl"), ns, seeds)
            for n in ns:
                for rho in RHOS:
                    pr = {}
                    for m in methods:
                        k, s, sc, co = value(ep, n, rho, m)
                        if not k:
                            continue
                        sh = share(ep, n, rho, m, rng) if m in ("M1", "GN", "HD") else (np.nan,) * 3 + ("", "")
                        dk, dsc, dco = diff(ep, n, rho, m, "B1") if m != "B1" else (0, (np.nan,) * 3, (np.nan,) * 3)
                        rows.append([group, title, n, pct(rho), NAME[m], k, s, *sc, *co, *sh, *dsc, *dco])
                        pr[m] = dict(s=sc, c=co)
                    plot[group].append((ticklab(title, n, rho), pr))
    write("T1_main", ["scenario_set", "map", "N", "rho_pct", "method", "scenarios", "streams",
                      "success_pct", "success_lo", "success_hi", "cost", "cost_lo", "cost_hi",
                      "recovered_share", "share_lo", "share_hi", "share_scenarios", "share_streams", "success_minus_B1_pts", "smb_lo", "smb_hi",
                      "cost_minus_B1", "cmb_lo", "cmb_hi"], rows)
    fig, axes = plt.subplots(2, 2, figsize=(17 * CM, 11 * CM))
    for c, group in enumerate(("core", "unseen")):
        labs = [p[0] for p in plot[group]]
        xs = range(len(labs))
        for r, key in enumerate(("s", "c")):
            ax = axes[r, c]
            points(ax, xs, [p[1] for p in plot[group]], key, methods)
            ax.set_xticks(list(xs), labs)
            grid(ax)
        axes[0, c].set_title(f"{'Core' if group == 'core' else 'Unseen'} scenarios")
        axes[0, c].set_ylim(-3, 103)
    axes[0, 0].set_ylabel("Episode success (%)")
    axes[1, 0].set_ylabel("Cost per reachable robot (steps)")
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=5, frameon=False)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(OUT / "T1_main.pdf")
    plt.close(fig)


def t2():
    header = ["token_rule", "map", "N", "rho_pct", "method", "scenarios", "streams", "success_pct", "success_lo",
              "success_hi", "cost", "cost_lo", "cost_hi", "reference", "diff_success_pts", "ds_lo", "ds_hi",
              "diff_cost", "dc_lo", "dc_hi", "precision", "recall", "mean_delay", "median_delay",
              "never_detected_share", "false_adds_per_episode"]
    rows, plot = [], {}
    specs = [("static", ("raw.jsonl", "variants.jsonl"), ("M1", "LR", "GI", "LI"), "M1", None),
             ("hidden", ("raw.jsonl", "ablations.jsonl", "hidden_variants.jsonl"), ("HD", "LRH", "GIH"), "HD", {0}),
             ("no direction", ("raw.jsonl", "ablations.jsonl", "nodir_variants.jsonl"), ("GN", "LRN", "GIN"), "GN",
              {0})]
    for rule, files, methods, ref, only in specs:
        plot[rule] = []
        for suite, title, ns, seeds in GROUPS["core"]:
            raw, ep = episodes(suite, files, ns, seeds)
            for n in ns:
                for rho in RHOS + ("0",):
                    pr = {}
                    for m in methods:
                        if rho == "0" and m in ("M1", "HD", "GN", "LR", "LRH", "LRN"):
                            continue
                        o = None if rho == "0" else only
                        k, s, sc, co = value(ep, n, rho, m, o)
                        if not k:
                            continue
                        rf = "B1" if rho == "0" else ref
                        if m == rf:
                            dsc = dco = (np.nan,) * 3
                        else:
                            _, dsc, dco = diff(ep, n, rho, m, rf, o)
                        det = detect(raw, n, rho, m, o) if m not in ("M1", "HD", "GN") else [np.nan] * 6
                        rows.append([rule, title, n, pct(rho), NAME[m], k, s, *sc, *co, rf if m != rf else "",
                                     *dsc, *dco, *det])
                        pr[m] = dict(s=sc)
                    plot[rule].append((ticklab(title, n, rho), pr))
    write("T2_information", header, rows)
    fig, axes = plt.subplots(3, 1, figsize=(17 * CM, 15 * CM), sharex=True)
    for ax, (rule, _, methods, _, _) in zip(axes, specs):
        labs = [p[0] for p in plot[rule]]
        pts = [{("M1" if m in ("HD", "GN") else m[:2]): v for m, v in p[1].items()} for p in plot[rule]]
        points(ax, range(len(labs)), pts, "s", ("M1", "LR", "GI", "LI"))
        ax.set_title(f"Greedy token rule: {rule}" + ("" if rule == "static" else " (rho > 0: stream 0; rho = 0: all streams)"))
        ax.set_ylim(-3, 103)
        ax.set_ylabel("Success (%)")
        grid(ax)
        ax.set_xticks(range(len(labs)), labs)
    h, l = axes[0].get_legend_handles_labels()
    l = ["global-reported", "local-reported", "global-inferred", "local-inferred"][:len(l)]
    fig.legend(h, l, loc="upper center", ncol=4, frameon=False)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(OUT / "T2_information.pdf")
    plt.close(fig)


def t3():
    header = ["map", "N", "rho_pct", "method", "T", "scenarios", "streams", "success_pct", "success_lo",
              "success_hi", "cost", "cost_lo", "cost_hi", "reference", "diff_success_pts", "ds_lo", "ds_hi",
              "precision", "recall", "mean_delay", "median_delay",
              "never_detected_share", "false_adds_per_episode"]
    rows, plot = [], defaultdict(list)
    for suite, title, ns, seeds in GROUPS["core"]:
        for T, f in ((3, "tsweep_T3.jsonl"), (5, "variants.jsonl"), (8, "tsweep_T8.jsonl")):
            raw, ep = episodes(suite, ("raw.jsonl", f), ns, seeds)
            for n in ns:
                for rho in RHOS + ("0",):
                    for m in ("GI", "LI"):
                        k, s, sc, co = value(ep, n, rho, m, {0})
                        if not k:
                            continue
                        rf = "B1" if rho == "0" else "M1"
                        _, dsc, _ = diff(ep, n, rho, m, rf, {0})
                        det = detect(raw, n, rho, m, {0})
                        rows.append([title, n, pct(rho), NAME[m], T, k, s, *sc, *co, rf, *dsc, *det])
                        plot[(m, T)].append((ticklab(title, n, rho), sc, det))
    write("T3_T_sweep", header, rows)
    fig, axes = plt.subplots(2, 2, figsize=(17 * CM, 11 * CM))
    tcol = {3: "#257de0", 5: "#f47230", 8: "#00b894"}
    tmark = {3: "o", 5: "s", 8: "^"}
    for c, m in enumerate(("GI", "LI")):
        for T in (3, 5, 8):
            d = plot[(m, T)]
            if not d:
                continue
            xs = np.arange(len(d)) + (T - 5) * 0.06
            y = [p[1][0] for p in d]
            e = np.nan_to_num(np.array([[p[1][0] - p[1][1], p[1][2] - p[1][0]] for p in d]).T)
            kw = dict(color=tcol[T], marker=tmark[T], ms=3.5, mec="#191919", mew=0.4, ls="none", label=f"T = {T}")
            axes[0, c].errorbar(xs, y, yerr=e, lw=0.7, capsize=1.2, **kw)
            z = [not p[0].endswith(" 0%") and not p[0].endswith("\n0%") for p in d]
            axes[1, c].plot(xs, [p[2][0] if k else np.nan for p, k in zip(d, z)], **kw)
            axes[1, c].plot(xs, [p[2][1] if k else np.nan for p, k in zip(d, z)], color=tcol[T], marker=tmark[T], ms=3.5, mec=tcol[T],
                            mfc="white", mew=0.8, ls="none")
            labs = [p[0] for p in d]
        for r in range(2):
            axes[r, c].set_xticks(range(len(labs)), labs, fontsize=5.5)
            grid(axes[r, c])
        axes[0, c].set_title(NAME[m] + " (stream 0)")
        axes[0, c].set_ylim(-3, 103)
        axes[1, c].set_ylim(0, 1.03)
    axes[0, 0].set_ylabel("Success (%)")
    axes[1, 0].set_ylabel("Precision (filled) / recall (open)\nrho > 0 only")
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=3, frameon=False)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(OUT / "T3_T_sweep.pdf")
    plt.close(fig)


def t4():
    modes = ("GO", "GN", "CO", "GY", "HD", "HC", "X3")
    header = ["map", "N", "rho_pct", "ablation", "scenarios", "streams", "diff_success_pts_vs_M1", "ds_lo", "ds_hi",
              "diff_cost_vs_M1", "dc_lo", "dc_hi"]
    rows, plot = [], defaultdict(list)
    for suite, title, ns, seeds in GROUPS["core"]:
        _, ep = episodes(suite, ("raw.jsonl", "ablations.jsonl"), ns, seeds)
        for n in ns:
            for rho in RHOS:
                for m in modes:
                    k, dsc, dco = diff(ep, n, rho, m, "M1")
                    if not k:
                        continue
                    st = len(streams_used(ep, n, rho, m))
                    rows.append([title, n, pct(rho), NAME[m], k, st, *dsc, *dco])
                    plot[m].append((ticklab(title, n, rho), dsc))
    write("T4_ablations", header, rows)
    fig, axes = plt.subplots(len(modes), 1, figsize=(17 * CM, 20 * CM), sharex=True)
    for ax, m in zip(axes, modes):
        d = plot[m]
        y = [p[1][0] for p in d]
        e = np.nan_to_num(np.array([[p[1][0] - p[1][1], p[1][2] - p[1][0]] for p in d]).T)
        ax.axhline(0, color="#191919", lw=0.5)
        ax.errorbar(range(len(d)), y, yerr=e, ls="none", marker="o", ms=3.5, color="#f47230", mec="#191919",
                    mew=0.4, lw=0.7, capsize=1.2)
        ax.set_title(NAME[m], loc="left")
        ax.set_ylim(-75, 60)
        grid(ax)
        ax.set_xticks(range(len(d)), [p[0] for p in d])
    axes[len(modes) // 2].set_ylabel("Success difference to M1 (points, ±95% CI)")
    fig.tight_layout()
    fig.savefig(OUT / "T4_ablations.pdf")
    plt.close(fig)


def t5():
    header = ["map", "N", "rho_pct", "method", "scenarios", "streams", "success_pct", "success_lo", "success_hi",
              "cost", "cost_lo", "cost_hi", "diff_success_vs_TB1_pts", "ds_lo", "ds_hi", "diff_cost_vs_TB1", "dc_lo",
              "dc_hi"]
    rows, plot = [], []
    for suite, title, ns, seeds in GROUPS["core"]:
        _, ep = episodes(suite, ("raw.jsonl", "temporary.jsonl"), ns, seeds, temp=True)
        for n in ns:
            for rho in RHOS:
                pr = {}
                for m in ("tfree", "TB1", "TM1", "THD"):
                    k, s, sc, co = value(ep, n, rho, m)
                    if not k:
                        continue
                    dd = diff(ep, n, rho, m, "TB1")[1:] if m != "TB1" else ((np.nan,) * 3, (np.nan,) * 3)
                    rows.append([title, n, pct(rho), NAME[m], k, s, *sc, *co, *dd[0], *dd[1]])
                    pr[m] = dict(s=sc, c=co)
                plot.append((ticklab(title, n, rho), pr))
    write("T5_temporary", header, rows)
    fig, axes = plt.subplots(1, 2, figsize=(17 * CM, 6.5 * CM))
    for ax, key, yl in zip(axes, ("s", "c"), ("Success, all robots (%)", "Cost per robot (steps)")):
        points(ax, range(len(plot)), [p[1] for p in plot], key, ("tfree", "TB1", "TM1", "THD"))
        ax.set_xticks(range(len(plot)), [p[0] for p in plot])
        ax.set_ylabel(yl)
        grid(ax)
    axes[0].set_ylim(-3, 103)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=4, frameon=False)
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    fig.savefig(OUT / "T5_temporary.pdf")
    plt.close(fig)


def t6(rng):
    header = ["set", "model", "N", "rho_pct", "method", "scenarios", "streams", "success_pct", "success_lo",
              "success_hi", "cost", "cost_lo", "cost_hi", "recovered_share", "share_lo", "share_hi",
              "share_scenarios", "share_streams", "diff_success_vs_B1_pts", "ds_lo", "ds_hi"]
    rows, plot = [], []
    for suite, title, model, ns in (("random", "Random", "6M", (32, 64)), ("warehouse_2m", "Warehouse", "2M", (128,))):
        _, ep = episodes(suite, ("raw.jsonl", "ablations.jsonl"), ns, range(32))
        for n in ns:
            for rho in RHOS:
                pr = {}
                for m in ("free", "B1", "M1", "HD"):
                    k, s, sc, co = value(ep, n, rho, m)
                    if not k:
                        continue
                    sh = share(ep, n, rho, m, rng) if m in ("M1", "HD") else (np.nan,) * 3 + ("", "")
                    ds = diff(ep, n, rho, m, "B1")[1] if m != "B1" else (np.nan,) * 3
                    rows.append([title, model, n, pct(rho), NAME[m], k, s, *sc, *co, *sh, *ds])
                    pr[m] = dict(s=sc, c=co)
                plot.append((f"{title[0]}{n} {model}\n{pct(rho)}%", pr))
    write("T6_random_2m", header, rows)
    fig, axes = plt.subplots(1, 2, figsize=(17 * CM, 6.5 * CM))
    for ax, key, yl in zip(axes, ("s", "c"), ("Episode success (%)", "Cost per reachable robot (steps)")):
        points(ax, range(len(plot)), [p[1] for p in plot], key, ("free", "B1", "M1", "HD"))
        ax.set_xticks(range(len(plot)), [p[0] for p in plot])
        ax.set_ylabel(yl)
        grid(ax)
    axes[0].set_ylim(-3, 103)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=4, frameon=False)
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    fig.savefig(OUT / "T6_random_2m.pdf")
    plt.close(fig)


BINS = [(1, 1, "1"), (2, 2, "2"), (3, 3, "3"), (4, 5, "4-5"), (6, 10, "6-10"), (11, 10 ** 9, ">10")]


def dbin(d):
    if d is None or d < 0:
        return "none"
    return next(b[2] for b in BINS if b[0] <= d <= b[1])


def t7():
    header = ["map", "N", "rho_pct", "method", "episodes", "streams", "failed_episodes",
              "failed_and_no_breakdown_also_fails", "not_at_goal_per_failed", "stalled_per_failed",
              "stalled_all_episodes", *[f"stalled_d_{b[2]}" for b in BINS], "stalled_d_none", "share_d_le_2",
              "certified_scenarios", "lacam_gap", "lacam_gap_lo", "lacam_gap_hi", "success_only_episodes",
              "lacam_gap_success_only"]
    rows, plot = [], []
    for suite, title, ns, seeds in GROUPS["core"]:
        all_rows = [r for f in ("raw.jsonl", "ablations.jsonl") for r in load(CORE / suite / f)]
        lac = {(r["n"], r["seed"], r["rho"]): r.get("lacam_cost") for r in all_rows if r["method"] == "B1"}
        R = reachable(suite, ns, seeds)
        zero = {(r["n"], r["seed"], r["stream"]): r for r in all_rows if r["rho"] == "0" and r["method"] == "B1"}
        for n in ns:
            z = [r for (n_, _, _), r in sorted(zero.items()) if n_ == n]
            if z:
                zf = [r for r in z if not r["reach_all"]]
                zs = [sum(r["stalled"].values()) for r in z]
                rows.append([title, n, 0, NAME["B1"], len(z), len({r["stream"] for r in z}), len(zf), "",
                             np.mean([sum(1 for c in r["cost"].values() if c >= r["budget"]) for r in zf])
                             if zf else 0.0, np.mean([sum(r["stalled"].values()) for r in zf]) if zf else 0.0,
                             sum(zs), *[0] * len(BINS), sum(zs), "", "", "", "", "", "", ""])
            for rho in RHOS:
                for m in ("B1", "M1", "GN", "HD"):
                    eps = [r for r in all_rows if r["n"] == n and r["rho"] == rho and r["method"] == m]
                    if not eps:
                        continue
                    fail = [r for r in eps if not r["reach_all"]]
                    both = 0
                    for r in fail:
                        z, key = zero.get((n, r["seed"], r["stream"])), f"{n}/{r['seed']}/{rho}"
                        if z is not None and key in R and free_value(z, R[key])[0] == 0:
                            both += 1
                    notg = [sum(1 for i in R[f"{n}/{r['seed']}/{rho}"] if r["cost"][str(i)] >= r["budget"])
                            for r in fail]
                    st = [[d for d in r["stalled_detail"] if d["cls"] == "reachable"] for r in eps]
                    stf = [len(s) for r, s in zip(eps, st) if not r["reach_all"]]
                    c = Counter(dbin(d.get("d_broken")) for s in st for d in s)
                    tot = sum(c.values())
                    near = (c["1"] + c["2"]) / tot if tot else np.nan
                    by = defaultdict(list)
                    ok = []
                    for r in eps:
                        lc = lac.get((n, r["seed"], rho))
                        if lc is None:
                            continue
                        by[r["seed"]].append(r["healthy_cost"] - lc)
                        if r["reach_all"]:
                            ok.append(r["healthy_cost"] - lc)
                    g = mci([np.mean(v) for v in by.values()])
                    rows.append([title, n, pct(rho), NAME[m], len(eps), len({r["stream"] for r in eps}), len(fail),
                                 both, np.mean(notg) if fail else 0.0, np.mean(stf) if fail else 0.0, tot,
                                 *[c[b[2]] for b in BINS], c["none"], near, len(by), *g, len(ok),
                                 np.mean(ok) if ok else np.nan])
                    plot.append((title, n, rho, m, c, tot, g))
    write("T7_rq2", header, rows)
    fig, axes = plt.subplots(1, 2, figsize=(17 * CM, 9 * CM), gridspec_kw=dict(width_ratios=[1.4, 1]))
    labs, x = [], 0
    shades = ["#1a4f8f", "#257de0", "#6fa8ec", "#a9c9f2", "#d5e4f8", "#eeeeee", "#ffffff"]
    keys = [b[2] for b in BINS] + ["none"]
    for title, n, rho, m, c, tot, g in plot:
        if m not in ("B1", "M1", "HD"):
            continue
        bottom = 0
        for k, col in zip(keys, shades):
            h = c[k] / 96 if c else 0
            axes[0].bar(x, h, bottom=bottom, color=col, edgecolor="#191919", lw=0.3,
                        label=f"d = {k}" if x == 0 else None)
            bottom += h
        labs.append(m)
        if m == "HD":
            axes[0].text(x - 1, -0.1, f"{title[0]}{n}\n{pct(rho)}%", transform=axes[0].get_xaxis_transform(),
                         ha="center", va="top", fontsize=6.5)
        x += 1
    axes[0].set_xticks(range(len(labs)), labs, fontsize=5, rotation=90)
    axes[0].set_ylabel("Stalled robots per episode")
    axes[0].set_title("Distance of stalled robots to nearest broken robot")
    axes[0].legend(ncol=2, frameon=False, fontsize=6)
    grid(axes[0])
    gl = [(f"{t[0]}{n} {pct(r)}%", m, g) for t, n, r, m, c, tot, g in plot if m in ("B1", "M1", "HD")]
    for j, m in enumerate(("B1", "M1", "HD")):
        d = [p for p in gl if p[1] == m]
        y = [p[2][0] for p in d]
        e = np.nan_to_num(np.array([[p[2][0] - p[2][1], p[2][2] - p[2][0]] for p in d]).T)
        axes[1].errorbar(np.arange(len(d)) + (j - 1) * 0.2, y, yerr=e, ls="none", marker=MARK[m], ms=3.5,
                         color=COLOR[m], mec="#191919", mew=0.4, lw=0.7, capsize=1.2, label=NAME[m])
    axes[1].set_xticks(range(len(d)), [p[0] for p in d], rotation=90)
    axes[1].set_ylabel("Cost gap to LaCAM (steps)")
    axes[1].set_title("Certified instances")
    axes[1].legend(frameon=False, fontsize=6)
    grid(axes[1])
    fig.tight_layout()
    fig.savefig(OUT / "T7_rq2.pdf")
    plt.close(fig)


def t8(rng):
    header = ["hypothesis", "criterion", "threshold", "scenario_set", "map", "N", "rho_pct", "measured", "ci_lo",
              "ci_hi", "result"]
    rows = []
    for group, sets in GROUPS.items():
        for suite, title, ns, seeds in sets:
            files = ("raw.jsonl", "ablations.jsonl") + (("variants.jsonl", "hidden_variants.jsonl", "nodir_variants.jsonl")
                                                        if group == "core" else ())
            _, ep = episodes(suite, files, ns, seeds)
            _, ept = (episodes(suite, ("raw.jsonl", "temporary.jsonl"), ns, seeds, temp=True) if group == "core"
                      else (None, None))
            half = 0.5 if title == "Warehouse" else 0.25
            for n in ns:
                k, d, _ = diff(ep, n, "0.05", "free", "B1")
                ok = k and d[0] >= 20 and d[1] > 0
                rows.append(["H1", "B1 loss at 5% (free - B1, points)", ">= 20 and CI > 0", group, title, n, 5, *d,
                             "supported" if ok else ("not measured" if not k else "not supported")])
                for rho in RHOS:
                    sh = share(ep, n, rho, "M1", rng)
                    _, dd, dc = diff(ep, n, rho, "M1", "B1")
                    ok = sh[0] >= half and dd[1] > 0 and dc[0] < 0
                    rows.append(["H2", "recovered share of M1 static; M1 - B1 CI > 0; cost lower", f">= {half}",
                                 group, title, n, pct(rho), *sh[:3], "supported" if ok else "not supported"])
                    if group == "core":
                        kept = ratio(ep, n, rho, "LR", "M1", "B1", rng)
                        rows.append(["H3a", "(LR - B1) / (M1 - B1)", ">= 0.5", group, title, n, pct(rho), *kept[:3],
                                     "supported" if kept[0] >= 0.5 else "not supported"])
                        _, t, _ = diff(ept, n, rho, "TM1", "TB1")
                        rows.append(["H4", "TM1 - TB1 (points, temporary d=20)", ">= -5", group, title, n, pct(rho),
                                     *t, "supported" if t[0] >= -5 else "not supported"])
                    else:
                        rows.append(["H3a", "(LR - B1) / (M1 - B1)", ">= 0.5", group, title, n, pct(rho), "", "", "",
                                     "not measured"])
                        rows.append(["H4", "TM1 - TB1 (points, temporary d=20)", ">= -5", group, title, n, pct(rho),
                                     "", "", "", "not measured"])
                for m in ("GI", "LI") + (("GIH", "GIN") if group == "core" else ()):
                    k, g, _ = diff(ep, n, "0", m, "B1")
                    rows.append(["H3b", f"{m} - B1 at rho=0 (points)", ">= -5", group, title, n, 0,
                                 *(g if k else ("", "", "")),
                                 ("supported" if g[0] >= -5 else "not supported") if k else "not measured"])
    write("T8_hypotheses", header, rows)
    fig, axes = plt.subplots(1, 5, figsize=(17 * CM, 7.5 * CM), gridspec_kw=dict(width_ratios=[4, 8, 8, 16, 8]))
    spec = [("H1", "free - B1 (pts)", 20), ("H2", "recovered share", None), ("H3a", "kept share", 0.5),
            ("H3b", "inferred - B1 at rho=0 (pts)", -5), ("H4", "TM1 - TB1 (pts)", -5)]
    for ax, (h, yl, thr) in zip(axes, spec):
        d = [r for r in rows if r[0] == h and r[3] == "core" and r[7] != ""]
        for j, r in enumerate(d):
            ok = r[10] == "supported"
            lo = r[8] if r[8] != "" else r[7]
            hi = r[9] if r[9] != "" else r[7]
            ax.errorbar(j, r[7], yerr=np.nan_to_num([[r[7] - lo], [hi - r[7]]]), marker="o" if ok else "x",
                        ms=3.5, color="#00b894" if ok else "#e0457b", lw=0.7, capsize=1.2, ls="none")
            if h == "H2":
                ax.plot([j - 0.3, j + 0.3], [0.5 if r[4] == "Warehouse" else 0.25] * 2, color="#191919", lw=0.6)
        if thr is not None:
            ax.axhline(thr, color="#191919", lw=0.6, ls="--")
        ax.set_title(h)
        ax.set_ylabel(yl)
        ax.set_xticks(range(len(d)), [f"{r[4][0]}{r[5]} " + (r[1].split()[0] if h == "H3b" else f"{r[6]}%") for r in d], rotation=90, fontsize=6)
        grid(ax)
    fig.suptitle("Core scenarios; circle = supported, cross = not supported; dashed / short line = threshold",
                 fontsize=7)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig.savefig(OUT / "T8_hypotheses.pdf")
    plt.close(fig)


def t9():
    rows = load(CORE / "timing.jsonl")
    order = ("B1", "M1", "GN", "HD", "LR", "GI", "LI")
    label = dict(B1="B1", M1="global-reported, static", GN="global-reported, no direction",
                 HD="global-reported, hidden", LR="local-reported", GI="global-inferred", LI="local-inferred")
    out, plot = [], []
    for m in order:
        v = [r["step_s"] for r in rows if r["method"] == m]
        if not v:
            out.append([label[m], 0, "", "", "", "", "not measured yet"])
            continue
        s = mci(v)
        b1 = [r["step_s"] for r in rows if r["method"] == "B1"]
        out.append([label[m], len(v), *[x * 1000 for x in s], s[0] / np.mean(b1) if b1 else "", rows[0]["device"]])
        plot.append((label[m], s))
    write("T9_timing", ["method", "episodes", "ms_per_step", "ms_lo", "ms_hi", "ratio_to_B1", "device"], out)
    fig, ax = plt.subplots(figsize=(17 * CM, 6 * CM))
    if plot:
        y = [p[1][0] * 1000 for p in plot]
        e = np.nan_to_num(np.array([[(p[1][0] - p[1][1]) * 1000, (p[1][2] - p[1][0]) * 1000] for p in plot]).T)
        ax.barh(range(len(plot)), y, xerr=e, color="#257de0", edgecolor="#191919", lw=0.4, capsize=1.5)
        ax.set_yticks(range(len(plot)), [p[0] for p in plot])
        ax.invert_yaxis()
    ax.set_xlabel("Wall time per step (ms), Warehouse N=128, rho=10%, 6M on MPS")
    ax.grid(axis="x", lw=0.3, color="#dddddd")
    fig.tight_layout()
    fig.savefig(OUT / "T9_timing.pdf")
    plt.close(fig)


def t10():
    methods = ("B1", "M1", "GN", "HD")
    header = ["scenario_set", "map", "N", "rho_pct", "method", "scenarios", "streams",
              "reached_healthy_pct", "rh_lo", "rh_hi", "reached_reachable_pct", "rr_lo", "rr_hi",
              "certified_scenarios", "strict_success_cert_pct", "ss_lo", "ss_hi",
              "episode_success_cert_pct", "es_lo", "es_hi"]
    rows, plot = [], {g: [] for g in GROUPS}
    for group, sets in GROUPS.items():
        for suite, title, ns, seeds in sets:
            all_rows = [r for f in ("raw.jsonl", "ablations.jsonl") for r in load(CORE / suite / f) if "error" not in r]
            for n in ns:
                for rho in RHOS:
                    pr = {}
                    for m in methods:
                        by = defaultdict(list)
                        for r in all_rows:
                            if r["n"] == n and r["rho"] == rho and r["method"] == m and r["seed"] in seeds:
                                by[r["seed"]].append(r)
                        if not by:
                            continue
                        v = {}
                        for seed, rs in by.items():
                            nr = rs[0]["n_class"]["reachable"]
                            nh = nr + rs[0]["n_class"]["goal_occupied"] + rs[0]["n_class"]["disconnected"]
                            v[seed] = (np.mean([r["reach_frac"] * nr / nh for r in rs]),
                                       np.mean([r["reach_frac"] for r in rs]),
                                       rs[0]["certified"],
                                       np.mean([float(r["strict_all"]) for r in rs]),
                                       np.mean([float(r["reach_all"]) for r in rs]))
                        cert = [x for x in v.values() if x[2]]
                        rh, rr = bci([x[0] * 100 for x in v.values()]), bci([x[1] * 100 for x in v.values()])
                        ss = bci([x[3] * 100 for x in cert])
                        rows.append([group, title, n, pct(rho), NAME[m], len(v), len({r["stream"] for rs in by.values()
                                                                                       for r in rs}),
                                     *rh, *rr, len(cert), *ss, *bci([x[4] * 100 for x in cert])])
                        pr[m] = dict(h=rh, s=ss)
                    plot[group].append((ticklab(title, n, rho), pr))
    write("T10_reached_strict", header, rows)
    fig, axes = plt.subplots(2, 2, figsize=(17 * CM, 11 * CM))
    for c, group in enumerate(("core", "unseen")):
        labs = [q[0] for q in plot[group]]
        xs = range(len(labs))
        for r, key in enumerate(("h", "s")):
            ax = axes[r, c]
            points(ax, xs, [q[1] for q in plot[group]], key, methods)
            ax.set_xticks(list(xs), labs)
            grid(ax)
        axes[0, c].set_title(f"{'Core' if group == 'core' else 'Unseen'} scenarios")
        axes[1, c].set_ylim(-3, 103)
    axes[0, 0].set_ylabel("Healthy robots at goal (%)")
    axes[1, 0].set_ylabel("Strict success, certified (%)")
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=4, frameon=False)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(OUT / "T10_reached_strict.pdf")
    plt.close(fig)


def main():
    rng = np.random.default_rng(0)
    OUT.mkdir(parents=True, exist_ok=True)
    for f in (lambda: t1(rng), t2, t3, t4, t5, lambda: t6(rng), t7, lambda: t8(rng), t9, t10):
        f()
    print(sorted(p.name for p in OUT.iterdir()))


if __name__ == "__main__":
    main()
