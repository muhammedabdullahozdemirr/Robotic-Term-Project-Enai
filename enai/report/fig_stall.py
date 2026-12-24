import argparse
import json
import os
from pathlib import Path

import matplotlib

matplotlib.use("pdf")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import PatchCollection
from matplotlib.patches import Rectangle

from enai.base.replay import ROOT, load_algo, load_scenario
from enai.report.methods import LABELS, trajectory

OUT = ROOT / "results" / "figures"


def counts(tr, broken):
    gl = tr["goals"]
    return [sum(p[i] == gl[i] for i in range(len(gl)) if i not in broken) for p in tr["positions"]]


def panel(ax, tr, k, broken, title, step):
    obst = tr["obstacles"]
    P, gl = tr["positions"][min(k, len(tr["positions"]) - 1)], tr["goals"]
    rows = np.where(obst.sum(1) < obst.shape[1])[0]
    cols = np.where(obst.sum(0) < obst.shape[0])[0]
    r0, r1, c0, c1 = rows[0] - 1, rows[-1] + 1, cols[0] - 1, cols[-1] + 1
    cells = [Rectangle((c - 0.5, r - 0.5), 1, 1) for r, c in zip(*np.nonzero(obst))
             if r0 <= r <= r1 and c0 <= c <= c1]
    ax.add_collection(PatchCollection(cells, facecolor="0.72", edgecolor="none"))
    ax.set_xlim(c0 - 0.5, c1 + 0.5)
    ax.set_ylim(r1 + 0.5, r0 - 0.5)
    ax.set_aspect("equal")
    healthy = [i for i in range(len(gl)) if i not in broken]
    at = [i for i in healthy if P[i] == gl[i]]
    off = [i for i in healthy if P[i] != gl[i]]
    xy = lambda ids: ([P[i][1] for i in ids], [P[i][0] for i in ids])
    ax.scatter(*xy(at), s=14, facecolors="white", edgecolors="0.35", linewidths=0.7, zorder=3, label="at goal")
    ax.scatter(*xy(off), s=16, c="black", marker="o", linewidths=0, zorder=4, label="not at goal")
    ax.scatter(*xy(broken), s=36, c="red", marker="x", linewidths=1.5, zorder=5, label="broken")
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_title(title, fontsize=9)
    ax.set_xlabel(f"step {step}", fontsize=8)
    return len(at)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--suite", default="warehouse")
    p.add_argument("--n", type=int, default=64)
    p.add_argument("--seed", type=int, default=14)
    p.add_argument("--rho", default="0.05")
    p.add_argument("--stream", type=int, default=0)
    p.add_argument("--methods", nargs="+", default=["B1", "M1"], choices=list(LABELS))
    p.add_argument("--k", type=int, default=None)
    p.add_argument("--out", default=str(OUT))
    a = p.parse_args()
    out = Path(a.out)
    algo = load_algo()
    sc = load_scenario(a.n, a.seed, a.suite)
    broken = sc["broken"][a.rho]
    trs = {m: trajectory(algo, sc, broken, m, a.stream) for m in a.methods}
    c = {m: counts(tr, broken) for m, tr in trs.items()}
    k = a.k if a.k is not None else min(30, max(len(v) for v in c.values()) - 1)
    obst = next(iter(trs.values()))["obstacles"]
    rows = np.where(obst.sum(1) < obst.shape[1])[0]
    cols = np.where(obst.sum(0) < obst.shape[0])[0]
    aspect = (rows[-1] - rows[0] + 3) / (cols[-1] - cols[0] + 3)
    w = 17 / 2.54
    plt.rcParams.update({"font.size": 8, "pdf.fonttype": 42})
    fig, axes = plt.subplots(1, len(a.methods), figsize=(w, w / len(a.methods) * aspect + 1.6 / 2.54))
    step = sc["t0"] + k
    got = {m: panel(ax, trs[m], k, set(broken), LABELS[m], step) for ax, m in zip(axes, a.methods)}
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=3, fontsize=7, frameon=False, bbox_to_anchor=(0.5, -0.01))
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    out.mkdir(parents=True, exist_ok=True)
    name = f"stall_{a.suite}_N{a.n}_seed{a.seed:03d}_rho{a.rho}_s{a.stream}_{'-'.join(a.methods)}_step{step}"
    fig.savefig(out / f"{name}.pdf")
    info = dict(suite=a.suite, n=a.n, seed=a.seed, rho=a.rho, stream=a.stream, t0=sc["t0"], step=step, k=k,
                healthy=a.n - len(broken), at_goal=got, counts=c, file=os.path.relpath(out / f"{name}.pdf", ROOT))
    (out / f"{name}.json").write_text(json.dumps(info))
    print(json.dumps(info))


if __name__ == "__main__":
    main()
