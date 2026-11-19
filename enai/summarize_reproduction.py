import json
import math
from collections import defaultdict
from pathlib import Path

from enai.upstream import ROOT

RAW = ROOT / "results" / "reproduction" / "raw"
OUT = ROOT / "results" / "reproduction.md"

TABLE1 = {"01-random": ("Random", 97.6), "02-mazes": ("Mazes", 74.6), "03-warehouse": ("Warehouse", 94.1),
          "05-puzzles": ("Puzzles", 94.0)}
TABLE6 = {
    ("85M", 2): (1.00, 0.00, 11.37, 1.27), ("6M", 2): (1.00, 0.00, 12.69, 2.28), ("2M", 2): (0.99, 0.02, 16.73, 5.42),
    ("85M", 3): (0.99, 0.01, 27.92, 6.59), ("6M", 3): (0.99, 0.02, 36.23, 9.73), ("2M", 3): (0.96, 0.03, 51.07, 14.00),
    ("85M", 4): (0.99, 0.02, 66.30, 12.52), ("6M", 4): (0.91, 0.04, 101.35, 21.01), ("2M", 4): (0.89, 0.05, 122.19, 24.64),
}


def ci(xs):
    n = len(xs)
    m = sum(xs) / n
    sd = math.sqrt(sum((x - m) ** 2 for x in xs) / (n - 1)) if n > 1 else 0.0
    return m, 1.96 * sd / math.sqrt(n)


def load(folder, model):
    path = RAW / folder / f"MAPF-GPT-{model}.json"
    return json.load(open(path)) if path.exists() else None


def main():
    runs = [json.loads(l) for l in open(RAW / "runs.jsonl")]
    latest = {(r["set"], r["model"]): r for r in runs}
    lines = ["# Reproduction check", "",
             "Released MAPF-GPT weights, official `eval_configs`, unchanged upstream code (`d630744`).",
             "Success = all agents at their goals within 128 steps (CSR). 95% CI = mean ± 1.96·sd/√n.", ""]

    lines += ["## Table 1 (MAPF-GPT-6M)", "",
              "| set | subset | episodes | ours (%) | paper (%) | diff | wall time |", "|---|---|---|---|---|---|---|"]
    for folder, (label, paper) in TABLE1.items():
        res = load(folder, "6M")
        if not res:
            continue
        r = latest[(folder, "6M")]
        m, h = ci([x["metrics"]["CSR"] for x in res])
        sub = f"first {r['subset_n']} {'maps' if r['subset_key'] == 'map_name' else 'seeds'}" if r["subset_key"] else "full"
        sub += f", agents {r['agents']}"
        lines.append(f"| {label} | {sub} | {len(res)} | {100*m:.1f} ± {100*h:.1f} | {paper} | {100*m-paper:+.1f} | "
                     f"{r['wall_s']/60:.0f} min |")

    lines += ["", "### Success by number of agents (6M)", "", "| set | agents | episodes | ours (%) |", "|---|---|---|---|"]
    for folder, (label, _) in TABLE1.items():
        res = load(folder, "6M")
        if not res:
            continue
        by = defaultdict(list)
        for x in res:
            by[x["env_grid_search"]["num_agents"]].append(x["metrics"]["CSR"])
        for n in sorted(by):
            m, h = ci(by[n])
            lines.append(f"| {label} | {n} | {len(by[n])} | {100*m:.1f} ± {100*h:.1f} |")

    lines += ["", "## Table 6 (Puzzles, full set)", "",
              "SoC is averaged over all episodes, including failed ones.", "",
              "| agents | model | episodes | success ours | success paper | SoC ours | SoC paper | wall time |",
              "|---|---|---|---|---|---|---|---|"]
    for n in (2, 3, 4):
        for model in ("85M", "6M", "2M"):
            res = load("05-puzzles", model)
            if not res:
                continue
            sel = [x["metrics"] for x in res if x["env_grid_search"]["num_agents"] == n]
            sm, sh = ci([x["CSR"] for x in sel])
            cm, chh = ci([x["SoC"] for x in sel])
            ps, psh, pc, pch = TABLE6[(model, n)]
            wall = latest[("05-puzzles", model)]["wall_s"] / 60
            lines.append(f"| {n} | {model} | {len(sel)} | {sm:.2f} ± {sh:.2f} | {ps:.2f} ± {psh:.2f} | "
                         f"{cm:.2f} ± {chh:.2f} | {pc:.2f} ± {pch:.2f} | {wall:.0f} min (all agents) |")

    r0 = runs[-1]
    total = sum(r["wall_s"] for r in latest.values()) / 3600
    lines += ["", "## Setup", "",
              f"- Device: Apple M4 ({r0['machine']}), 16 GB, `{r0['device']}`, torch {r0['torch']}.",
              f"- Backend: `balanced_dask`, {r0['num_process']} processes. Total wall time: {total:.1f} h.",
              "- pogema `2ed519e`, pogema-toolbox `8556e1f` (see `docs/SETUP.md`).",
              "- Actions are sampled; the MPS random generator differs from CUDA, so exact numbers are not expected to match.",
              "- Raw per-episode results: `results/reproduction/raw/`."]
    lines += ["", "## Notes", "",
              "- Random and Puzzles match the paper within the CI.",
              "- Warehouse is 17.5 points lower. The drop is at 160 and 192 agents; up to 128 agents we get 98.4%. "
              "The paper's Figure 3 also shows MAPF-GPT falling behind SCRIMP above 128 agents, so Table 1 may use "
              "a different agent range or checkpoint. Not resolved.",
              "- Mazes is 12.4 points higher. Table 1 is an ablation table and its 6M column may not be the released "
              "checkpoint. Not resolved.",
              "- Table 6 success rates are 0 to 7 points lower and SoC is higher for 3 and 4 agents, mostly for 85M. "
              "Our SoC includes failed episodes; the paper's averaging rule is not stated."]
    OUT.write_text("\n".join(lines) + "\n")
    print(OUT.read_text())


if __name__ == "__main__":
    main()
