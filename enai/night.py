import json
import subprocess
import sys
import time

from enai.replay import ROOT, out_dir

LOG = ROOT / "results" / "night"


def run(name, *args):
    return (name, [sys.executable, "-m", *args])


def feas(suite, agents):
    if (out_dir(suite) / "feasibility.jsonl").exists():
        return None
    return run(f"feasibility_{suite}", "enai.feasibility", "--suite", suite, "--agents", *agents)


def rho0(suite, agents, stream):
    return run(f"rho0_{suite}_s{stream}", "enai.pilot_run", "--suite", suite, "--agents", *agents, "--rhos", "0",
               "--methods", "B1", "--stream", str(stream), "--out", str(out_dir(suite) / "raw_rho0.jsonl"))


def pair(suite, agents, stream):
    return run(f"run_{suite}_{'_'.join(agents)}_s{stream}", "enai.pilot_run", "--suite", suite, "--agents", *agents,
               "--stream", str(stream))


def steps():
    yield from (rho0("mazes", ["32", "48"], s) for s in (0, 1, 2))
    yield run("lacam_free_warehouse", "enai.lacam_free", "--suite", "warehouse", "--agents", "64", "128")
    yield run("lacam_free_mazes", "enai.lacam_free", "--suite", "mazes", "--agents", "32", "48")
    yield from (pair("warehouse", ["128"], s) for s in (1, 2))
    yield from (pair("mazes", ["48", "32"], s) for s in (1, 2))
    yield from (pair("warehouse", ["64"], s) for s in (1, 2))
    yield run("scenarios_random", "enai.pilot_scenarios", "--suite", "random", "--agents", "32", "64")
    yield lambda: feas("random", ["32", "64"])
    yield pair("random", ["64", "32"], 0)
    yield run("scenarios_2m", "enai.pilot_scenarios", "--suite", "warehouse_2m", "--agents", "128")
    yield lambda: feas("warehouse_2m", ["128"])
    yield pair("warehouse_2m", ["128"], 0)
    yield rho0("random", ["32", "64"], 0)
    yield rho0("warehouse_2m", ["128"], 0)
    yield from (rho0("warehouse", ["64", "128"], s) for s in (1, 2))
    yield run("report", "enai.night_report")


def main():
    LOG.mkdir(parents=True, exist_ok=True)
    status = LOG / "status.jsonl"
    t_all = time.perf_counter()
    for step in steps():
        if callable(step):
            step = step()
            if step is None:
                continue
        name, cmd = step
        t = time.perf_counter()
        with open(LOG / f"{name}.log", "a") as f:
            code = subprocess.call(cmd, stdout=f, stderr=subprocess.STDOUT, cwd=ROOT)
        row = dict(step=name, code=code, wall_s=round(time.perf_counter() - t), end=time.strftime("%H:%M:%S"))
        with open(status, "a") as f:
            f.write(json.dumps(row) + "\n")
        print(json.dumps(row), flush=True)
    print(f"TOTAL {time.perf_counter() - t_all:.0f}s", flush=True)


if __name__ == "__main__":
    main()
