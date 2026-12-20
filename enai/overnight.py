import json
import subprocess
import sys
import time
from datetime import datetime

from enai.replay import ROOT

LOG = ROOT / "results" / "overnight"
CORE = ROOT / "results" / "core"
GATE = LOG / "stage2_gate.json"
SETS = (("warehouse", ["128", "64"]), ("mazes", ["48", "32"]))


def py(name, *args):
    return name, [sys.executable, "-m", *args]


def stage1():
    yield py("feasibility_mazes", "enai.feasibility", "--suite", "mazes", "--agents", "32", "48")
    yield py("lacam_free_mazes", "enai.lacam_free", "--suite", "mazes", "--agents", "32", "48")
    for s in (0, 1, 2):
        for suite, agents in SETS:
            out = str(CORE / suite / "raw.jsonl")
            yield py(f"s1_{suite}_s{s}", "enai.pilot_run", "--suite", suite, "--agents", *agents, "--stream", str(s),
                     "--out", out)
            yield py(f"s1_{suite}_rho0_s{s}", "enai.pilot_run", "--suite", suite, "--agents", *agents, "--rhos", "0",
                     "--methods", "B1", "--stream", str(s), "--out", out)
        yield py(f"report_s1_s{s}", "enai.core_report")


def log(status, **kw):
    kw["time"] = datetime.now().isoformat(timespec="seconds")
    with open(status, "a") as f:
        f.write(json.dumps(kw) + "\n")


def run_steps(steps, status):
    for name, cmd in steps:
        t = time.perf_counter()
        with open(LOG / f"{name}.log", "a") as f:
            rc = subprocess.call(cmd, stdout=f, stderr=subprocess.STDOUT, cwd=ROOT)
        log(status, name=name, rc=rc, wall_s=round(time.perf_counter() - t, 1))


def main():
    LOG.mkdir(parents=True, exist_ok=True)
    for suite, _ in SETS:
        (CORE / suite).mkdir(parents=True, exist_ok=True)
    status = LOG / "status.jsonl"
    log(status, name="start")
    run_steps(stage1(), status)
    log(status, name="stage1_done")
    deadline = time.time() + 5 * 3600
    while not GATE.exists() and time.time() < deadline:
        time.sleep(60)
    if not GATE.exists():
        log(status, name="stage2_skipped", reason="no gate file")
        return
    gate = json.load(open(GATE))
    if not gate.get("ok"):
        log(status, name="stage2_skipped", reason=gate.get("reason"))
        return
    log(status, name="stage2_start")
    run_steps([(n, [sys.executable, "-m", *a]) for n, a in gate["steps"]], status)
    log(status, name="stage2_done")


if __name__ == "__main__":
    main()
