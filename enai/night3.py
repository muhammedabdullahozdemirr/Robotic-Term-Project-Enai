import json
import sys
import time

import enai.overnight as ov
from enai.overnight import CORE, SETS, log, py
from enai.replay import ROOT

LOG = ROOT / "results" / "overnight3"
WAIT_H = 8


def step1():
    for s in (1, 2):
        for suite, agents in SETS:
            yield py(f"s1_{suite}_s{s}", "enai.ablation_run", "--suite", suite, "--agents", *agents, "--stream", str(s),
                     "--rhos", "0.05", "0.1", "--methods", "GN", "HD", "--out", str(CORE / suite / "ablations.jsonl"))
        yield py(f"report_s1_s{s}", "enai.ablation_report")


def gated(k, status):
    gate = LOG / f"gate{k}.json"
    deadline = time.time() + WAIT_H * 3600
    while not gate.exists() and time.time() < deadline:
        time.sleep(60)
    if not gate.exists():
        log(status, name=f"step{k}_skipped", reason="no gate file")
        return
    g = json.load(open(gate))
    if not g.get("ok"):
        log(status, name=f"step{k}_skipped", reason=g.get("reason"))
        return
    log(status, name=f"step{k}_start")
    ov.run_steps([(n, [sys.executable, "-m", *a]) for n, a in g["steps"]], status)
    log(status, name=f"step{k}_done")


def main():
    ov.LOG = LOG
    LOG.mkdir(parents=True, exist_ok=True)
    status = LOG / "status.jsonl"
    log(status, name="start")
    ov.run_steps(step1(), status)
    log(status, name="step1_done")
    for k in (2, 3, 4, 5, 6):
        gated(k, status)
    log(status, name="all_done")


if __name__ == "__main__":
    main()
