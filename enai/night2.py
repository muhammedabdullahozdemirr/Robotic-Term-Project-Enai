import json
import sys
import time

from enai.overnight import CORE, SETS, log, py
from enai.replay import ROOT
import enai.overnight as ov

LOG = ROOT / "results" / "overnight2"
GATE = LOG / "gate34.json"


def variants():
    for s in (1, 2):
        for suite, agents in SETS:
            out = str(CORE / suite / "variants.jsonl")
            base = ("enai.core_run", "--suite", suite, "--agents", *agents, "--stream", str(s), "--T", "5",
                    "--out", out)
            yield py(f"v_{suite}_s{s}", *base, "--rhos", "0.05", "0.1", "--methods", "LR", "GI", "LI")
            yield py(f"v_{suite}_rho0_s{s}", *base, "--rhos", "0", "--methods", "GI", "LI")
        yield py(f"report_v_s{s}", "enai.core_report")


def tsweep():
    for T in (3, 8):
        for suite, agents in SETS:
            yield py(f"t{T}_{suite}", "enai.core_run", "--suite", suite, "--agents", *agents, "--stream", "0",
                     "--T", str(T), "--rhos", "0.05", "0.1", "0", "--methods", "GI", "LI",
                     "--out", str(CORE / suite / f"tsweep_T{T}.jsonl"))


def main():
    ov.LOG = LOG
    LOG.mkdir(parents=True, exist_ok=True)
    status = LOG / "status.jsonl"
    log(status, name="start")
    ov.run_steps(variants(), status)
    log(status, name="variants_done")
    ov.run_steps(tsweep(), status)
    log(status, name="tsweep_done")
    deadline = time.time() + 4 * 3600
    while not GATE.exists() and time.time() < deadline:
        time.sleep(60)
    if not GATE.exists():
        log(status, name="ablations_skipped", reason="no gate file")
        return
    gate = json.load(open(GATE))
    if not gate.get("ok"):
        log(status, name="ablations_skipped", reason=gate.get("reason"))
        return
    log(status, name="ablations_start")
    ov.run_steps([(n, [sys.executable, "-m", *a]) for n, a in gate["steps"]], status)
    log(status, name="ablations_done")


if __name__ == "__main__":
    main()
