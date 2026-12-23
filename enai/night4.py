import json
import sys
import time

import enai.overnight as ov
from enai.overnight import log
from enai.replay import ROOT

PREV = ROOT / "results" / "overnight3" / "status.jsonl"
LOG = ROOT / "results" / "overnight4"
WAIT_H = 20


def prev_done():
    return any(json.loads(x).get("name") == "all_done" for x in open(PREV))


def gated(k, status):
    gate = LOG / f"gate{k}.json"
    deadline = time.time() + WAIT_H * 3600
    while not gate.exists() and time.time() < deadline:
        time.sleep(60)
    g = json.load(open(gate)) if gate.exists() else dict(ok=False, reason="no gate file")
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
    deadline = time.time() + WAIT_H * 3600
    while not prev_done() and time.time() < deadline:
        time.sleep(120)
    log(status, name="prev_done" if prev_done() else "prev_timeout")
    for k in (7, 8):
        gated(k, status)
    log(status, name="all_done")


if __name__ == "__main__":
    main()
