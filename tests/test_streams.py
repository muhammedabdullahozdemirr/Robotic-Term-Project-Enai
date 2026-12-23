import json

from enai.method.m1 import m1_rough, robot_classes
from enai.run.runner import episode_metrics
from enai.base.replay import ROOT, continuation, load_algo, load_scenario, reseed_for

PILOT = ROOT / "results" / "archive" / "pilot_v1"

N, SEED, RHO = 64, 0, "0.1"


def test_stream0_seed_matches_saved():
    for n in (64, 128):
        for seed in range(4):
            sc = load_scenario(n, seed)
            assert reseed_for(n, seed, 0) == sc["reseed"]
            assert reseed_for(n, seed, 1) != sc["reseed"]


def test_stream0_matches_phase_c_rows():
    algo = load_algo()
    sc = load_scenario(N, SEED)
    broken = sc["broken"][RHO]
    raw = {r["method"]: r for r in map(json.loads, open(PILOT / "warehouse" / "raw.jsonl"))
           if r["n"] == N and r["seed"] == SEED and r["rho"] == RHO and r.get("stream", 0) == 0}
    for method, hook in (("B1", None), ("M1", m1_rough)):
        tr = continuation(algo, sc, broken, on_t0=hook, stream=0)
        cls = robot_classes(tr["obstacles"], tr["positions"][0], tr["goals"], broken)
        m = episode_metrics(tr, sc, broken, cls)
        assert m["cost"] == raw[method]["cost"]
        assert m["steps"] == raw[method]["steps"]
