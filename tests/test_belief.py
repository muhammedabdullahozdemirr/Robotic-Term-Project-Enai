import json

import pytest

from enai.belief import m1_global
from enai.m1 import robot_classes
from enai.pilot_run import episode_metrics
from enai.replay import continuation, load_algo, load_scenario, out_dir

CASES = [("warehouse", 128, 1, "0.1"), ("warehouse", 128, 16, "0.1"), ("mazes", 32, 28, "0.1")]


@pytest.fixture(scope="module")
def algo():
    return load_algo()


@pytest.mark.parametrize("suite,n,seed,rho", CASES)
def test_m1_global_matches_pilot(algo, suite, n, seed, rho):
    ref = next(r for r in map(json.loads, open(out_dir(suite) / "raw.jsonl"))
               if (r["n"], r["seed"], r["rho"], r["method"], r.get("stream", 0)) == (n, seed, rho, "M1", 0))
    assert ref["n_class"]["goal_occupied"] + ref["n_class"]["disconnected"] > 0
    sc = load_scenario(n, seed, suite)
    broken = sc["broken"][rho]
    tr = continuation(algo, sc, broken, on_t0=m1_global)
    m = episode_metrics(tr, sc, broken, robot_classes(tr["obstacles"], tr["positions"][0], tr["goals"], broken))
    assert m["cost"] == ref["cost"]
    assert m["steps"] == ref["steps"]


def test_no_belief_equals_b1(algo):
    sc = load_scenario(64, 0)

    def empty(al, obs, s, broken):
        return m1_global(al, obs, s, [])

    a = continuation(algo, sc, [], on_t0=empty)
    b = continuation(algo, sc, [])
    assert a["positions"] == b["positions"] and a["chosen"] == b["chosen"]
