import json

import pytest

from enai.method.belief import BeliefObs, m1_global
from enai.method.m1 import robot_classes
from enai.run.runner import episode_metrics
from enai.base.replay import ROOT, continuation, load_algo, load_scenario

PILOT = ROOT / "results" / "archive" / "pilot_v1"

CASES = [("warehouse", 128, 1, "0.1"), ("warehouse", 128, 16, "0.1"), ("mazes", 32, 28, "0.1")]


@pytest.fixture(scope="module")
def algo():
    return load_algo()


class NoPatch(BeliefObs):
    def patch_greedy(self, i, o, b, pos, cells):
        return o


def m1_global_nopatch(algo, obs, sc, broken):
    from enai.base.replay import positions
    pos = positions(obs)
    bo = NoPatch(algo, obs, sc)
    for i in range(sc["n"]):
        bo.set_belief(i, {j: pos[j] for j in broken}, pos)
    return bo.prepare


@pytest.mark.parametrize("suite,n,seed,rho", CASES)
def test_m1_without_greedy_copy_matches_pilot(algo, suite, n, seed, rho):
    ref = next(r for r in map(json.loads, open(PILOT / suite / "raw.jsonl"))
               if (r["n"], r["seed"], r["rho"], r["method"], r.get("stream", 0)) == (n, seed, rho, "M1", 0))
    assert ref["n_class"]["goal_occupied"] + ref["n_class"]["disconnected"] > 0
    sc = load_scenario(n, seed, suite)
    broken = sc["broken"][rho]
    tr = continuation(algo, sc, broken, on_t0=m1_global_nopatch)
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


def test_greedy_token_copied_from_static(algo):
    from enai.method.belief import BeliefObs
    from enai.base.replay import positions
    sc = load_scenario(32, 0, "mazes")
    broken = sc["broken"]["0.1"]
    seen = {}

    def hook(al, obs, s, br):
        bo = BeliefObs(al, obs, s)
        pos = positions(obs)
        for i in range(s["n"]):
            bo.set_belief(i, {j: pos[j] for j in br}, pos)

        def prepare(a, ob):
            base = a._prepare_inputs(0, ob)
            out = bo.prepare(a, ob)
            p = positions(ob)
            for i in range(s["n"]):
                if bo.key[i] is None:
                    continue
                nb = bo.neighbours(p, i)
                for a_, j in enumerate(nb):
                    k = bo.C2G + a_ * bo.W
                    assert (out[i][k] - 20, out[i][k + 1] - 20) == (p[j][0] - p[i][0], p[j][1] - p[i][1])
                    if j != i and p[j] in bo.key[i]:
                        assert out[i][k + bo.W - 1] == base[i][k + bo.W - 1]
                        seen["n"] = seen.get("n", 0) + 1
            return out
        return prepare

    continuation(algo, sc, broken, on_t0=hook)
    assert seen.get("n", 0) > 0
