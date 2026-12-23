import json

import pytest

from enai.base.replay import ONSET, load_algo, make_scenario, scenario_path, valid_onsets

KEYS = ("t0", "eligible", "broken", "positions", "actions", "obs_hashes", "goals", "reseed")


def test_valid_onsets():
    gl = [(0, 0), (1, 1), (2, 2)]
    at_goal, two_off = list(gl), [(5, 5), (6, 6), (2, 2)]
    pos = [at_goal] * 10 + [two_off] * 31
    assert valid_onsets(pos, gl, 2) == list(range(10, ONSET[1] + 1))
    assert valid_onsets(pos, gl, 3) == []
    assert valid_onsets(pos[:20], gl, 2) == list(range(10, 20))


@pytest.mark.parametrize("suite,n,seed", [("warehouse", 64, 0), ("warehouse", 128, 3), ("mazes", 32, 0)])
def test_kept_scenario_unchanged(suite, n, seed):
    old = json.loads(scenario_path(n, seed, suite).read_text())
    new = json.loads(json.dumps(make_scenario(load_algo(), n, seed, [0.05, 0.1], "6M", suite)))
    for k in KEYS:
        assert new[k] == old[k], k


@pytest.mark.parametrize("suite,ns", [("warehouse", (64, 128)), ("mazes", (32, 48))])
def test_saved_scenarios_meet_rule(suite, ns):
    for n in ns:
        k = int(round(0.1 * n))
        for seed in range(32):
            sc = json.loads(scenario_path(n, seed, suite).read_text())
            if sc["t0"] is None:
                assert sc["unusable"]
                continue
            assert ONSET[0] <= sc["t0"] <= ONSET[1]
            assert len(sc["eligible"]) >= k
            assert len(sc["broken"]["0.1"]) == k and set(sc["broken"]["0.05"]) <= set(sc["broken"]["0.1"])
