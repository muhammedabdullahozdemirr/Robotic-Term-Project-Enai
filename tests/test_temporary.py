import os

import pytest

from enai.method.belief import m1_global
from enai.base.replay import continuation, load_algo, load_scenario
from enai.method.temporary import continuation_temp, m1_temporary, temp_metrics

DEVICE = os.environ.get("ENAI_TEST_DEVICE", "cpu")


@pytest.fixture(scope="module")
def algo():
    return load_algo("6M", DEVICE)


@pytest.fixture(scope="module")
def mz():
    return load_scenario(32, 0, "mazes")


def same(a, b):
    return a["positions"] == b["positions"] and a["chosen"] == b["chosen"]


def test_zero_duration_equals_no_breakdown(algo, mz):
    br = mz["broken"]["0.1"]
    assert same(continuation_temp(algo, mz, br, d=0), continuation(algo, mz, []))
    assert same(continuation_temp(algo, mz, br, d=0, on_t0=m1_temporary(0)), continuation(algo, mz, []))


def test_long_duration_equals_permanent(algo, mz):
    br = mz["broken"]["0.1"]
    d = mz["max_steps"]
    tb = continuation_temp(algo, mz, br, d=d)
    pb = continuation(algo, mz, br)
    n = len(pb["chosen"])
    assert tb["chosen"][:n] == pb["chosen"] and tb["positions"][:n + 1] == pb["positions"]
    tm = continuation_temp(algo, mz, br, d=d, on_t0=m1_temporary(d))
    pm = continuation(algo, mz, br, on_t0=m1_global)
    n = len(pm["chosen"])
    assert tm["chosen"][:n] == pm["chosen"] and tm["positions"][:n + 1] == pm["positions"]


@pytest.mark.parametrize("m1", [False, True])
def test_broken_hold_then_release(algo, mz, m1):
    br = mz["broken"]["0.1"]
    d = 20
    tr = continuation_temp(algo, mz, br, d=d, on_t0=m1_temporary(d) if m1 else None)
    P = tr["positions"]
    for j in br:
        assert all(P[k][j] == P[0][j] for k in range(min(d, len(P) - 1) + 1))
    assert all(tr["applied"][k][j] == 0 for k in range(min(d, len(tr["applied"]))) for j in br)
    if len(tr["applied"]) > d:
        assert any(tr["applied"][k][j] == tr["chosen"][k][j] for k in range(d, len(tr["applied"])) for j in br)
    m = temp_metrics(tr, mz)
    assert m["n_class"]["broken"] == 0 and sum(m["n_class"].values()) == mz["n"]
