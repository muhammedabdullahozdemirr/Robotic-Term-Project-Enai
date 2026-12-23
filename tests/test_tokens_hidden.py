import os

import pytest

from enai.method.ablations import abl_hook, continuation_hist
from enai.method.tokens_hidden import m1_hidden, temporary_hook, variant_hook_hidden
from enai.base.replay import continuation, load_algo, load_scenario
from enai.method.temporary import continuation_temp

DEVICE = os.environ.get("ENAI_TEST_DEVICE", "cpu")


@pytest.fixture(scope="module")
def algo():
    return load_algo("6M", DEVICE)


@pytest.fixture(scope="module")
def mz():
    return dict(load_scenario(32, 0, "mazes"))


@pytest.fixture(scope="module")
def hd(algo, mz):
    return continuation_hist(algo, mz, mz["broken"]["0.1"], on_t0=abl_hook("HD"))


def same(a, b):
    return a["positions"] == b["positions"] and a["chosen"] == b["chosen"]


def test_hidden_global_equals_hd(algo, mz, hd):
    assert same(continuation(algo, mz, mz["broken"]["0.1"], on_t0=m1_hidden), hd)


def test_local_hidden_full_window_equals_hd(algo, mz, hd):
    t = continuation(algo, mz, mz["broken"]["0.1"], on_t0=variant_hook_hidden("LR", R=1000))
    assert same(t, hd)


@pytest.mark.parametrize("kind", ["GI", "LR"])
def test_hidden_variant_rho0_or_huge_T_equals_b1(algo, mz, kind):
    br = [] if kind == "LR" else mz["broken"]["0.1"]
    b1 = continuation(algo, mz, br)
    t = continuation(algo, mz, br, on_t0=variant_hook_hidden(kind, T=10 ** 6))
    assert same(t, b1)


def test_temporary_hidden_long_equals_permanent_prefix(algo, mz, hd):
    br = mz["broken"]["0.1"]
    t = continuation_temp(algo, mz, br, d=mz["max_steps"], on_t0=temporary_hook(mz["max_steps"], True))
    k = len(hd["chosen"])
    assert t["chosen"][:k] == hd["chosen"] and t["positions"][:k + 1] == hd["positions"]


def test_temporary_hidden_releases(algo, mz):
    br = mz["broken"]["0.1"]
    d = 20
    seen = {}

    def grab(t, inputs, al):
        seen[t] = [list(map(int, x)) for x in inputs]
    h = temporary_hook(d, True)
    continuation_temp(algo, mz, br, d=d, on_t0=h, step_hook=grab)
    t0 = mz["t0"]
    assert all(h.obs.B[i] == {} for i in range(mz["n"]))
    base = {}

    def grab0(t, inputs, al):
        base[t] = [list(map(int, x)) for x in inputs]
    continuation_temp(algo, mz, br, d=d, on_t0=temporary_hook(d, False), step_hook=grab0)
    assert seen[t0] != base[t0]
