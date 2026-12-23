import os

import pytest

from enai.method.belief import m1_global
from enai.base.replay import continuation, load_algo, load_scenario
from enai.method.variants import Tracker, variant_hook

DEVICE = os.environ.get("ENAI_TEST_DEVICE", "cpu")


def sc_(n, t0, goals, max_steps=10):
    return dict(n=n, t0=t0, max_steps=max_steps, goals=goals)


def test_local_memory_keeps_and_drops():
    tr = Tracker("LR", sc_(2, 0, [(9, 9), (8, 8)]), [1], R=2)
    tr.step(0, [(0, 0), (0, 2)])
    assert tr.belief(0) == {1: (0, 2)}
    tr.step(1, [(0, 5), (0, 2)])
    assert tr.belief(0) == {1: (0, 2)}
    tr.step(2, [(0, 5), (9, 0)])
    assert tr.belief(0) == {1: (0, 2)}
    tr.step(3, [(0, 3), (9, 0)])
    assert tr.belief(0) == {}


def test_local_counter_resets_out_of_view():
    tr = Tracker("LI", sc_(2, 0, [(0, 0), (5, 5)]), [], T=3, R=2)
    path = [(0, 0), (0, 0), (0, 0), (0, 9), (0, 0), (0, 0), (0, 0), (0, 0)]
    got = []
    for t, p in enumerate(path):
        tr.step(t, [p, (0, 2)])
        got.append(1 in tr.belief(0))
    assert got == [False] * 7 + [True]


def test_global_inferred_metrics():
    tr = Tracker("GI", sc_(3, 2, [(9, 0), (9, 9), (7, 7)]), [2], T=2)
    r1 = [(1, 1)] * 4 + [(1, 2), (1, 3)]
    for t in range(6):
        tr.step(t, [(0, t), r1[t], (5, 5)])
    s = tr.summary()
    assert s["precision"] == pytest.approx(4 / 6)
    assert s["recall"] == 1.0
    assert s["delay"] == [0]
    assert s["false_adds"] == 1 and s["fp_steps"] == 2
    assert s["frac_healthy_suspected"] == 0.5


def test_local_inferred_metrics():
    tr = Tracker("LI", sc_(2, 1, [(0, 5), (9, 9)]), [1], T=2, R=2)
    r0 = [(0, 9), (0, 8), (0, 5), (0, 5), (0, 5), (0, 5)]
    for t in range(6):
        tr.step(t, [r0[t], (0, 3)])
    s = tr.summary()
    assert s["precision"] == 1.0
    assert s["recall"] == 0.5
    assert s["delay"] == [2]
    assert s["undetected"] == 0


@pytest.fixture(scope="module")
def algo():
    return load_algo("6M", DEVICE)


def same(a, b):
    return a["positions"] == b["positions"] and a["chosen"] == b["chosen"]


@pytest.fixture(scope="module")
def mz():
    return load_scenario(32, 0, "mazes")


def test_reported_rho0_equals_b1(algo, mz):
    b1 = continuation(algo, mz, [])
    assert same(continuation(algo, mz, [], on_t0=variant_hook("LR")), b1)
    assert same(continuation(algo, mz, [], on_t0=m1_global), b1)


def test_local_full_window_equals_global(algo, mz):
    br = mz["broken"]["0.1"]
    assert same(continuation(algo, mz, br, on_t0=variant_hook("LR", R=10 ** 4)),
                continuation(algo, mz, br, on_t0=m1_global))


@pytest.mark.parametrize("kind", ["GI", "LI"])
def test_huge_T_equals_b1(algo, mz, kind):
    br = mz["broken"]["0.1"]
    assert same(continuation(algo, mz, br, on_t0=variant_hook(kind, T=10 ** 6)), continuation(algo, mz, br))


def test_generator_cleanup_does_not_change_result(algo, mz):
    br = mz["broken"]["0.1"]
    a, b = {}, {}
    ta = continuation(algo, mz, br, on_t0=variant_hook("LI", store=a, gc=0))
    tb = continuation(algo, mz, br, on_t0=variant_hook("LI", store=b, gc=50))
    assert same(ta, tb)
    assert a["belief"].max_gens < b["belief"].max_gens
