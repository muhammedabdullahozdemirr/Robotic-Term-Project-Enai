import os

import pytest

from enai.method.ablations import abl_hook, continuation_hist
from enai.method.tokens_nodir import variant_hook_nodir
from enai.base.replay import continuation, load_algo, load_scenario

DEVICE = os.environ.get("ENAI_TEST_DEVICE", "cpu")


@pytest.fixture(scope="module")
def algo():
    return load_algo("6M", DEVICE)


@pytest.fixture(scope="module")
def mz():
    return dict(load_scenario(32, 0, "mazes"))


def same(a, b):
    return a["positions"] == b["positions"] and a["chosen"] == b["chosen"]


def test_local_nodir_full_window_equals_gn(algo, mz):
    br = mz["broken"]["0.1"]
    gn = continuation_hist(algo, mz, br, on_t0=abl_hook("GN"))
    assert same(continuation(algo, mz, br, on_t0=variant_hook_nodir("LR", R=1000)), gn)


@pytest.mark.parametrize("kind", ["GI", "LR"])
def test_nodir_variant_rho0_or_huge_T_equals_b1(algo, mz, kind):
    br = [] if kind == "LR" else mz["broken"]["0.1"]
    b1 = continuation(algo, mz, br)
    assert same(continuation(algo, mz, br, on_t0=variant_hook_nodir(kind, T=10 ** 6)), b1)
