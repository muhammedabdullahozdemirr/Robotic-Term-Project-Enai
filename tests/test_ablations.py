import os

import pytest

from enai.method.ablations import ACT0, GREEDY_NONE, PAD, abl_hook, continuation_hist, run_ablation
from enai.method.belief import m1_global
from enai.base.replay import continuation, load_algo, load_scenario, positions

DEVICE = os.environ.get("ENAI_TEST_DEVICE", "cpu")


@pytest.fixture(scope="module")
def algo():
    return load_algo("6M", DEVICE)


@pytest.fixture(scope="module")
def mz():
    return load_scenario(32, 0, "mazes")


def same(a, b):
    return a["positions"] == b["positions"] and a["chosen"] == b["chosen"]


def first_inputs(algo, sc, br, hook):
    got = {}

    def grab(t, inputs, al):
        got.setdefault(t, [list(map(int, x)) for x in inputs])
    sc = dict(sc, max_steps=sc["t0"] + 2)
    traj = continuation_hist(algo, sc, br, on_t0=hook, step_hook=grab)
    return got, traj


@pytest.fixture(scope="module")
def tok(algo, mz):
    br = mz["broken"]["0.1"]
    out = {"B": first_inputs(algo, mz, br, None)[0][mz["t0"]]}
    for m in ("M1", "GO", "GN", "CO", "GY", "HD"):
        h = abl_hook(m)
        out[m] = first_inputs(algo, mz, br, h)[0][mz["t0"]]
        out[m + "_obs"] = h.obs
    pos = mz["positions"][mz["t0"]]
    return out, br, pos


def greedy_slots(bo, pos, br):
    C, W = bo.C2G, bo.W
    cells = {pos[j] for j in br}
    res = {}
    for i in range(bo.n):
        if bo.key[i] is None:
            continue
        res[i] = [C + a * W + W - 1 for a, j in enumerate(bo.neighbours(pos, i)) if j != i and pos[j] in cells]
    return res


def test_m1_mode_equals_m1_global(algo, mz):
    br = mz["broken"]["0.1"]
    assert same(run_ablation(algo, mz, br, "M1"), continuation(algo, mz, br, on_t0=m1_global))


def test_hist_applied_equals_replay(algo, mz):
    br = mz["broken"]["0.1"]
    assert same(continuation_hist(algo, mz, br), continuation(algo, mz, br))


def test_vocab_constants(tok, mz):
    t, br, pos = tok
    B = t["B"]
    assert all(x[-5:] == [PAD] * 5 for x in B)
    at_goal = [i for i in range(len(pos)) if pos[i] == tuple(mz["goals"][i])]
    bo = t["M1_obs"]
    for i in at_goal:
        assert B[i][bo.C2G + bo.W - 1] == GREEDY_NONE


def test_greedy_options(tok):
    t, br, pos = tok
    bo = t["M1_obs"]
    C = bo.C2G
    gs = greedy_slots(bo, pos, br)
    assert sum(map(len, gs.values())) > 0
    greedy_idx = {C + a * bo.W + bo.W - 1 for a in range(bo.K)}
    for i in range(bo.n):
        M, B = t["M1"][i], t["B"][i]
        assert all(M[k] == B[k] for k in range(C, 256) if k not in greedy_idx)
        for k in gs.get(i, []):
            assert M[k] == B[k]
            assert t["GN"][i][k] == GREEDY_NONE
        diff_go = {k for k in range(256) if t["GO"][i][k] != M[k]}
        diff_gn = {k for k in range(256) if t["GN"][i][k] != M[k]}
        assert diff_go <= set(gs.get(i, [])) and diff_gn <= set(gs.get(i, []))


def test_cost2go_only_and_greedy_only(tok):
    t, br, pos = tok
    C = t["M1_obs"].C2G
    for i in range(len(pos)):
        assert t["CO"][i][:C] == t["M1"][i][:C] and t["CO"][i][C:] == t["B"][i][C:]
        assert t["GY"][i][:C] == t["B"][i][:C] and t["GY"][i][C:] == t["M1"][i][C:]


def test_hidden_neighbours(tok):
    t, br, pos = tok
    bo = t["M1_obs"]
    C, W, K = bo.C2G, bo.W, bo.K
    hidden = 0
    for i in range(len(pos)):
        nb = bo.neighbours(pos, i)
        keep = [a for a, j in enumerate(nb) if j == i or j not in br]
        hidden += len(nb) - len(keep)
        H, M = t["HD"][i], t["M1"][i]
        assert H[:C] == M[:C]
        for s, a in enumerate(keep):
            assert H[C + s * W:C + (s + 1) * W] == M[C + a * W:C + (a + 1) * W]
        assert H[C + len(keep) * W:C + K * W] == [PAD] * (W * (K - len(keep)))
    assert hidden > 0


def test_history_gets_chosen_action(algo, mz):
    br = mz["broken"]["0.1"]
    t0 = mz["t0"]
    g1, tr1 = first_inputs(algo, mz, br, abl_hook("M1"))
    sc = dict(mz, max_steps=t0 + 2)
    got = {}
    trc = continuation_hist(algo, sc, br, on_t0=abl_hook("M1"), hist="chosen",
                            step_hook=lambda t, x, al: got.setdefault(t, [list(map(int, v)) for v in x]))
    bo_idx = abl_hook("M1")
    C, W = 121, 10
    last = C + 4 + 4
    for j in br:
        assert g1[t0 + 1][j][last] == ACT0
        assert got[t0 + 1][j][last] == ACT0 + trc["chosen"][0][j]


def test_rule_iii_off_drops_broken_own_obs(algo, mz):
    br = mz["broken"]["0.1"]
    h3, h1 = abl_hook("X3"), abl_hook("M1")
    first_inputs(algo, mz, br, h3)
    first_inputs(algo, mz, br, h1)
    for i in range(mz["n"]):
        if i in br:
            assert h3.obs.key[i] is None and h1.obs.key[i] is not None
        else:
            assert h3.obs.key[i] == h1.obs.key[i]
