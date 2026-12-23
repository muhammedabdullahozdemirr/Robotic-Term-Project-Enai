import pytest

from enai.base.replay import continuation, load_algo, make_scenario

N, SEED, RHO = 64, 0, "0.1"
GRID_TOKENS, BLOCK, HIST, WAIT_TOKEN, PAD_TOKEN = 121, 10, 5, 45, 66


@pytest.fixture(scope="module")
def run():
    algo = load_algo()
    sc = make_scenario(algo, N, SEED, [0.1])
    broken = sc["broken"][RHO]
    seen = {}
    traj = continuation(algo, sc, broken, step_hook=lambda t, inputs, _: seen.__setitem__(t, [list(x) for x in inputs]))
    return sc, broken, traj, seen


def block_of(obs, rel):
    for i in range((256 - GRID_TOKENS) // BLOCK):
        b = obs[GRID_TOKENS + i * BLOCK: GRID_TOKENS + (i + 1) * BLOCK]
        if b[0] == PAD_TOKEN:
            return None
        if (b[0] - 20, b[1] - 20) == rel:
            return b
    return None


def test_replay_reproduces_reference(run):
    sc, _, traj, _ = run
    assert traj["positions"][0] == sc["positions"][sc["t0"]]


def test_broken_robots_never_move(run):
    _, broken, traj, _ = run
    assert broken
    for i in broken:
        assert all(p[i] == traj["positions"][0][i] for p in traj["positions"])
        assert all(a[i] == 0 for a in traj["applied"])


def test_broken_history_is_wait_for_neighbors(run):
    sc, broken, traj, seen = run
    t0, checked = sc["t0"], 0
    for t, inputs in seen.items():
        k = t - t0
        if k < 1:
            continue
        pos = traj["positions"][k]
        for b in broken:
            for j, pj in enumerate(pos):
                rel = (pos[b][0] - pj[0], pos[b][1] - pj[1])
                if max(abs(rel[0]), abs(rel[1])) > 5:
                    continue
                blk = block_of(inputs[j], rel)
                if blk is None:
                    continue
                hist = blk[4:4 + HIST]
                assert hist[-min(k, HIST):] == [WAIT_TOKEN] * min(k, HIST)
                checked += 1
    assert checked > 0


def test_m1_without_breakdowns_matches_b1():
    from enai.method.m1 import m1_rough
    from enai.base.replay import load_scenario, tokens_hash
    algo = load_algo()
    sc = load_scenario(64, 1)
    runs = []
    for hook in (None, m1_rough):
        seen = []
        tr = continuation(algo, sc, [], on_t0=hook, step_hook=lambda t, inputs, _: seen.append(tokens_hash(inputs)))
        runs.append((seen, tr["positions"]))
    assert runs[0][0] == runs[1][0]
    assert runs[0][1] == runs[1][1]
