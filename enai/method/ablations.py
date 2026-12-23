import numpy as np

from enai.method.belief import BeliefObs
from enai.method.m1 import bfs, fault_grid
from enai.base.replay import MAP_NAME, WAIT, goals, make_env, positions, reseed_for, tokens_hash

GREEDY_NONE = 50
PAD = 66
ACT0 = 45
MODES = ("M1", "GO", "GN", "CO", "GY", "HD", "HC", "X3")


class AblObs(BeliefObs):
    def __init__(self, algo, obs, sc, mode, broken):
        super().__init__(algo, obs, sc)
        self.mode, self.broken = mode, set(broken)

    def set_belief(self, i, belief, pos):
        if self.mode != "X3":
            return super().set_belief(i, belief, pos)
        self.B[i] = dict(belief)
        cells = frozenset(self.B[i].values())
        if self.gl[i] in cells or bfs(fault_grid(self.static, cells), pos[i])[self.gl[i]] < 0:
            self.key[i] = None
        else:
            self.key[i] = cells or None
        if self.key[i] is not None:
            self._gen(self.key[i])

    def compose(self, i, o, b, pos, cells):
        m, C = self.mode, self.C2G
        if m == "GO":
            return o
        if m == "GN":
            for a, j in enumerate(self.neighbours(pos, i)):
                if j != i and tuple(pos[j]) in cells:
                    o[C + a * self.W + self.W - 1] = GREEDY_NONE
            return o
        o = self.patch_greedy(i, o, b, pos, cells)
        if m == "CO":
            return o[:C] + list(b[C:])
        if m == "GY":
            return list(b[:C]) + o[C:]
        return o

    def hide(self, i, o, pos):
        C, W, K = self.C2G, self.W, self.K
        nb = self.neighbours(pos, i)
        keep = [o[C + a * W:C + (a + 1) * W] for a, j in enumerate(nb) if j == i or j not in self.broken]
        blocks = [t for blk in keep for t in blk] + [PAD] * (W * (K - len(keep)))
        return o[:C] + blocks + o[C + K * W:]

    def prepare(self, al, ob):
        base = al._prepare_inputs(0, ob)
        pos, acts = positions(ob), al._last_actions[0]
        out = [list(x) for x in base]
        need = {k for k in self.key if k is not None}
        for cells, g in self.gens.items():
            g.update_agents(pos, self.gl, acts)
            if cells in need:
                obs = g.generate_observations()
                for i in range(self.n):
                    if self.key[i] == cells:
                        out[i] = self.compose(i, list(obs[i]), base[i], pos, cells)
        if self.mode == "HD":
            out = [self.hide(i, out[i], pos) for i in range(self.n)]
        self.trace.append((pos, list(acts)))
        return out


def abl_hook(mode):
    def hook(algo, obs, sc, broken):
        pos = positions(obs)
        bo = AblObs(algo, obs, sc, mode, broken)
        belief = {j: pos[j] for j in broken}
        for i in range(sc["n"]):
            bo.set_belief(i, belief, pos)
        hook.obs = bo
        return bo.prepare
    return hook


def continuation_hist(algo, sc, broken, on_t0=None, step_hook=None, stream=0, hist="applied"):
    n, t0 = sc["n"], sc["t0"]
    broken = set(broken)
    algo.reset_states()
    env, obs = make_env(n, sc.get("env_seed", sc["seed"]), sc["max_steps"], sc.get("map", MAP_NAME))
    assert positions(obs) == sc["positions"][0]
    for t in range(t0):
        inputs = algo._prepare_inputs(0, obs)
        assert tokens_hash(inputs) == sc["obs_hashes"][t], f"obs mismatch at t={t}"
        a = sc["actions"][t]
        algo._last_actions[0] = list(a)
        obs, *_ = env.step(list(a))
        assert positions(obs) == sc["positions"][t + 1], f"position mismatch at t={t + 1}"
    algo.torch_generator.manual_seed(sc["reseed"] if stream == 0 else reseed_for(n, sc["seed"], stream))
    prepare = on_t0(algo, obs, sc, broken) if on_t0 is not None else None
    prepare = prepare or (lambda al, ob: al._prepare_inputs(0, ob))
    gl = goals(obs)
    traj = dict(positions=[positions(obs)], chosen=[], applied=[], executed=[])
    healthy = [i for i in range(n) if i not in broken]
    for t in range(t0, sc["max_steps"]):
        inputs = prepare(algo, obs)
        if step_hook is not None:
            step_hook(t, inputs, algo)
        chosen = [int(x) for x in algo._forward_batch(inputs)]
        applied = [WAIT if i in broken else c for i, c in enumerate(chosen)]
        algo._last_actions[0] = list(chosen if hist == "chosen" else applied)
        obs, _, term, trunc, _ = env.step(applied)
        traj["chosen"].append(chosen)
        traj["applied"].append(applied)
        traj["executed"].append(list(applied))
        traj["positions"].append(positions(obs))
        if all(traj["positions"][-1][i] == gl[i] for i in healthy) or all(trunc):
            break
    traj["goals"] = gl
    traj["obstacles"] = np.asarray(obs[0]["global_obstacles"], dtype=int)
    return traj


def run_ablation(algo, sc, broken, mode, stream=0, step_hook=None):
    hook = abl_hook("M1" if mode == "HC" else mode)
    return continuation_hist(algo, sc, broken, on_t0=hook, step_hook=step_hook, stream=stream,
                             hist="chosen" if mode == "HC" else "applied")
