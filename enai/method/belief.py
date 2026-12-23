import numpy as np

from enai.method.m1 import bfs, fault_grid
from enai.base.replay import goals, positions


class BeliefObs:
    """Observations where robot i sees the cells in B_i as obstacles (rules iii and iv)."""

    def __init__(self, algo, obs, sc):
        self.algo, self.n, self.hist = algo, sc["n"], algo.cfg.num_previous_actions
        self.static = np.asarray(obs[0]["global_obstacles"], dtype=int)
        self.gl = goals(obs)
        t0 = sc["t0"]
        self.trace = [(sc["positions"][t], sc["actions"][t - 1] if t >= 1 else [-1] * self.n) for t in range(t0)]
        self.gens = {}
        self.B = [dict() for _ in range(self.n)]
        self.key = [None] * self.n
        c = algo.cfg
        self.R, self.K, self.W = c.agents_radius, c.num_agents, 5 + c.num_previous_actions
        self.C2G = (2 * c.cost2go_radius + 1) ** 2

    def _gen(self, cells):
        if cells not in self.gens:
            g = self.algo._ObservationGenerator(fault_grid(self.static, cells).tolist(), self.algo.input_parameters)
            start = max(0, len(self.trace) - self.hist)
            g.create_agents(self.trace[start][0], self.gl)
            for pos, acts in self.trace[start:]:
                g.update_agents(pos, self.gl, acts)
            self.gens[cells] = g
        return self.gens[cells]

    def set_belief(self, i, belief, pos):
        self.B[i] = dict(belief)
        cells = frozenset(c for c in self.B[i].values() if c != pos[i])
        if self.gl[i] in cells or bfs(fault_grid(self.static, cells), pos[i])[self.gl[i]] < 0:
            self.key[i] = None
        else:
            self.key[i] = cells or None
        if self.key[i] is not None:
            self._gen(self.key[i])

    def prepare(self, al, ob):
        base = al._prepare_inputs(0, ob)
        pos, acts = positions(ob), al._last_actions[0]
        out = list(base)
        need = {k for k in self.key if k is not None}
        for cells, g in self.gens.items():
            g.update_agents(pos, self.gl, acts)
            if cells in need:
                obs = g.generate_observations()
                for i in range(self.n):
                    if self.key[i] == cells:
                        out[i] = self.patch_greedy(i, list(obs[i]), base[i], pos, cells)
        self.trace.append((pos, list(acts)))
        return out

    def neighbours(self, pos, i):
        P = np.asarray(pos)
        d = np.abs(P - P[i])
        idx = np.flatnonzero((d <= self.R).all(1))
        return sorted(idx.tolist(), key=lambda j: (int(d[j].sum()), j))[:self.K]

    def patch_greedy(self, i, o, b, pos, cells):
        for a, j in enumerate(self.neighbours(pos, i)):
            if j != i and tuple(pos[j]) in cells:
                k = self.C2G + a * self.W + self.W - 1
                o[k] = b[k]
        return o


def m1_global(algo, obs, sc, broken):
    pos = positions(obs)
    bo = BeliefObs(algo, obs, sc)
    belief = {j: pos[j] for j in broken}
    for i in range(sc["n"]):
        bo.set_belief(i, belief, pos)
    return bo.prepare
