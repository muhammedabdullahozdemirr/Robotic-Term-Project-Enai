from enai.method.ablations import PAD
from enai.method.belief import BeliefObs
from enai.base.replay import positions
from enai.method.variants import FastBelief, Tracker


def hide_believed(bo, i, o, pos):
    C, W, K = bo.C2G, bo.W, bo.K
    B = bo.B[i]
    keep = [o[C + a * W:C + (a + 1) * W] for a, j in enumerate(bo.neighbours(pos, i))
            if j == i or B.get(j) is None or tuple(B[j]) != tuple(pos[j])]
    blocks = [t for blk in keep for t in blk] + [PAD] * (W * (K - len(keep)))
    return list(o[:C]) + blocks + list(o[C + K * W:])


class HiddenBelief(BeliefObs):
    def prepare(self, al, ob):
        out = super().prepare(al, ob)
        pos = positions(ob)
        return [hide_believed(self, i, out[i], pos) for i in range(self.n)]


class HiddenFast(FastBelief):
    def prepare(self, al, ob):
        out = super().prepare(al, ob)
        pos = positions(ob)
        return [hide_believed(self, i, out[i], pos) for i in range(self.n)]


def m1_hidden(algo, obs, sc, broken):
    pos = positions(obs)
    bo = HiddenBelief(algo, obs, sc)
    belief = {j: pos[j] for j in broken}
    for i in range(sc["n"]):
        bo.set_belief(i, belief, pos)
    m1_hidden.obs = bo
    return bo.prepare


def temporary_hook(d, hidden):
    def hook(algo, obs, sc, broken):
        pos = positions(obs)
        bo = (HiddenBelief if hidden else BeliefObs)(algo, obs, sc)
        belief = {j: pos[j] for j in broken}
        for i in range(sc["n"]):
            bo.set_belief(i, belief if d > 0 else {}, pos)
        state = dict(k=0)

        def prepare(al, ob):
            if state["k"] == d and d > 0:
                p = positions(ob)
                for i in range(sc["n"]):
                    bo.set_belief(i, {}, p)
            state["k"] += 1
            return bo.prepare(al, ob)
        hook.obs = bo
        return prepare
    return hook


def variant_hook_hidden(kind, T=5, R=5, store=None, gc=2):
    def hook(algo, obs, sc, broken):
        tr = Tracker(kind, sc, broken, T, R)
        for t in range(sc["t0"]):
            tr.step(t, sc["positions"][t])
        fb = HiddenFast(algo, obs, sc, gc)
        if store is not None:
            store.update(tracker=tr, belief=fb)
        clock = [sc["t0"]]

        def prepare(al, ob):
            pos = positions(ob)
            for i in tr.step(clock[0], pos):
                fb.set_belief(i, tr.belief(i), pos)
            for i in range(sc["n"]):
                if fb.key[i] is not None and pos[i] in fb.key[i]:
                    fb.set_belief(i, fb.B[i], pos)
            clock[0] += 1
            return fb.prepare(al, ob)
        return prepare
    return hook
