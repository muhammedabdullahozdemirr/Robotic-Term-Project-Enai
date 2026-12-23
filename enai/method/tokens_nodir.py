import time

import enai.run.core as cr
from enai.method.ablations import GREEDY_NONE
from enai.base.replay import positions
from enai.method.variants import FastBelief, Tracker

NODIR = {"LRN": "LR", "GIN": "GI"}


class NodirFast(FastBelief):
    def patch_greedy(self, i, o, b, pos, cells):
        for a, j in enumerate(self.neighbours(pos, i)):
            if j != i and tuple(pos[j]) in cells:
                o[self.C2G + a * self.W + self.W - 1] = GREEDY_NONE
        return o


def variant_hook_nodir(kind, T=5, R=5, store=None, gc=2):
    def hook(algo, obs, sc, broken):
        tr = Tracker(kind, sc, broken, T, R)
        for t in range(sc["t0"]):
            tr.step(t, sc["positions"][t])
        fb = NodirFast(algo, obs, sc, gc)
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


def run_job(job):
    from enai.method.m1 import robot_classes
    from enai.run.runner import episode_metrics
    from enai.base.replay import continuation, load_scenario
    n, seed, rho, feas, methods, suite, stream, T, R = job
    sc = load_scenario(n, seed, suite)
    broken = sc["broken"][rho] if float(rho) > 0 else []
    rows, det = [], []
    for method in methods:
        t = time.perf_counter()
        store = {}
        traj = continuation(cr._algo, sc, broken, on_t0=variant_hook_nodir(NODIR[method], T, R, store), stream=stream)
        wall = time.perf_counter() - t
        row = dict(suite=suite, stream=stream, n=n, seed=seed, rho=rho, method=method, t0=sc["t0"], k=len(broken),
                   wall_s=round(wall, 2), step_s=round(wall / max(1, len(traj["chosen"])), 4),
                   certified=feas["certified"], reason=feas["reason"])
        cls = robot_classes(traj["obstacles"], traj["positions"][0], traj["goals"], broken)
        row |= episode_metrics(traj, sc, broken, cls)
        row["detect"] = store["tracker"].summary()
        det.append(dict(suite=suite, stream=stream, n=n, seed=seed, rho=rho, method=method,
                        events=store["tracker"].events))
        rows.append(row)
    return rows, det


cr.run_job = run_job

if __name__ == "__main__":
    cr.main()
