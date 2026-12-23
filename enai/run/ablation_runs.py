import time

import enai.run.core as cr


def run_episode(algo, sc, broken, method, stream, T, R):
    from enai.method.ablations import run_ablation
    t = time.perf_counter()
    traj = run_ablation(algo, sc, broken, method, stream)
    return traj, time.perf_counter() - t, {}


_base_init = cr._init


def _init(model, device):
    _base_init(model, device)


cr.run_episode = run_episode
cr._init = _init

if __name__ == "__main__":
    cr.main()
