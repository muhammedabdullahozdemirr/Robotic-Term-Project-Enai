import numpy as np

from enai.method.belief import BeliefObs
from enai.base.replay import MAP_NAME, WAIT, goals, make_env, positions, reseed_for, tokens_hash

DURATION = 20


def m1_temporary(d):
    def hook(algo, obs, sc, broken):
        pos = positions(obs)
        bo = BeliefObs(algo, obs, sc)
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
        return prepare
    return hook


def continuation_temp(algo, sc, broken, d=DURATION, on_t0=None, step_hook=None, stream=0):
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
    for t in range(t0, sc["max_steps"]):
        inputs = prepare(algo, obs)
        if step_hook is not None:
            step_hook(t, inputs, algo)
        chosen = [int(x) for x in algo._forward_batch(inputs)]
        down = broken if t < t0 + d else set()
        applied = [WAIT if i in down else c for i, c in enumerate(chosen)]
        algo._last_actions[0] = list(applied)
        obs, _, term, trunc, _ = env.step(applied)
        traj["chosen"].append(chosen)
        traj["applied"].append(applied)
        traj["executed"].append(list(applied))
        traj["positions"].append(positions(obs))
        if t >= t0 + d - 1 and all(p == g for p, g in zip(traj["positions"][-1], gl)) or all(trunc):
            break
    traj["goals"] = gl
    traj["obstacles"] = np.asarray(obs[0]["global_obstacles"], dtype=int)
    return traj


def temp_metrics(traj, sc):
    from enai.run.runner import episode_metrics
    from enai.method.m1 import robot_classes
    cls = robot_classes(traj["obstacles"], traj["positions"][0], traj["goals"], [])
    return episode_metrics(traj, sc, [], cls)
