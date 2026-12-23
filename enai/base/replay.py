import hashlib
import os
import json
from pathlib import Path

import numpy as np

from enai.base.upstream import ROOT, register_maps, weights_path

from pogema_toolbox.create_env import Environment
from experiment_setup.create_env import create_eval_env
from mapf_gpt.inference import MAPFGPTInference, MAPFGPTInferenceConfig

MAP_NAME = "wfi_warehouse"
MAX_STEPS = 128
ONSET = (5, 40)
WAIT = 0
SCENARIO_DIR = ROOT / "results" / "scenarios" / "warehouse"
SUITES = {
    "warehouse": dict(out="scenarios/warehouse", map=lambda i: MAP_NAME, env_seed=lambda i: i),
    "mazes": dict(out="scenarios/mazes", map=lambda i: f"validation-mazes-seed-{i:03d}", env_seed=lambda i: 0),
    "random": dict(out="scenarios/random", map=lambda i: f"validation-random-seed-{i:03d}", env_seed=lambda i: 0),
    "warehouse_2m": dict(out="scenarios/warehouse_2m", map=lambda i: MAP_NAME, env_seed=lambda i: i, model="2M"),
    "warehouse_unseen": dict(out="scenarios/warehouse_unseen", map=lambda i: MAP_NAME, env_seed=lambda i: i),
    "mazes_unseen": dict(out="scenarios/mazes_unseen", map=lambda i: f"validation-mazes-seed-{i:03d}", env_seed=lambda i: 0),
}

_maps_registered = False


def reseed_for(n, seed, stream=0):
    return int(np.random.SeedSequence([seed, n, 2026] + ([stream] if stream else [])).generate_state(1)[0])


def suite_model(suite):
    return SUITES[suite].get("model", "6M")


def out_dir(suite="warehouse"):
    return ROOT / "results" / os.environ.get("ENAI_TRIAL", "") / SUITES[suite]["out"]


def make_env(n, seed, max_steps=MAX_STEPS, map_name=MAP_NAME):
    global _maps_registered
    if not _maps_registered:
        register_maps()
        _maps_registered = True
    cfg = Environment(observation_type="MAPF", on_target="nothing", map_name=map_name, max_episode_steps=max_steps,
                      num_agents=n, seed=seed, obs_radius=5, collision_system="soft")
    env = create_eval_env(cfg)
    obs, _ = env.reset(seed=seed)
    return env, obs


def load_algo(model="6M", device="mps"):
    algo = MAPFGPTInference(MAPFGPTInferenceConfig(path_to_weights=weights_path(model), device=device))
    algo._build_cpp()
    return algo


def positions(obs):
    return [tuple(int(v) for v in o["global_xy"]) for o in obs]


def goals(obs):
    return [tuple(int(v) for v in o["global_target_xy"]) for o in obs]


def tokens_hash(inputs):
    return hashlib.sha1(np.asarray(inputs, dtype=np.int16).tobytes()).hexdigest()[:16]


def reference_run(algo, n, seed, t0, map_name=MAP_NAME):
    algo.reset_states()
    env, obs = make_env(n, seed, map_name=map_name)
    pos, acts, hashes = [positions(obs)], [], []
    for _ in range(t0):
        inputs = algo._prepare_inputs(0, obs)
        hashes.append(tokens_hash(inputs))
        a = [int(x) for x in algo._forward_batch(inputs)]
        algo._last_actions[0] = list(a)
        acts.append(list(a))
        obs, *_ = env.step(list(a))
        pos.append(positions(obs))
    return dict(positions=pos, actions=acts, obs_hashes=hashes, goals=goals(obs))


def valid_onsets(positions, gl, k):
    return [t for t in range(ONSET[0], ONSET[1] + 1)
            if t < len(positions) and sum(p != g for p, g in zip(positions[t], gl)) >= k]


def make_scenario(algo, n, seed, rhos, model="6M", suite="warehouse"):
    rng = np.random.default_rng([seed, n, 406])
    t0 = int(rng.integers(ONSET[0], ONSET[1] + 1))
    map_name, env_seed = SUITES[suite]["map"](seed), SUITES[suite]["env_seed"](seed)
    full = reference_run(algo, n, env_seed, ONSET[1], map_name)
    valid = valid_onsets(full["positions"], full["goals"], int(round(max(rhos) * n)))
    drawn = t0
    if t0 not in valid:
        if not valid:
            return dict(suite=suite, map=map_name, env_seed=env_seed, model=model, n=n, seed=seed, t0=None,
                        drawn_t0=drawn, unusable="no onset step with enough robots off their goal")
        t0 = int(rng.choice(valid))
    ref = dict(positions=full["positions"][:t0 + 1], actions=full["actions"][:t0],
               obs_hashes=full["obs_hashes"][:t0], goals=full["goals"])
    at_t0, gl = ref["positions"][t0], ref["goals"]
    eligible = [i for i in range(n) if at_t0[i] != gl[i]]
    order = [eligible[i] for i in rng.permutation(len(eligible))]
    broken, short = {}, {}
    for rho in rhos:
        k = int(round(rho * n))
        broken[str(rho)] = sorted(order[:k])
        if len(eligible) < k:
            short[str(rho)] = dict(wanted=k, got=len(eligible))
    return dict(suite=suite, map=map_name, env_seed=env_seed, model=model, n=n, seed=seed, t0=t0, drawn_t0=drawn,
                reseed=reseed_for(n, seed), max_steps=MAX_STEPS,
                eligible=eligible, broken=broken, shortfall=short, **ref)


def scenario_path(n, seed, suite="warehouse"):
    return out_dir(suite) / f"N{n}_seed{seed:03d}.json"


def save_scenario(sc, path=None):
    path = Path(path or scenario_path(sc["n"], sc["seed"], sc.get("suite", "warehouse")))
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(sc))
    return path


def load_scenario(n, seed, suite="warehouse"):
    sc = json.loads(scenario_path(n, seed, suite).read_text())
    sc["positions"] = [[tuple(p) for p in step] for step in sc["positions"]]
    sc["goals"] = [tuple(g) for g in sc["goals"]]
    return sc


def continuation(algo, sc, broken, on_t0=None, step_hook=None, stream=0):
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
    prepare = None
    if on_t0 is not None:
        prepare = on_t0(algo, obs, sc, broken)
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
        algo._last_actions[0] = list(applied)
        executed = list(applied)
        obs, _, term, trunc, _ = env.step(executed)
        traj["chosen"].append(chosen)
        traj["applied"].append(applied)
        traj["executed"].append(executed)
        traj["positions"].append(positions(obs))
        if all(traj["positions"][-1][i] == gl[i] for i in healthy) or all(trunc):
            break
    traj["goals"] = gl
    traj["obstacles"] = np.asarray(obs[0]["global_obstacles"], dtype=int)
    return traj
