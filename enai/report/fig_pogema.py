import argparse
import json

import enai.base.replay as rp
from enai.method.m1 import m1_rough
from pogema.svg_animation.animation_drawer import AnimationConfig, AnimationDrawer, GridHolder, SvgSettings
from pogema.wrappers.animation import AnimationWrapper
from pogema.wrappers.persistence import AgentState, decompress_history

OUT = rp.ROOT / "results" / "figures"
HEALTHY, BROKEN = "#2e6f9e", "#c1433c"
_envs = []


def _find(env):
    while env is not None and not isinstance(env, AnimationWrapper):
        env = getattr(env, "env", None)
    return env


def make_env_anim(n, seed, max_steps=rp.MAX_STEPS, map_name=rp.MAP_NAME):
    env, _ = _orig(n, seed, max_steps, map_name)
    _find(env).enable_animation(AnimationConfig())
    obs, _ = env.reset(seed=seed)
    _envs.append(env)
    return env, obs


_orig = rp.make_env


def svg(env, broken, cfg, length, colors=None):
    aw, u = _find(env), env.unwrapped
    w = u.grid_config.obs_radius - 1
    obstacles = u.get_obstacles(ignore_borders=False)[w:-w, w:-w]
    hist = decompress_history([[AgentState(s.x - w, s.y - w, s.tx - w, s.ty - w, s.step, s.active) for s in a]
                               for a in aw._agent_states])
    for h in hist:
        h.extend([h[-1]] * (length + 1 - len(h)))
    n = u.grid_config.num_agents
    gh = GridHolder(width=len(obstacles), height=len(obstacles[0]), obstacles=obstacles, episode_length=len(hist[0]),
                    history=hist, obs_radius=u.grid_config.obs_radius, on_target=u.grid_config.on_target,
                    colors=colors or {i: BROKEN if i in broken else HEALTHY for i in range(n)}, config=cfg,
                    svg_settings=SvgSettings())
    return AnimationDrawer().create_animation(gh).render()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--n", type=int, default=64)
    p.add_argument("--seed", type=int, default=14)
    p.add_argument("--rho", default="0.05")
    p.add_argument("--step", type=int, default=69)
    a = p.parse_args()
    rp.make_env = make_env_anim
    algo = rp.load_algo()
    sc = rp.load_scenario(a.n, a.seed)
    broken = set(sc["broken"][a.rho])
    OUT.mkdir(parents=True, exist_ok=True)
    info = dict(n=a.n, seed=a.seed, rho=a.rho, t0=sc["t0"], step=a.step, broken=sorted(broken), files={})
    for m, hook in (("B1", None), ("M1", m1_rough)):
        _envs.clear()
        tr = rp.continuation(algo, sc, sorted(broken), on_t0=hook)
        env = _envs[-1]
        last = sc["t0"] + len(tr["positions"]) - 1
        base = f"pogema_N{a.n}_seed{a.seed:03d}_rho{a.rho}_{m}"
        frame = OUT / f"{base}_step{a.step}.svg"
        frame.write_text(svg(env, broken, AnimationConfig(static_frame_idx=min(a.step, last)), last))
        anim = OUT / f"{base}_anim.svg"
        anim.write_text(svg(env, broken, AnimationConfig(), last))
        k = min(a.step, last) - sc["t0"]
        at = sum(tr["positions"][k][i] == tr["goals"][i] for i in range(a.n) if i not in broken)
        info["files"][m] = dict(frame=str(frame), anim=str(anim), last_step=last, at_goal=at)
    print(json.dumps(info))


if __name__ == "__main__":
    main()
