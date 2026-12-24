import argparse
import json
import os
from pathlib import Path

import enai.base.replay as rp
import enai.method.ablations as ab
from enai.report.methods import LABELS, trajectory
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


def enable_anim():
    rp.make_env = make_env_anim
    ab.make_env = make_env_anim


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
    p.add_argument("--suite", default="warehouse")
    p.add_argument("--n", type=int, default=64)
    p.add_argument("--seed", type=int, default=14)
    p.add_argument("--rho", default="0.05")
    p.add_argument("--stream", type=int, default=0)
    p.add_argument("--methods", nargs="+", default=["B1", "M1"], choices=list(LABELS))
    p.add_argument("--step", type=int, default=69)
    p.add_argument("--out", default=str(OUT))
    a = p.parse_args()
    out = Path(a.out)
    enable_anim()
    algo = rp.load_algo()
    sc = rp.load_scenario(a.n, a.seed, a.suite)
    broken = set(sc["broken"][a.rho])
    out.mkdir(parents=True, exist_ok=True)
    info = dict(suite=a.suite, n=a.n, seed=a.seed, rho=a.rho, stream=a.stream, t0=sc["t0"], step=a.step,
                broken=sorted(broken), files={})
    for m in a.methods:
        _envs.clear()
        tr = trajectory(algo, sc, sorted(broken), m, a.stream)
        env = _envs[-1]
        last = sc["t0"] + len(tr["positions"]) - 1
        base = f"pogema_{a.suite}_N{a.n}_seed{a.seed:03d}_rho{a.rho}_s{a.stream}_{m}"
        frame = out / f"{base}_step{a.step}.svg"
        frame.write_text(svg(env, broken, AnimationConfig(static_frame_idx=min(a.step, last)), last))
        anim = out / f"{base}_anim.svg"
        anim.write_text(svg(env, broken, AnimationConfig(), last))
        k = min(a.step, last) - sc["t0"]
        at = sum(tr["positions"][k][i] == tr["goals"][i] for i in range(a.n) if i not in broken)
        info["files"][m] = dict(frame=os.path.relpath(frame, rp.ROOT), anim=os.path.relpath(anim, rp.ROOT),
                                last_step=last, at_goal=at)
    print(json.dumps(info))


if __name__ == "__main__":
    main()
