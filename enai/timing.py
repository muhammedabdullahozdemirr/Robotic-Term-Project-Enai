import argparse
import json
import time

import torch

from enai.upstream import register_maps, weights_path
from pogema_toolbox.create_env import Environment
from pogema_toolbox.run_episode import run_episode
from experiment_setup.create_env import create_eval_env
from mapf_gpt.inference import MAPFGPTInference, MAPFGPTInferenceConfig


def make_env(map_name, num_agents, seed, max_steps):
    cfg = Environment(
        observation_type="MAPF",
        on_target="nothing",
        map_name=map_name,
        max_episode_steps=max_steps,
        num_agents=num_agents,
        seed=seed,
        obs_radius=5,
        collision_system="soft",
    )
    return create_eval_env(cfg)


def sync(device):
    if device == "mps":
        torch.mps.synchronize()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="6M")
    p.add_argument("--device", default="mps")
    p.add_argument("--map_name", default="validation-mazes-seed-000")
    p.add_argument("--num_agents", type=int, nargs="+", default=[32])
    p.add_argument("--reps", type=int, default=3)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--max_steps", type=int, default=128)
    p.add_argument("--threads", type=int, default=0)
    p.add_argument("--out", default=None)
    a = p.parse_args()

    if a.threads:
        torch.set_num_threads(a.threads)
    register_maps()
    algo = MAPFGPTInference(MAPFGPTInferenceConfig(path_to_weights=weights_path(a.model), device=a.device))

    rows = []
    for n in a.num_agents:
        run_episode(make_env(a.map_name, n, a.seed, a.max_steps), algo)
        if a.threads:
            torch.set_num_threads(a.threads)
        times = []
        for _ in range(a.reps):
            env = make_env(a.map_name, n, a.seed, a.max_steps)
            sync(a.device)
            t = time.perf_counter()
            res = run_episode(env, algo)
            sync(a.device)
            times.append(time.perf_counter() - t)
        row = dict(model=a.model, device=a.device, threads=torch.get_num_threads(), map=a.map_name,
                   num_agents=n, reps=a.reps, mean_s=sum(times) / len(times), min_s=min(times),
                   max_s=max(times), ep_length=res["ep_length"], CSR=res["CSR"],
                   ms_per_step=1000 * sum(times) / len(times) / res["ep_length"])
        rows.append(row)
        print(json.dumps(row), flush=True)

    if a.out:
        with open(a.out, "a") as f:
            for row in rows:
                f.write(json.dumps(row) + "\n")


if __name__ == "__main__":
    main()
