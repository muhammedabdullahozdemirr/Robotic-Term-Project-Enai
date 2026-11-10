import argparse
import json
import os
import time

from enai.upstream import UPSTREAM, load_eval_config, register_maps, weights_path

os.environ["PYTHONPATH"] = os.pathsep.join([str(UPSTREAM), os.environ.get("PYTHONPATH", "")])

from pogema_toolbox.create_env import Environment
from pogema_toolbox.evaluator import evaluation
from pogema_toolbox.registry import ToolboxRegistry
from experiment_setup.create_env import create_eval_env
from mapf_gpt.inference import MAPFGPTInference, MAPFGPTInferenceConfig


def parse_variant(s):
    backend, device, n = s.split(":")
    return backend, device, int(n)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--folder", default="02-mazes")
    p.add_argument("--model", default="6M")
    p.add_argument("--num_maps", type=int, default=8)
    p.add_argument("--num_agents", type=int, nargs="+", default=[32, 64])
    p.add_argument("--variants", nargs="+", required=True, help="backend:device:n, n = num_process or batch_size")
    p.add_argument("--out", default=None)
    a = p.parse_args()

    register_maps()
    ToolboxRegistry.register_env("Environment", create_eval_env, Environment)
    ToolboxRegistry.register_algorithm("MAPF-GPT", MAPFGPTInference, MAPFGPTInferenceConfig)
    MAPFGPTInference.build()

    base = load_eval_config(a.folder)
    env = base["environment"]
    if isinstance(env.get("map_name"), dict):
        env["map_name"]["grid_search"] = env["map_name"]["grid_search"][: a.num_maps]
    else:
        env["seed"]["grid_search"] = env["seed"]["grid_search"][: a.num_maps]
    env["num_agents"]["grid_search"] = a.num_agents
    base.pop("results_views", None)

    for v in a.variants:
        backend, device, n = parse_variant(v)
        algo = dict(name="MAPF-GPT", path_to_weights=weights_path(a.model), device=device, parallel_backend=backend)
        algo["batch_size" if backend == "batched" else "num_process"] = n
        cfg = dict(base, algorithms={f"{a.model}-{v}": algo})
        t = time.perf_counter()
        res = evaluation(cfg)
        wall = time.perf_counter() - t
        csr = [r["metrics"]["CSR"] for r in res]
        row = dict(folder=a.folder, model=a.model, variant=v, episodes=len(res), wall_s=wall,
                   s_per_episode=wall / len(res), CSR=sum(csr) / len(csr))
        print("RESULT " + json.dumps(row), flush=True)
        if a.out:
            with open(a.out, "a") as f:
                f.write(json.dumps(row) + "\n")


if __name__ == "__main__":
    main()
