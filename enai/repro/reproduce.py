import argparse
import json
import os
import platform
import time
from pathlib import Path

from enai.base.upstream import ROOT, UPSTREAM, load_eval_config, register_maps, weights_path

os.environ["PYTHONPATH"] = os.pathsep.join([str(UPSTREAM), os.environ.get("PYTHONPATH", "")])

import torch
from pogema_toolbox.create_env import Environment
from pogema_toolbox.evaluator import evaluation
from pogema_toolbox.registry import ToolboxRegistry
from experiment_setup.create_env import create_eval_env
from mapf_gpt.inference import MAPFGPTInference, MAPFGPTInferenceConfig

SUBSET_KEY = {"01-random": "map_name", "02-mazes": "map_name", "03-warehouse": "seed", "05-puzzles": None}
DEFAULT_MODELS = {"01-random": ["6M"], "02-mazes": ["6M"], "03-warehouse": ["6M"], "05-puzzles": ["2M", "6M", "85M"]}


def build_config(folder, n, agents, start=0):
    cfg = load_eval_config(folder)
    cfg.pop("results_views", None)
    env = cfg["environment"]
    key = SUBSET_KEY[folder]
    if key and n:
        env[key]["grid_search"] = env[key]["grid_search"][start:start + n]
    if agents:
        env["num_agents"]["grid_search"] = agents
    return cfg


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--sets", nargs="+", default=list(SUBSET_KEY))
    p.add_argument("--n", type=int, default=32)
    p.add_argument("--start", type=int, default=0)
    p.add_argument("--agents", type=int, nargs="+", default=None)
    p.add_argument("--models", nargs="+", default=None)
    p.add_argument("--device", default="mps")
    p.add_argument("--num_process", type=int, default=2)
    p.add_argument("--out", default=str(ROOT / "results" / "reproduction" / "raw"))
    a = p.parse_args()

    register_maps()
    ToolboxRegistry.register_env("Environment", create_eval_env, Environment)
    ToolboxRegistry.register_algorithm("MAPF-GPT", MAPFGPTInference, MAPFGPTInferenceConfig)
    MAPFGPTInference.build()

    log = Path(a.out) / "runs.jsonl"
    log.parent.mkdir(parents=True, exist_ok=True)
    for folder in a.sets:
        for model in a.models or DEFAULT_MODELS[folder]:
            cfg = build_config(folder, a.n, a.agents, a.start)
            name = f"MAPF-GPT-{model}"
            cfg["algorithms"] = {name: dict(name="MAPF-GPT", path_to_weights=weights_path(model), device=a.device,
                                            parallel_backend="balanced_dask", num_process=a.num_process)}
            t = time.perf_counter()
            res = evaluation(cfg, eval_dir=Path(a.out) / folder)
            row = dict(set=folder, model=model, episodes=len(res), wall_s=time.perf_counter() - t,
                       subset_n=a.n if SUBSET_KEY[folder] else None, subset_start=a.start, subset_key=SUBSET_KEY[folder],
                       agents=cfg["environment"]["num_agents"]["grid_search"], device=a.device,
                       num_process=a.num_process, torch=torch.__version__, machine=platform.machine(),
                       finished=time.strftime("%Y-%m-%d %H:%M:%S"))
            with open(log, "a") as f:
                f.write(json.dumps(row) + "\n")
            print("RUN " + json.dumps(row), flush=True)


if __name__ == "__main__":
    main()
