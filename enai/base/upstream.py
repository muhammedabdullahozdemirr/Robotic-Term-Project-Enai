import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
UPSTREAM = ROOT / "third_party" / "MAPF-GPT"
EVAL_CONFIGS = UPSTREAM / "eval_configs"
WEIGHTS = UPSTREAM / "weights"

if str(UPSTREAM) not in sys.path:
    sys.path.insert(0, str(UPSTREAM))


def weights_path(model):
    return str(WEIGHTS / f"MAPF-GPT-{model}.pt")


def register_maps():
    from pogema_toolbox.registry import ToolboxRegistry
    for maps_file in sorted(EVAL_CONFIGS.rglob("maps.yaml")):
        with open(maps_file) as f:
            ToolboxRegistry.register_maps(yaml.safe_load(f))


def load_eval_config(folder):
    with open(EVAL_CONFIGS / folder / f"{folder}.yaml") as f:
        return yaml.safe_load(f)
