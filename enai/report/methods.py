from enai.base.replay import continuation
from enai.method.ablations import run_ablation
from enai.method.belief import m1_global
from enai.method.m1 import m1_rough

LABELS = {"B1": "B1", "M1": "M1 static copy", "GN": "M1 no direction", "HD": "M1 hidden", "M1rough": "M1 (pilot)"}


def trajectory(algo, sc, broken, method, stream=0):
    if method == "B1":
        return continuation(algo, sc, broken, stream=stream)
    if method == "M1":
        return continuation(algo, sc, broken, on_t0=m1_global, stream=stream)
    if method == "M1rough":
        return continuation(algo, sc, broken, on_t0=m1_rough, stream=stream)
    return run_ablation(algo, sc, broken, method, stream)
