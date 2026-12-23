import json

import numpy as np
import torch

from enai.base.replay import ROOT, load_algo, make_env

C2G, BLOCK, NA, HIST = 121, 10, 13, 5
ACTS = list(range(45, 50))
PAD = 66
OUT = ROOT / "results" / "history_test"


def collect(n=48, map_name="validation-mazes-seed-000", steps=(30, 34), count=200):
    algo = load_algo("6M", "mps")
    algo.reset_states()
    env, obs = make_env(n, 0, map_name=map_name)
    rec = []
    for t in range(steps[1] + 1):
        inputs = algo._prepare_inputs(0, obs)
        if t >= steps[0]:
            rec.extend(inputs)
        acts = algo._forward_batch(inputs)
        algo._last_actions[0] = list(acts)
        obs, *_ = env.step(acts)
    return np.array(rec[:count])


def perturb(x, kind, rng, vocab):
    y = x.copy()
    if kind == "history":
        for a in range(NA):
            s = C2G + a * BLOCK + 4
            real = y[:, s] != PAD
            y[real, s:s + HIST] = rng.choice(ACTS, size=(real.sum(), HIST))
    else:
        y[:, :C2G] = rng.choice(vocab, size=(len(y), C2G))
    return y


def probs(net, x):
    with torch.no_grad():
        return torch.softmax(net(torch.tensor(x, device="mps"))[0][:, -1, :5].float().cpu(), -1).numpy()


def main(draws=5):
    x = collect()
    vocab = sorted(set(x[:, :C2G].flatten().tolist()))
    out = dict(n_obs=len(x), source="Mazes map 000, 48 agents, steps 30-34, 6M rollout", draws=draws, c2g_vocab=vocab,
               history_vocab=ACTS, models={})
    for model in ("6M", "2M"):
        net = load_algo(model, "mps").net
        p0 = probs(net, x)
        res = {}
        for kind in ("history", "cost2go"):
            kl, flip = [], []
            for d in range(draws):
                p1 = probs(net, perturb(x, kind, np.random.default_rng(d), vocab))
                kl.append(float(np.mean(np.sum(p0 * (np.log(p0 + 1e-12) - np.log(p1 + 1e-12)), 1))))
                flip.append(float(np.mean(p0.argmax(1) != p1.argmax(1))))
            res[kind] = dict(kl_mean=float(np.mean(kl)), kl_draws=kl, argmax_changed=float(np.mean(flip)),
                             argmax_draws=flip)
        out["models"][model] = res
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "history_test.json").write_text(json.dumps(out, indent=1))
    print(json.dumps({m: {k: (round(v["kl_mean"], 4), round(v["argmax_changed"], 3)) for k, v in r.items()}
                      for m, r in out["models"].items()}))


if __name__ == "__main__":
    main()
