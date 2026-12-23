import argparse
import json
import time
from multiprocessing import get_context

import numpy as np
import torch

from enai.base.replay import ROOT, goals, load_algo, make_env, positions, reseed_for

OUT = ROOT / "results" / "repro_check"


def episode(algo, n, seed, stream=0, record_step=None):
    algo.reset_states()
    if stream:
        algo.torch_generator.manual_seed(reseed_for(n, seed, stream))
    env, obs = make_env(n, seed)
    rec, orig = [], algo._forward_batch
    step, t = 0, time.perf_counter()
    while True:
        if record_step is not None and step in (record_step, record_step + 1):
            algo._forward_batch = lambda x: (rec.append(list(x)), orig(x))[1]
        else:
            algo._forward_batch = orig
        obs, _, term, trunc, _ = env.step(algo.act(obs))
        step += 1
        if all(term) or all(trunc):
            break
    at = [p == g for p, g in zip(positions(obs), goals(obs))]
    res = dict(n=n, seed=seed, stream=stream, CSR=float(all(at)), ISR=float(np.mean(at)), ep_length=step,
               wall_s=round(time.perf_counter() - t, 1))
    return (res, [x for r in rec for x in r]) if record_step is not None else res


def devcheck(a):
    mps, cpu = load_algo("6M", "mps"), load_algo("6M", "cpu")
    res, inputs = episode(mps, 192, 0, record_step=60)
    inputs = inputs[:200]
    with torch.no_grad():
        lm = mps.net(torch.tensor(inputs, device="mps"))[0][:, -1, :5].float().cpu()
        lc = cpu.net(torch.tensor(inputs))[0][:, -1, :5].float()
    pm, pc = torch.softmax(lm, -1), torch.softmax(lc, -1)
    ent = -(pc * pc.clamp_min(1e-12).log()).sum(-1)
    idx = ent.argsort(descending=True)[:5].tolist()
    samp = []
    for i in idx:
        p = pc[i].double()
        freq = {}
        for dev in ("mps", "cpu"):
            g = torch.Generator(device=dev)
            g.manual_seed(0)
            x = torch.multinomial(p.float().to(dev).expand(a.draws // 1000, 5).contiguous(), 1000, replacement=True,
                                  generator=g).flatten().cpu()
            freq[dev] = (torch.bincount(x, minlength=5).double() / x.numel())
        se = torch.sqrt(p * (1 - p) / a.draws)
        samp.append(dict(obs=i, p=p.tolist(), mps=freq["mps"].tolist(), cpu=freq["cpu"].tolist(),
                         max_diff_mps_cpu=float((freq["mps"] - freq["cpu"]).abs().max()),
                         max_z_mps=float(((freq["mps"] - p) / se).abs().max()),
                         max_z_cpu=float(((freq["cpu"] - p) / se).abs().max())))
    out = dict(episode_mps=res, n_obs=len(inputs),
               max_abs_logit_diff=float((lm - lc).abs().max()),
               argmax_changed=int((lm.argmax(-1) != lc.argmax(-1)).sum()),
               max_abs_prob_diff=float((pm - pc).abs().max()),
               mean_abs_prob_diff=float((pm - pc).abs().mean()),
               draws=a.draws, sampling=samp)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "devcheck.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


_algo = None


def _init(device, threads):
    global _algo
    torch.set_num_threads(threads)
    _algo = load_algo("6M", device)


def _job(args):
    return episode(_algo, *args)


def run(a):
    path = OUT / f"{a.tag}.jsonl"
    OUT.mkdir(parents=True, exist_ok=True)
    done = set()
    if path.exists():
        done = {(r["n"], r["seed"], r["stream"]) for r in map(json.loads, open(path))}
    jobs = [(n, s, k) for n in a.agents for k in a.streams for s in a.seeds if (n, s, k) not in done]
    with get_context("spawn").Pool(a.workers, initializer=_init, initargs=(a.device, a.threads)) as pool:
        for r in pool.imap_unordered(_job, jobs):
            r["device"] = a.device
            with open(path, "a") as f:
                f.write(json.dumps(r) + "\n")
            print(json.dumps(r), flush=True)


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("devcheck")
    d.add_argument("--draws", type=int, default=100000)
    r = sub.add_parser("run")
    r.add_argument("--tag", required=True)
    r.add_argument("--device", default="cpu")
    r.add_argument("--agents", type=int, nargs="+", default=[192])
    r.add_argument("--seeds", type=int, nargs="+", default=list(range(16)))
    r.add_argument("--streams", type=int, nargs="+", default=[0])
    r.add_argument("--workers", type=int, default=2)
    r.add_argument("--threads", type=int, default=4)
    a = p.parse_args()
    devcheck(a) if a.cmd == "devcheck" else run(a)


if __name__ == "__main__":
    main()
