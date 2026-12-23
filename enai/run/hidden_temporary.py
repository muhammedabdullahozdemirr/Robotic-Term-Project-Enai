import time

import enai.run.core as cr

DURATION = 20
TEMP = {"TB1": None, "TM1": False, "THD": True}
HIDDEN = {"LRH": "LR", "GIH": "GI"}


def run_job(job):
    from enai.method.tokens_hidden import temporary_hook, variant_hook_hidden
    from enai.method.m1 import robot_classes
    from enai.run.runner import episode_metrics
    from enai.base.replay import continuation, load_scenario
    from enai.method.temporary import continuation_temp, temp_metrics
    n, seed, rho, feas, methods, suite, stream, T, R = job
    sc = load_scenario(n, seed, suite)
    broken = sc["broken"][rho] if float(rho) > 0 else []
    rows, det = [], []
    for method in methods:
        t = time.perf_counter()
        store = {}
        if method in TEMP:
            hook = None if TEMP[method] is None else temporary_hook(DURATION, TEMP[method])
            traj = continuation_temp(cr._algo, sc, broken, DURATION, on_t0=hook, stream=stream)
        else:
            hook = variant_hook_hidden(HIDDEN[method], T, R, store)
            traj = continuation(cr._algo, sc, broken, on_t0=hook, stream=stream)
        wall = time.perf_counter() - t
        row = dict(suite=suite, stream=stream, n=n, seed=seed, rho=rho, method=method, t0=sc["t0"], k=len(broken),
                   wall_s=round(wall, 2), step_s=round(wall / max(1, len(traj["chosen"])), 4),
                   certified=feas["certified"], reason=feas["reason"])
        if method in TEMP:
            row |= dict(d=DURATION) | temp_metrics(traj, sc)
        else:
            cls = robot_classes(traj["obstacles"], traj["positions"][0], traj["goals"], broken)
            row |= episode_metrics(traj, sc, broken, cls)
            row["detect"] = store["tracker"].summary()
            det.append(dict(suite=suite, stream=stream, n=n, seed=seed, rho=rho, method=method,
                            events=store["tracker"].events))
        rows.append(row)
    return rows, det


cr.run_job = run_job

if __name__ == "__main__":
    cr.main()
