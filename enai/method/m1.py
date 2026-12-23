from collections import deque

import numpy as np

from enai.base.replay import goals, positions

MOVES = [(-1, 0), (1, 0), (0, -1), (0, 1)]


def bfs(grid, src):
    h, w = grid.shape
    dist = np.full(grid.shape, -1)
    if grid[src]:
        return dist
    dist[src] = 0
    q = deque([src])
    while q:
        x, y = q.popleft()
        for dx, dy in MOVES:
            nx, ny = x + dx, y + dy
            if 0 <= nx < h and 0 <= ny < w and not grid[nx, ny] and dist[nx, ny] < 0:
                dist[nx, ny] = dist[x, y] + 1
                q.append((nx, ny))
    return dist


def fault_grid(static, cells):
    g = np.array(static, dtype=int)
    for c in cells:
        g[c] = 1
    return g


def robot_classes(static, pos_t0, gl, broken):
    broken = set(broken)
    cells = {pos_t0[b] for b in broken}
    g = fault_grid(static, cells)
    out = {}
    for i in range(len(pos_t0)):
        if i in broken:
            out[i] = "broken"
        elif gl[i] in cells:
            out[i] = "goal_occupied"
        elif bfs(g, pos_t0[i])[gl[i]] < 0:
            out[i] = "disconnected"
        else:
            out[i] = "reachable"
    return out


def m1_rough(algo, obs, sc, broken):
    t0, hist = sc["t0"], algo.cfg.num_previous_actions
    static = np.asarray(obs[0]["global_obstacles"], dtype=int)
    gl = goals(obs)
    cls = robot_classes(static, positions(obs), gl, broken)
    use_static = [cls[i] in ("goal_occupied", "disconnected") for i in range(len(gl))]
    grid = fault_grid(static, [positions(obs)[b] for b in broken])
    gen = algo._ObservationGenerator(grid.tolist(), algo.input_parameters)
    start = max(0, t0 - hist)
    gen.create_agents(sc["positions"][start], gl)
    for t in range(start, t0):
        gen.update_agents(sc["positions"][t], gl, sc["actions"][t - 1] if t >= 1 else [-1] * len(gl))

    def prepare(al, ob):
        base = al._prepare_inputs(0, ob)
        gen.update_agents(positions(ob), goals(ob), al._last_actions[0])
        fault = gen.generate_observations()
        return [b if s else f for b, f, s in zip(base, fault, use_static)]

    return prepare
