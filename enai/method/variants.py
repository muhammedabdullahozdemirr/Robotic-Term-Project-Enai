from collections import deque

import numpy as np

from enai.method.belief import BeliefObs
from enai.method.m1 import fault_grid
from enai.base.replay import positions

KINDS = ("LR", "GI", "LI")
MOVES = ((1, 0), (-1, 0), (0, 1), (0, -1))


def label(free):
    h, w = free.shape
    lab = np.zeros(free.shape, int)
    k = 0
    for x0, y0 in zip(*np.nonzero(free)):
        if lab[x0, y0]:
            continue
        k += 1
        lab[x0, y0] = k
        q = deque([(x0, y0)])
        while q:
            x, y = q.popleft()
            for dx, dy in MOVES:
                nx, ny = x + dx, y + dy
                if 0 <= nx < h and 0 <= ny < w and free[nx, ny] and not lab[nx, ny]:
                    lab[nx, ny] = k
                    q.append((nx, ny))
    return lab, k


class FastBelief(BeliefObs):
    def __init__(self, algo, obs, sc, gc=2):
        super().__init__(algo, obs, sc)
        self.labels, self.idle, self.gc, self.max_gens = {}, {}, gc, 0

    def _label(self, cells):
        if cells not in self.labels:
            if len(self.labels) > 4000:
                self.labels.clear()
            self.labels[cells] = label(fault_grid(self.static, cells) == 0)[0]
        return self.labels[cells]

    def set_belief(self, i, belief, pos):
        self.B[i] = dict(belief)
        cells = frozenset(c for c in self.B[i].values() if c != pos[i])
        self.key[i] = None
        if cells and self.gl[i] not in cells:
            lab = self._label(cells)
            if lab[pos[i]] > 0 and lab[pos[i]] == lab[self.gl[i]]:
                self.key[i] = cells
                self._gen(cells)

    def prepare(self, al, ob):
        out = super().prepare(al, ob)
        used = {k for k in self.key if k is not None}
        self.max_gens = max(self.max_gens, len(self.gens))
        for c in list(self.gens):
            self.idle[c] = 0 if c in used else self.idle.get(c, 0) + 1
            if self.idle[c] > self.gc:
                del self.gens[c], self.idle[c]
        return out


class Tracker:
    def __init__(self, kind, sc, broken, T=5, R=5):
        n = sc["n"]
        self.kind, self.T, self.R, self.n = kind, T, R, n
        self.local = kind in ("LR", "LI")
        self.t0, self.end = sc["t0"], sc["max_steps"]
        self.gl = np.asarray(sc["goals"])
        self.broken = np.zeros(n, bool)
        self.broken[list(broken)] = True
        self.healthy = ~self.broken
        self.prev = self.prev_win = None
        self.C = np.zeros((n, n) if self.local else n, int)
        self.REC = np.zeros((n, n), bool)
        self.CELL = np.zeros((n, n, 2), int)
        self.S = np.zeros(n, bool)
        self.P = None
        self.last = [dict() for _ in range(n)]
        self.events = []
        shape = (n, n) if self.local else n
        self.seenB = np.zeros(shape, bool)
        self.first_entry = np.full(shape, -1)
        self.first_det = np.full(shape, -1)
        self.ever_false = np.zeros(shape, bool)
        self.tp = self.npos = self.rnum = self.rden = self.fp_steps = self.false_adds = self.steps = 0

    def window(self, P):
        w = (np.abs(P[None, :, :] - P[:, None, :]) <= self.R).all(-1)
        np.fill_diagonal(w, False)
        return w

    def step(self, t, pos):
        P = np.asarray(pos, int)
        still = np.zeros(self.n, bool) if self.prev is None else \
            (P == self.prev).all(1) & (P != self.gl).any(1)
        if self.local:
            win = self.window(P)
            seen_cell = (np.abs(self.CELL - P[:, None, :]) <= self.R).all(-1)
            drop = self.REC & (P[None, :, :] != self.CELL).any(-1) & (seen_cell | win)
            self.REC &= ~drop
            if self.kind == "LI":
                pw = self.prev_win if self.prev_win is not None else np.zeros_like(win)
                self.C = np.where(win & pw & still[None, :], self.C + 1, 0)
                add = (self.C >= self.T) & ~self.REC
            else:
                add = win & self.broken[None, :] & ~self.REC if t >= self.t0 else np.zeros_like(win)
            self.REC |= add
            self.CELL[add] = np.broadcast_to(P[None, :, :], self.CELL.shape)[add]
            self.prev_win = win
            if t >= self.t0:
                self._metrics_local(t, win, add)
                self._log_local(t, add, drop)
        else:
            self.C = np.where(still, self.C + 1, 0)
            old = self.S
            self.S = self.C >= self.T
            if t >= self.t0:
                self._metrics_global(t, old)
        self.prev, self.P = P, P
        return self.changed() if t >= self.t0 else []

    def belief(self, i):
        if self.local:
            return {int(j): tuple(int(v) for v in self.CELL[i, j]) for j in np.flatnonzero(self.REC[i])}
        return {int(j): tuple(int(v) for v in self.P[j]) for j in np.flatnonzero(self.S)}

    def changed(self):
        out = []
        for i in range(self.n):
            b = self.belief(i)
            if b != self.last[i]:
                self.last[i] = b
                out.append(i)
        return out

    def _log_local(self, t, add, drop):
        for i, j in zip(*np.nonzero(add)):
            self.events.append((t, int(i), int(j), 1))
        for i, j in zip(*np.nonzero(drop)):
            self.events.append((t, int(i), int(j), -1))

    def _metrics_local(self, t, win, add):
        h, b = self.healthy, self.broken
        self.steps += 1
        new = win & b[None, :] & ~self.seenB
        self.first_entry[new] = t
        self.seenB |= win & b[None, :]
        S = self.REC
        Sh = S[h]
        self.tp += int((Sh & b[None, :]).sum())
        self.npos += int(Sh.sum())
        self.rnum += int((S & self.seenB)[h].sum())
        self.rden += int(self.seenB[h].sum())
        det = S & self.seenB & (self.first_det < 0)
        self.first_det[det] = t
        false = S & ~b[None, :]
        self.fp_steps += int(false[h].sum())
        self.false_adds += int((add & ~b[None, :])[h].sum())
        self.ever_false |= false

    def _metrics_global(self, t, old):
        b = self.broken
        self.steps += 1
        S = self.S
        self.tp += int((S & b).sum())
        self.npos += int(S.sum())
        self.rnum += int((S & b).sum())
        self.rden += int(b.sum())
        det = S & b & (self.first_det < 0)
        self.first_det[det] = t
        self.fp_steps += int((S & ~b).sum())
        self.false_adds += int((S & ~old & ~b).sum()) if t > self.t0 else int((S & ~b).sum())
        self.ever_false |= S & ~b
        for j in np.flatnonzero(S if t == self.t0 else S != old):
            self.events.append((t, -1, int(j), 1 if S[j] else -1))

    def summary(self):
        h, b = self.healthy, self.broken
        if self.local:
            pairs = np.argwhere(h[:, None] & b[None, :] & (self.first_entry >= 0))
            delay = [int(self.first_det[i, j] - self.first_entry[i, j]) if self.first_det[i, j] >= 0
                     else int(self.end - self.first_entry[i, j]) for i, j in pairs]
            suspected = self.ever_false[h].any(0)[h]
            holders = self.ever_false[h].any(1)
            undetected = int(sum(self.first_det[i, j] < 0 for i, j in pairs))
        else:
            delay = [int(self.first_det[j] - self.t0) if self.first_det[j] >= 0 else int(self.end - self.t0)
                     for j in np.flatnonzero(b)]
            suspected = self.ever_false[h]
            holders = None
            undetected = int((self.first_det[b] < 0).sum())
        return dict(kind=self.kind, T=self.T, R=self.R, steps=self.steps,
                    precision=self.tp / self.npos if self.npos else None,
                    recall=self.rnum / self.rden if self.rden else None,
                    tp=self.tp, npos=self.npos, rnum=self.rnum, rden=self.rden,
                    delay=delay, undetected=undetected,
                    false_adds=self.false_adds, fp_steps=self.fp_steps,
                    frac_healthy_suspected=float(suspected.mean()) if suspected.size else 0.0,
                    frac_holders=float(holders.mean()) if holders is not None and holders.size else None)


def variant_hook(kind, T=5, R=5, store=None, gc=2):
    def hook(algo, obs, sc, broken):
        tr = Tracker(kind, sc, broken, T, R)
        for t in range(sc["t0"]):
            tr.step(t, sc["positions"][t])
        fb = FastBelief(algo, obs, sc, gc)
        if store is not None:
            store.update(tracker=tr, belief=fb)
        clock = [sc["t0"]]

        def prepare(al, ob):
            pos = positions(ob)
            for i in tr.step(clock[0], pos):
                fb.set_belief(i, tr.belief(i), pos)
            for i in range(sc["n"]):
                if fb.key[i] is not None and pos[i] in fb.key[i]:
                    fb.set_belief(i, fb.B[i], pos)
            clock[0] += 1
            return fb.prepare(al, ob)
        return prepare
    return hook
