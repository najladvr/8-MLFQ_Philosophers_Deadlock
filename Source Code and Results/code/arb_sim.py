"""arb_sim.py - Discrete-event simulator for fork-arbitration strategies."""
import heapq, random, statistics
from collections import deque
from dp_core import *


class ForkLevel:
    """Fork-by-fork acquisition (hold-and-wait).  order: 'naive' | 'hier'; cap: room limit."""

    def __init__(self, n, order="naive", cap=None, window=(0.1, 1.0), seed=0):
        self.n, self.order, self.cap, self.window = n, order, cap, window
        self.owner = [None] * n
        self.fq = [deque() for _ in range(n)]
        self.inroom, self.roomq = 0, deque()
        self.rng = random.Random(seed * 7919 + 13)
        self.sim = None

    def order_of(self, p):
        l, r = p, (p + 1) % self.n
        return (min(l, r), max(l, r)) if self.order == "hier" else (l, r)

    def request(self, p, t):
        if self.cap is not None:
            if self.inroom >= self.cap:
                self.roomq.append(p)
                return []
            self.inroom += 1
        return self._first(p, t)

    def _first(self, p, t):
        f, _ = self.order_of(p)
        if self.owner[f] is None:
            self.owner[f] = p
            self.sim.push(t + self.rng.uniform(*self.window), "second", p)
        else:
            self.fq[f].append((p, 1))
        return []

    def second(self, p, t):
        _, s = self.order_of(p)
        if self.owner[s] is None:
            self.owner[s] = p
            return [p]
        self.fq[s].append((p, 2))
        return []

    def finish(self, p, t, dur):
        granted = []
        for f in self.order_of(p):
            self.owner[f] = None
            if self.fq[f]:
                q, stage = self.fq[f].popleft()
                self.owner[f] = q
                if stage == 1:
                    self.sim.push(t + self.rng.uniform(*self.window), "second", q)
                else:
                    granted.append(q)
        if self.cap is not None:
            self.inroom -= 1
            if self.roomq:
                q = self.roomq.popleft()
                self.inroom += 1
                granted += self._first(q, t)
        return granted


def make_profile(n, kind):
    """(think_lo, think_hi, eat_lo, eat_hi) per philosopher.
    uniform     : everybody identical
    skewed      : the two neighbours of philosopher 0 are 'greedy' (almost no thinking, long meals)
    adversarial : deterministic, staggered neighbours (1 and n-1) that are never idle together;
                  all other philosophers think for a long time (used to expose starvation)."""
    if kind == "uniform":
        return [(0.3, 1.5, 1.0, 3.0)] * n
    if kind == "skewed":
        g = {1, n - 1}
        return [(0.0, 0.1, 2.0, 4.0) if i in g else (0.5, 2.0, 1.0, 3.0) for i in range(n)]
    prof = []
    for i in range(n):
        if i in (1, n - 1):
            prof.append((0.01, 0.01, 2.0, 2.0))
        elif i == 0:
            prof.append((0.5, 0.5, 1.0, 1.0))
        else:
            prof.append((1e9, 1e9, 1.0, 1.0))
    return prof


def make_offsets(n, kind):
    off = [0.0] * n
    if kind == "adversarial":
        off[n - 1] = 1.0           # stagger the second greedy neighbour by half a meal
        off[0] = 0.2               # philosopher 0 becomes hungry while neighbours are busy
    return off


class Sim:
    def __init__(self, strat, n, T, seed, profile, offsets=None):
        self.strat, self.n, self.T = strat, n, T
        self.offsets = offsets or [0.0] * n
        if hasattr(strat, "sim"):
            strat.sim = self
        self.rng = [random.Random(seed * 1000 + i) for i in range(n)]
        self.prof = profile
        self.heap, self.seq = [], 0
        self.state = [THINKING] * n
        self.req = [0.0] * n
        self.cur_dur = [0.0] * n
        self.meals = [0] * n
        self.waits = [[] for _ in range(n)]
        self.log = []
        self.deadlock_at = None

    def push(self, t, kind, p):
        self.seq += 1
        heapq.heappush(self.heap, (t, self.seq, kind, p))

    def start_eat(self, p, t):
        self.state[p] = EATING
        self.waits[p].append(t - self.req[p])
        lo, hi = self.prof[p][2:]
        d = self.rng[p].uniform(lo, hi)
        self.cur_dur[p] = d
        self.log.append((p, t, t + d))
        self.push(t + d, "eat_end", p)

    def think(self, p):
        lo, hi = self.prof[p][:2]
        return self.rng[p].uniform(lo, hi)

    def run(self):
        for p in range(self.n):
            self.push(self.offsets[p] + self.think(p), "think_end", p)
        t = 0.0
        while self.heap:
            t, _, kind, p = heapq.heappop(self.heap)
            if t > self.T:
                break
            if kind == "think_end":
                self.state[p] = HUNGRY
                self.req[p] = t
                g = self.strat.request(p, t)
            elif kind == "second":
                g = self.strat.second(p, t)
            else:
                self.meals[p] += 1
                self.state[p] = THINKING
                g = self.strat.finish(p, t, self.cur_dur[p])
                self.push(t + self.think(p), "think_end", p)
            for q in g:
                self.start_eat(q, t)
        else:
            if any(s == HUNGRY for s in self.state):
                self.deadlock_at = t
        return self.result(t)

    def result(self, t_end):
        allw = [w for ws in self.waits for w in ws]
        pending = [(self.T - self.req[p]) if self.deadlock_at is None else 0.0
                   for p in range(self.n) if self.state[p] == HUNGRY]
        p0_pending = (self.T - self.req[0]) if (self.state[0] == HUNGRY and self.deadlock_at is None) else 0.0
        allw_with_pending = allw + pending
        m = self.meals
        tot = sum(m)
        horizon = self.deadlock_at if self.deadlock_at is not None else self.T
        jain = (tot ** 2) / (self.n * sum(x * x for x in m)) if tot else 0.0
        mean = tot / self.n
        allw_sorted = sorted(allw)
        p99 = allw_sorted[int(0.99 * (len(allw_sorted) - 1))] if allw else 0.0
        return dict(deadlock=self.deadlock_at is not None, deadlock_at=self.deadlock_at,
                    meals=list(m), total=tot, throughput=tot / horizon if horizon else 0.0,
                    max_wait=max(allw_with_pending) if allw_with_pending else 0.0, p99_wait=p99,
                    mean_wait=statistics.fmean(allw) if allw else 0.0,
                    jain=jain, min_share=(min(m) / mean) if mean else 0.0,
                    max_wait_p0=max(self.waits[0] + [p0_pending]) if self.waits[0] else p0_pending)


STRATS = {
    "Naive (left-then-right)": lambda n, s: ForkLevel(n, "naive", seed=s),
    "Resource hierarchy":      lambda n, s: ForkLevel(n, "hier", seed=s),
    "Room limit (N-1)":        lambda n, s: ForkLevel(n, "naive", cap=n - 1, seed=s),
    "Atomic greedy (bypass)":  lambda n, s: FIFOArbiter(n, reserve=False),
    "Atomic strict FIFO":      lambda n, s: FIFOArbiter(n, reserve=True, strict=True),
    "Conflict-aware FIFO":     lambda n, s: FIFOArbiter(n, reserve=True),
    "CFS-DP (vruntime)":       lambda n, s: CFSArbiter(n),
    "MLFQ-DP (proposed)":      lambda n, s: MLFQArbiter(n),
}


def run_one(name_or_factory, n=5, T=5000.0, seed=1, profile="skewed"):
    f = STRATS[name_or_factory] if isinstance(name_or_factory, str) else name_or_factory
    sim = Sim(f(n, seed), n, T, seed, make_profile(n, profile), make_offsets(n, profile))
    res = sim.run()
    return res, sim


if __name__ == "__main__":
    for name in STRATS:
        r, _ = run_one(name, seed=1)
        print(f"{name:26s} dl={r['deadlock']!s:5} meals={r['meals']} maxwait={r['max_wait']:.1f} jain={r['jain']:.3f}")
