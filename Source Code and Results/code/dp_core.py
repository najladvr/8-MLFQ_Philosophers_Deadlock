"""dp_core.py - Arbitration policies for the Dining Philosophers Problem.

Pure decision logic (no threads, no clocks).  The same classes are used by the
discrete-event simulator (virtual time) and by the multi-threaded demo (wall
clock), so both experiments exercise *identical* policy code.

Philosopher p uses fork p (left) and fork (p+1) mod n (right).
All arbiters here acquire BOTH forks atomically (no hold-and-wait).
"""
THINKING, HUNGRY, EATING = "T", "H", "E"


def forks_of(p, n):
    return p, (p + 1) % n


class Arbiter:
    """Base class: atomic two-fork grants, ordered by key()."""
    name = "base"

    def __init__(self, n, reserve=True, strict=False):
        self.n = n
        self.reserve = reserve      # reserve forks of blocked higher-precedence waiters
        self.strict = strict        # stop scanning at first non-grantable waiter
        self.state = [THINKING] * n
        self.req_time = [0.0] * n
        self.held = [False] * n

    # ---- hooks -----------------------------------------------------------
    def key(self, p, now):
        return (self.req_time[p], p)

    def on_request(self, p, now):
        pass

    def on_finish(self, p, now, dur):
        pass

    def tick(self, now):
        pass

    # ---- public API ------------------------------------------------------
    def request(self, p, now):
        self.tick(now)
        self.state[p] = HUNGRY
        self.req_time[p] = now
        self.on_request(p, now)
        return self.scan(now)

    def finish(self, p, now, dur):
        a, b = forks_of(p, self.n)
        self.held[a] = self.held[b] = False
        self.state[p] = THINKING
        self.on_finish(p, now, dur)
        self.tick(now)
        return self.scan(now)

    def scan(self, now):
        granted, reserved = [], set()
        waiting = [p for p in range(self.n) if self.state[p] == HUNGRY]
        waiting.sort(key=lambda p: self.key(p, now))
        for p in waiting:
            a, b = forks_of(p, self.n)
            free = not self.held[a] and not self.held[b]
            blocked_by_res = self.reserve and (a in reserved or b in reserved)
            if free and not blocked_by_res:
                self.held[a] = self.held[b] = True
                self.state[p] = EATING
                granted.append(p)
            else:
                if self.strict:
                    break
                if self.reserve:
                    reserved.update((a, b))
        return granted


class FIFOArbiter(Arbiter):
    """Arrival-order precedence.  reserve=False -> 'greedy bypass' policy."""
    name = "fifo"


class CFSArbiter(Arbiter):
    """CFS-inspired: precedence = smallest virtual runtime (weighted eating time)."""
    name = "cfs"

    def __init__(self, n, weights=None, credit=3.0, **kw):
        super().__init__(n, **kw)
        self.weights = weights or [1024] * n
        self.vr = [0.0] * n
        self.min_vr = 0.0
        self.credit = credit        # sleeper credit (CFS: latency/2)

    def _update_min(self):
        act = [self.vr[p] for p in range(self.n) if self.state[p] in (HUNGRY, EATING)]
        if act:
            self.min_vr = max(self.min_vr, min(act))

    def on_request(self, p, now):
        self.vr[p] = max(self.vr[p], self.min_vr - self.credit)

    def on_finish(self, p, now, dur):
        self.vr[p] += dur * 1024.0 / self.weights[p]
        self._update_min()

    def key(self, p, now):
        return (self.vr[p], self.req_time[p], p)


class MLFQArbiter(Arbiter):
    """MLFQ-DP: multi-level feedback over *resource consumption* (eating time)."""
    name = "mlfq"

    def __init__(self, n, allot=(4.0, 8.0, 16.0), boost=200.0, age=None, **kw):
        super().__init__(n, **kw)
        self.allot = list(allot)
        self.K = len(self.allot)
        self.level = [0] * n
        self.used = [0.0] * n
        self.boost = boost
        self.next_boost = boost if boost else None
        self.age = age

    def tick(self, now):
        if self.boost:
            while now >= self.next_boost:           # Rule 5: periodic priority boost
                self.level = [0] * self.n
                self.used = [0.0] * self.n
                self.next_boost += self.boost
        if self.age is not None:                    # optional per-waiter aging
            for p in range(self.n):
                if self.state[p] == HUNGRY and now - self.req_time[p] >= self.age:
                    self.level[p] = 0

    def on_finish(self, p, now, dur):               # Rule 4: demote when allotment used
        self.used[p] += dur
        if self.used[p] >= self.allot[self.level[p]]:
            self.level[p] = min(self.level[p] + 1, self.K - 1)
            self.used[p] = 0.0

    def key(self, p, now):
        return (self.level[p], self.req_time[p], p)
