"""cpu_sched_sim.py - Single-core CPU scheduler simulator (FIFO, RR, MLFQ, CFS).

Time unit: 1 tick = 0.25 ms.  Threads are programs made of steps:
    ("cpu", k)    consume k ticks of CPU
    ("sleep", k)  leave the CPU for k ticks (I/O or think time)
    ("lock", f)   acquire mutex f (blocks if held; FIFO hand-off on unlock)
    ("unlock", f) release mutex f
Used (a) to demonstrate MLFQ and CFS behaviour and (b) to test whether a CPU
scheduling policy alone can prevent deadlock of the naive dining-philosophers code.
"""
import heapq, random
from collections import deque

READY, RUNNING, SLEEPING, BLOCKED = "READY", "RUNNING", "SLEEPING", "BLOCKED"
NICE0 = 1024
# Linux kernel prio_to_weight table (nice -20 .. +19)
PRIO_TO_WEIGHT = [88761, 71755, 56483, 46273, 36291, 29154, 23254, 18705, 14949, 11916,
                  9548, 7620, 6100, 4904, 3906, 3121, 2501, 1991, 1586, 1277,
                  1024, 820, 655, 526, 423, 335, 272, 215, 172, 137,
                  110, 87, 70, 56, 45, 36, 29, 23, 18, 15]


def weight_of(nice):
    return PRIO_TO_WEIGHT[nice + 20]


class Th:
    def __init__(self, tid, name, refill, weight=NICE0):
        self.id, self.name, self.refill, self.weight = tid, name, refill, weight
        self.steps = deque()
        self.state = READY
        self.vr = 0.0
        self.level = 0
        self.meals = 0
        self.cpu = 0
        self.wake_t = None
        self.lat = []


# ----------------------------------------------------------------- policies
class FIFO:
    name = "FIFO (non-preemptive)"

    def __init__(self):
        self.q = deque()

    def add(self, th, t, kind):
        self.q.append(th)

    def pick(self, t):
        return (self.q.popleft(), 10 ** 9) if self.q else (None, 0)

    def account(self, th, ran):
        pass

    def expire(self, th, t):
        self.q.append(th)

    def should_preempt(self, cur, t):
        return False

    def tick(self, t, threads):
        pass


class RR(FIFO):
    def __init__(self, quantum=8):
        super().__init__()
        self.quantum = quantum
        self.name = f"Round Robin (q={quantum})"

    def pick(self, t):
        return (self.q.popleft(), self.quantum) if self.q else (None, 0)


class MLFQ(FIFO):
    def __init__(self, quanta=(8, 16, 32), boost=400):
        self.quanta, self.boost, self.next_boost = list(quanta), boost, boost
        self.q = [deque() for _ in quanta]
        self.name = "MLFQ"

    def add(self, th, t, kind):
        if kind == "new":
            th.level = 0
        self.q[th.level].append(th)

    def pick(self, t):
        for l, dq in enumerate(self.q):
            if dq:
                return dq.popleft(), self.quanta[l]
        return None, 0

    def expire(self, th, t):                       # quantum used up -> demote
        th.level = min(th.level + 1, len(self.q) - 1)
        self.q[th.level].append(th)

    def should_preempt(self, cur, t):
        return any(self.q[l] for l in range(cur.level))

    def tick(self, t, threads):                    # periodic priority boost
        if self.boost and t >= self.next_boost:
            while t >= self.next_boost:
                self.next_boost += self.boost
            for dq in self.q:
                dq.clear()
            queued = [th for th in threads if th.state == READY]
            for th in threads:
                th.level = 0
            for th in queued:
                self.q[0].append(th)


class CFS(FIFO):
    def __init__(self, latency=24, min_gran=3, wakeup_gran=4):
        self.latency, self.min_gran, self.wakeup_gran = latency, min_gran, wakeup_gran
        self.heap, self.seq, self.total_w, self.min_vr = [], 0, 0, 0.0
        self.name = "CFS (vruntime)"

    def add(self, th, t, kind):
        if kind in ("new", "wake"):                # place_entity(): bounded sleeper credit
            th.vr = max(th.vr, self.min_vr - self.latency / 2)
        self.seq += 1
        heapq.heappush(self.heap, (th.vr, self.seq, th))
        self.total_w += th.weight

    def pick(self, t):
        if not self.heap:
            return None, 0
        _, _, th = heapq.heappop(self.heap)
        self.total_w -= th.weight
        share = self.latency * th.weight / (self.total_w + th.weight)
        slice_ = max(self.min_gran, int(round(share)))
        return th, slice_

    def account(self, th, ran):
        th.vr += ran * NICE0 / th.weight
        lo = min(th.vr, self.heap[0][0]) if self.heap else th.vr
        self.min_vr = max(self.min_vr, lo)

    def expire(self, th, t):
        self.add(th, t, "expired")

    def should_preempt(self, cur, t):
        return bool(self.heap) and self.heap[0][0] + self.wakeup_gran < cur.vr


# ------------------------------------------------------------------- engine
def simulate(policy, threads, T, record=False):
    """Run until time T or deadlock.  Returns dict(deadlock, t, timeline)."""
    owner, waitq = {}, {}
    sleepers, seq = [], 0
    timeline, seg = [], None
    for th in threads:
        th.refill(th)
        th.state = READY
        policy.add(th, 0, "new")
    t, cur, slice_left = 0, None, 0

    def close(end):
        nonlocal seg
        if record and seg is not None:
            timeline.append((seg[0], end, seg[1], seg[2], seg[3]))
        seg = None

    while t < T:
        policy.tick(t, threads)
        woke = False
        while sleepers and sleepers[0][0] <= t:
            _, _, th = heapq.heappop(sleepers)
            th.state = READY
            th.wake_t = t
            policy.add(th, t, "wake")
            woke = True
        if woke and cur is not None and policy.should_preempt(cur, t):
            close(t)
            cur.state = READY
            policy.add(cur, t, "preempted")
            cur = None
        if cur is None:
            cur, slice_left = policy.pick(t)
            if cur is None:
                close(t)
                if sleepers:
                    t = sleepers[0][0]
                    continue
                blocked = any(th.state == BLOCKED for th in threads)
                return dict(deadlock=blocked, t=t, timeline=timeline)
            cur.state = RUNNING
            if cur.wake_t is not None:
                cur.lat.append(t - cur.wake_t)
                cur.wake_t = None
        # execute one tick of the running thread
        while True:
            if not cur.steps:
                cur.refill(cur)
            op, arg = cur.steps[0]
            if op == "lock":
                if arg not in owner:
                    owner[arg] = cur
                    cur.steps.popleft()
                    continue
                waitq.setdefault(arg, deque()).append(cur)
                cur.state = BLOCKED
                close(t)
                cur = None
                break
            if op == "unlock":
                cur.steps.popleft()
                if cur.steps and cur.steps[0][0] == "meal":
                    cur.steps.popleft()
                    cur.meals += 1
                del owner[arg]
                q = waitq.get(arg)
                if q:
                    nxt = q.popleft()
                    owner[arg] = nxt
                    nxt.steps.popleft()            # its pending lock step is now satisfied
                    nxt.state = READY
                    nxt.wake_t = t
                    policy.add(nxt, t, "wake")
                    woke = True
                continue
            if op == "sleep":
                cur.steps.popleft()
                cur.state = SLEEPING
                seq += 1
                heapq.heappush(sleepers, (t + arg, seq, cur))
                close(t)
                cur = None
                break
            if op == "cpu":
                if record and (seg is None or seg[1] != cur.id):
                    close(t)
                    seg = (t, cur.id, cur.level, cur.vr)
                cur.steps[0] = ("cpu", arg - 1)
                if arg - 1 == 0:
                    cur.steps.popleft()
                cur.cpu += 1
                policy.account(cur, 1)
                t += 1
                slice_left -= 1
                break
        if cur is not None and slice_left <= 0:
            close(t)
            cur.state = READY
            policy.expire(cur, t)
            cur = None
        elif woke and cur is not None and policy.should_preempt(cur, t):
            close(t)
            cur.state = READY
            policy.add(cur, t, "preempted")
            cur = None
    close(t)
    return dict(deadlock=False, t=t, timeline=timeline)


# ------------------------------------------------- dining philosophers on CPU
def philosopher_refill(n, window_max, order="naive", eat=(6, 20), think=(10, 60)):
    def refill(th):
        rng = th.rng
        l, r = th.id, (th.id + 1) % n
        first, second = (min(l, r), max(l, r)) if order == "hier" else (l, r)
        w = rng.randint(min(1, window_max), window_max) if window_max > 0 else 0
        steps = [("lock", first)]
        if w:
            steps.append(("cpu", w))
        steps += [("lock", second), ("cpu", rng.randint(*eat)),
                  ("unlock", first), ("unlock", second), ("meal", 0),
                  ("sleep", rng.randint(*think))]
        # 'meal' marker handled inside unlock: put it right after the first unlock
        th.steps = deque(steps)
    return refill


def run_philosophers(policy, n=5, T=20000, seed=1, window_max=6, order="naive",
                     eat=(6, 20), think=(10, 60)):
    refill = philosopher_refill(n, window_max, order, eat, think)
    threads = []
    for i in range(n):
        th = Th(i, f"P{i}", refill)
        th.rng = random.Random(seed * 100 + i)
        threads.append(th)
    res = simulate(policy, threads, T)
    res["meals"] = [th.meals for th in threads]
    return res
