"""dining_threads.py - Real multi-threaded Dining Philosophers with four strategies.

    python3 dining_threads.py [seconds]

Strategies: naive (deadlock-prone), hier (resource hierarchy), greedy (atomic, bypass allowed),
            mlfq (proposed MLFQ-DP arbiter, uses dp_core.MLFQArbiter with wall-clock time).
All durations are in milliseconds of wall-clock time.
"""
import random, sys, threading, time
from dp_core import FIFOArbiter, MLFQArbiter

N = 5
GREEDY = {1, N - 1}


FORCED = False


def durations(p, rng):
    """(think_ms, eat_ms): philosophers 1 and N-1 are greedy neighbours of philosopher 0."""
    if FORCED:                      # synchronised hunger: everybody gets hungry within 5 ms
        return rng.uniform(0, 5), rng.uniform(20, 60)
    if p in GREEDY:
        return rng.uniform(0, 2), rng.uniform(40, 80)
    return rng.uniform(10, 40), rng.uniform(20, 60)


class ThreadedArbiter:
    """Wraps a pure-logic arbiter with a Condition variable (the 'waiter')."""
    def __init__(self, core, t0):
        self.core, self.t0 = core, t0
        self.cv, self.granted = threading.Condition(), set()

    def now(self):
        return (time.monotonic() - self.t0) * 1000.0

    def acquire(self, p):
        with self.cv:
            self.granted.update(self.core.request(p, self.now()))
            self.cv.notify_all()
            while p not in self.granted:
                self.cv.wait()
            self.granted.discard(p)

    def release(self, p, eat_ms):
        with self.cv:
            self.granted.update(self.core.finish(p, self.now(), eat_ms))
            self.cv.notify_all()


class Table:
    def __init__(self, strategy, seconds, seed):
        self.strategy, self.seconds, self.seed = strategy, seconds, seed
        self.t0 = time.monotonic()
        self.stop = threading.Event()
        self.meals = [0] * N
        self.waits = [[] for _ in range(N)]
        self.status = ["thinking"] * N
        self.log = []
        self.forks = [threading.Lock() for _ in range(N)]
        if strategy == "greedy":
            self.arb = ThreadedArbiter(FIFOArbiter(N, reserve=False), self.t0)
        elif strategy == "mlfq":
            core = MLFQArbiter(N, allot=(80, 160, 320), boost=1000.0)
            self.arb = ThreadedArbiter(core, self.t0)

    def stamp(self):
        return (time.monotonic() - self.t0) * 1000.0

    def philosopher(self, p):
        rng = random.Random(self.seed * 100 + p)
        left, right = p, (p + 1) % N
        first, second = left, right
        if self.strategy == "hier":
            first, second = min(left, right), max(left, right)
        while not self.stop.is_set():
            think, eat = durations(p, rng)
            time.sleep(think / 1000.0)
            t_req = self.stamp()
            self.status[p] = "hungry"
            if self.strategy in ("naive", "hier"):
                self.forks[first].acquire()
                self.status[p] = f"holds fork {first}, waits fork {second}"
                window = rng.uniform(50, 100) if FORCED else rng.uniform(5, 20)
                time.sleep(window / 1000.0)      # gap between the two acquisitions
                self.forks[second].acquire()
            else:
                self.arb.acquire(p)
            t_eat = self.stamp()
            self.status[p] = "eating"
            self.waits[p].append(t_eat - t_req)
            if len(self.log) < 14 and self.strategy == "mlfq":
                w = t_eat - t_req
                self.log.append(f"[{t_eat:8.1f} ms] P{p} starts eating (waited {w:6.1f} ms)")
            time.sleep(eat / 1000.0)
            self.meals[p] += 1
            if self.strategy in ("naive", "hier"):
                self.forks[second].release(); self.forks[first].release()
            else:
                self.arb.release(p, eat)
            self.status[p] = "thinking"

    def run(self):
        ths = [threading.Thread(target=self.philosopher, args=(p,), daemon=True)
               for p in range(N)]
        for t in ths:
            t.start()
        last, last_change, deadlocked = 0, time.monotonic(), False
        while time.monotonic() - self.t0 < self.seconds:
            time.sleep(0.05)
            tot = sum(self.meals)
            if tot != last:
                last, last_change = tot, time.monotonic()
            elif (time.monotonic() - last_change > 1.0
                  and all(s.startswith("holds") for s in self.status)):
                deadlocked = True
                break
        self.stop.set()
        return deadlocked


def report(strategy, seconds, seed=1):
    tb = Table(strategy, seconds, seed)
    dead = tb.run()
    print(f"\n=== strategy: {strategy}   ({seconds:.0f} s budget, seed {seed}) ===")
    if dead:
        print(f"DEADLOCK DETECTED at t = {tb.stamp():.0f} ms (no progress for 1 s); states:")
        for p, s in enumerate(tb.status):
            print(f"   P{p}: {s}")
        print(f"   meals before deadlock: {tb.meals}")
        return dict(strategy=strategy, deadlock=True, meals=tb.meals)
    for line in tb.log:
        print(line)
    if tb.log:
        print("   ...")
    print(f"{'phil':>5} {'meals':>6} {'mean wait ms':>13} {'max wait ms':>12}")
    for p in range(N):
        w = tb.waits[p] or [0.0]
        print(f"{'P'+str(p):>5} {tb.meals[p]:6d} {sum(w)/len(w):13.1f} {max(w):12.1f}")
    m = tb.meals
    jain = sum(m) ** 2 / (N * sum(x * x for x in m)) if sum(m) else 0
    allmax = max(max(w) if w else 0 for w in tb.waits)
    print(f"total meals = {sum(m)}, Jain index = {jain:.3f}, worst wait = {allmax:.1f} ms")
    return dict(strategy=strategy, deadlock=False, meals=m, jain=jain, worst=allmax,
                mean=[sum(w) / len(w) for w in tb.waits], maxw=[max(w) for w in tb.waits])


if __name__ == "__main__":
    secs = float(sys.argv[1]) if len(sys.argv) > 1 else 5.0
    import json
    out = []
    # (1) how often does the naive solution deadlock under 'natural' timing?  8 short trials
    hits = 0
    for k in range(8):
        tb = Table("naive", 4.0, 100 + k)
        hits += tb.run()
    print(f"naive solution, natural timing: {hits} deadlocks in 8 runs of 4 s")
    out.append(dict(strategy="naive-trials", deadlocks=hits, runs=8))
    # (2) forced timing (window much longer than the spread of hunger times)
    FORCED = True
    out.append(report("naive", secs, seed=1))
    FORCED = False
    out += [report(s, secs) for s in ("hier", "greedy", "mlfq")]
    json.dump(out, open("threads_results.json", "w"), indent=1)
