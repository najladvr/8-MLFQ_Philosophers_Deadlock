"""model_check.py - Exhaustive state-space exploration of small dining-philosopher models.

Checks (i) deadlock states (no enabled transition), (ii) mutual exclusion of neighbours and
(iii) the maximum number of times philosopher 0 can be overtaken by a neighbour while hungry.
"""
import copy, sys, json
from collections import deque
from dp_core import *


def check_fork_level(n, order):
    """0 = thinking, 1 = holds first fork, 2 = eating.  Returns (states, deadlocks, trace)."""
    def fo(p):
        l, r = p, (p + 1) % n
        return (min(l, r), max(l, r)) if order == "hier" else (l, r)

    def owner(s, f):
        for p in range(n):
            a, b = fo(p)
            if (f == a and s[p] >= 1) or (f == b and s[p] == 2):
                return p
        return None

    init = (0,) * n
    seen, parent, dq, dead = {init}, {init: None}, deque([init]), []
    while dq:
        s = dq.popleft()
        moves = []
        for p in range(n):
            a, b = fo(p)
            if s[p] == 0 and owner(s, a) is None:
                moves.append(s[:p] + (1,) + s[p + 1:])
            elif s[p] == 1 and owner(s, b) is None:
                moves.append(s[:p] + (2,) + s[p + 1:])
            elif s[p] == 2:
                moves.append(s[:p] + (0,) + s[p + 1:])
        if not moves:
            dead.append(s)
        for m in moves:
            if m not in seen:
                seen.add(m); parent[m] = s; dq.append(m)
    trace = []
    if dead:
        s = dead[0]
        while s is not None:
            trace.append(s); s = parent[s]
        trace.reverse()
    return len(seen), len(dead), trace


def check_arbiter(make, n, cap=8):
    """BFS over the real arbiter object; boost is a non-deterministic transition."""
    def key(a, o0):
        hungry = sorted((p for p in range(n) if a.state[p] == HUNGRY), key=lambda p: a.req_time[p])
        return (tuple(a.state), tuple(getattr(a, "level", [0] * n)), tuple(getattr(a, "used", [0] * n)),
                tuple(hungry), min(o0, cap))

    a0 = make(n)
    seen, dq = {key(a0, 0)}, deque([(a0, 0, 0)])
    dead, mutex_viol, trans, max_o = 0, 0, 0, 0
    while dq:
        a, o0, now = dq.popleft()
        succ = []
        for p in range(n):
            if a.state[p] == THINKING:
                b = copy.deepcopy(a); g = b.request(p, now + 1)
                o = 0 if p == 0 else o0
                if 0 in g: o = 0
                elif b.state[0] == HUNGRY: o += sum(1 for q in g if q in (1, n - 1))
                succ.append((b, o))
            elif a.state[p] == EATING:
                b = copy.deepcopy(a); had = a.state[0] == HUNGRY
                g = b.finish(p, now + 1, 1.0)
                o = o0
                if 0 in g: o = 0
                elif b.state[0] == HUNGRY: o += sum(1 for q in g if q in (1, n - 1))
                succ.append((b, o))
        if hasattr(a, "level") and any(l != 0 for l in a.level):
            b = copy.deepcopy(a); b.level = [0] * n; b.used = [0.0] * n; succ.append((b, o0))
        if not succ:
            dead += 1
        # stable-state invariants
        for p in range(n):
            if a.state[p] == EATING and a.state[(p + 1) % n] == EATING:
                mutex_viol += 1
        if any(s == HUNGRY for s in a.state) and not any(s == EATING for s in a.state):
            dead += 1000   # a hungry philosopher with nobody eating would be a stable deadlock/idle state
        for b, o in succ:
            trans += 1
            max_o = max(max_o, o)
            k = key(b, o)
            if k not in seen:
                seen.add(k); dq.append((b, o, now + 1))
    return dict(states=len(seen), transitions=trans, deadlocks=dead, mutex_violations=mutex_viol,
                max_overtake_p0=max_o, cap=cap)


if __name__ == "__main__":
    out = {}
    for n in (3, 4, 5):
        for order in ("naive", "hier"):
            s, d, tr = check_fork_level(n, order)
            out[f"fork_{order}_{n}"] = dict(states=s, deadlock_states=d, trace_len=len(tr), trace=tr[-1:] if tr else [])
            print(f"fork-level {order:5s} N={n}: states={s:4d} deadlock_states={d}  shortest trace length={len(tr)}")
    makers = {
        "Atomic greedy": lambda n: FIFOArbiter(n, reserve=False),
        "Conflict-aware FIFO": lambda n: FIFOArbiter(n, reserve=True),
        "MLFQ-DP (K=2, allot=1 meal)": lambda n: MLFQArbiter(n, allot=(1.0, 1.0), boost=None),
        "CFS-DP": None,
    }
    for name, mk in makers.items():
        if mk is None:
            continue
        for n in (3, 4, 5):
            r = check_arbiter(mk, n)
            out[f"arb_{name}_{n}"] = r
            print(f"{name:30s} N={n}: {r}")
    json.dump(out, open("model_check.json", "w"), indent=1)
