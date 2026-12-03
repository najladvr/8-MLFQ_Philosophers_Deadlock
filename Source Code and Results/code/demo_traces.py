"""demo_traces.py - Worked examples of CFS (vruntime) and MLFQ behaviour on the simulator."""
import json, random
import cpu_sched_sim as C
from collections import deque

def forever(th):  # CPU-bound
    th.steps = deque([("cpu", 10 ** 9)])

def interactive(th):  # short burst then sleep (keyboard-like)
    th.steps = deque([("cpu", 3), ("sleep", 40)])

out = {}
# ---- Demo 1: CFS weights and vruntime ----------------------------------------
ths = [C.Th(0, "A (nice 0)", forever, C.weight_of(0)), C.Th(1, "B (nice 0)", forever, C.weight_of(0)),
       C.Th(2, "C (nice 5)", forever, C.weight_of(5))]
r = C.simulate(C.CFS(), ths, 2400, record=True)
tl = r["timeline"]
tot = sum(th.cpu for th in ths)
wsum = sum(th.weight for th in ths)
print("CFS demo: weights", [th.weight for th in ths])
for th in ths:
    print(f"  {th.name:11s} cpu={th.cpu:5d} ticks  share={th.cpu/tot:6.1%}  ideal={th.weight/wsum:6.1%}  final vruntime={th.vr:8.1f}")
print("  first 10 dispatches (start, end, thread, vruntime at start):")
for s, e, i, lv, vr in tl[:10]:
    print(f"    t={s:4d}-{e:4d}  {ths[i].name:11s} vr_start={vr:7.1f}")
out["cfs"] = dict(timeline=tl, names=[t.name for t in ths], weights=[t.weight for t in ths],
                  cpu=[t.cpu for t in ths])

# ---- Demo 2: interactive latency under RR, MLFQ, CFS --------------------------
res = {}
for name, mk in (("FIFO", C.FIFO), ("RR (q=8)", lambda: C.RR(8)), ("MLFQ", C.MLFQ), ("CFS", C.CFS)):
    ths = [C.Th(0, "interactive", interactive), C.Th(1, "batch-1", forever), C.Th(2, "batch-2", forever)]
    r = C.simulate(mk(), ths, 8000, record=(name == "MLFQ"))
    lat = ths[0].lat
    if lat:
        res[name] = dict(mean=sum(lat) / len(lat), worst=max(lat), n=len(lat), cpu=[t.cpu for t in ths])
        print(f"{name:10s} interactive wake->run latency: mean={res[name]['mean']:6.1f} worst={res[name]['worst']:4d} ticks"
              f" (1 tick = 0.25 ms)  bursts served={len(lat)}  cpu split={res[name]['cpu']}")
    else:
        res[name] = dict(mean=None, worst=None, n=0, cpu=[t.cpu for t in ths])
        print(f"{name:10s} interactive job never re-scheduled after its first burst (starved); cpu split={res[name]['cpu']}")
    if name == "MLFQ":
        out["mlfq_timeline"] = r["timeline"][:60]
out["latency"] = res
json.dump(out, open("demo_traces.json", "w"))
