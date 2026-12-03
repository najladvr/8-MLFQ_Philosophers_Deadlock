"""run_experiments.py - Runs every experiment reported in the paper and stores results.json."""
import json, statistics as st, time
import arb_sim as A
import cpu_sched_sim as C
from dp_core import *

R = {}
t0 = time.time()

# ---------------------------------------------------------------- Exp. A
cfg = dict(window_max=8, eat=(4, 12), think=(2, 20))
SEEDS_A = range(1, 101)
pols = {"FIFO": C.FIFO, "RR (q=8)": lambda: C.RR(8), "MLFQ": C.MLFQ, "CFS": C.CFS}
A1 = {}
for name, mk in pols.items():
    rs = [C.run_philosophers(mk(), seed=s, T=20000, **cfg) for s in SEEDS_A]
    d = [x["t"] for x in rs if x["deadlock"]]
    A1[name] = dict(rate=len(d) / len(rs), n=len(rs), mean_t=st.fmean(d) if d else None,
                    median_t=st.median(d) if d else None)
R["A1_naive_by_scheduler"] = A1
# hierarchy under the same schedulers
A2 = {}
for name, mk in pols.items():
    rs = [C.run_philosophers(mk(), seed=s, T=20000, order="hier", **cfg) for s in SEEDS_A]
    A2[name] = dict(rate=sum(x["deadlock"] for x in rs) / len(rs),
                    meals=st.fmean(sum(x["meals"]) for x in rs))
R["A2_hier_by_scheduler"] = A2
# window sensitivity
A3 = {}
for W in (0, 1, 2, 4, 8, 12, 16):
    A3[W] = {}
    for name, mk in pols.items():
        rs = [C.run_philosophers(mk(), seed=s, T=20000, window_max=W, eat=cfg["eat"], think=cfg["think"])
              for s in range(1, 61)]
        A3[W][name] = sum(x["deadlock"] for x in rs) / len(rs)
R["A3_window_sensitivity"] = A3
print("A done", round(time.time() - t0, 1))

# ---------------------------------------------------------------- Exp. B
def agg(name_or_f, n=5, T=3000.0, seeds=range(1, 101), profile="uniform"):
    rs = [A.run_one(name_or_f, n=n, T=T, seed=s, profile=profile)[0] for s in seeds]
    dl = [r for r in rs if r["deadlock"]]
    ok = [r for r in rs if not r["deadlock"]] or rs
    f = lambda k, S=ok: st.fmean(r[k] for r in S)
    return dict(deadlock_rate=len(dl) / len(rs),
                mean_dl_time=st.fmean(r["deadlock_at"] for r in dl) if dl else None,
                throughput=f("throughput"), mean_wait=f("mean_wait"), p99_wait=f("p99_wait"),
                max_wait=f("max_wait"), worst_max_wait=max(r["max_wait"] for r in ok),
                jain=f("jain"), min_share=f("min_share"),
                meals=[st.fmean(r["meals"][i] for r in ok) for i in range(n)])

B = {}
for prof in ("uniform", "skewed", "adversarial"):
    B[prof] = {name: agg(name, profile=prof, T=3000.0 if prof != "adversarial" else 1000.0,
                         seeds=range(1, 101) if prof != "adversarial" else range(1, 21))
               for name in A.STRATS}
R["B_strategies"] = B
print("B done", round(time.time() - t0, 1))

# ablation (skewed profile)
abl = {
    "MLFQ-DP (full)":             lambda n, s: MLFQArbiter(n),
    "no reservation":             lambda n, s: MLFQArbiter(n, reserve=False),
    "no demotion (K=1)":          lambda n, s: MLFQArbiter(n, allot=(1e9,)),
    "no boost":                   lambda n, s: MLFQArbiter(n, boost=None),
    "+ aging (W=10)":             lambda n, s: MLFQArbiter(n, age=10.0),
    "CFS-DP, no reservation":     lambda n, s: CFSArbiter(n, reserve=False),
}
R["C_ablation"] = {k: agg(f, profile="skewed") for k, f in abl.items()}
R["C_ablation_adv"] = {k: agg(f, profile="adversarial", T=1000.0, seeds=range(1, 21)) for k, f in abl.items()}

# sensitivity of MLFQ-DP
sens = {}
sens["boost"] = {str(b): agg(lambda n, s, b=b: MLFQArbiter(n, boost=b), profile="skewed", seeds=range(1, 51))
                 for b in (20.0, 50.0, 100.0, 200.0, 500.0, 1000.0, None)}
sens["K"] = {}
for K in (1, 2, 3, 4, 5):
    al = tuple(4.0 * 2 ** i for i in range(K))
    sens["K"][str(K)] = agg(lambda n, s, al=al: MLFQArbiter(n, allot=al), profile="skewed", seeds=range(1, 51))
sens["allot"] = {str(a): agg(lambda n, s, a=a: MLFQArbiter(n, allot=(a, 2 * a, 4 * a)), profile="skewed", seeds=range(1, 51))
                 for a in (1.0, 2.0, 4.0, 8.0, 16.0)}
R["D_sensitivity"] = sens

# scalability
scal = {}
for n in (3, 5, 7, 9, 13, 21):
    scal[n] = {name: agg(name, n=n, profile="skewed" if n >= 5 else "uniform", seeds=range(1, 31), T=2000.0)
               for name in ("Resource hierarchy", "Atomic greedy (bypass)", "Conflict-aware FIFO",
                            "CFS-DP (vruntime)", "MLFQ-DP (proposed)")}
R["E_scalability"] = scal
print("C-E done", round(time.time() - t0, 1))

# gantt data (first 40 time units, adversarial)
G = {}
for name in ("Atomic greedy (bypass)", "MLFQ-DP (proposed)", "CFS-DP (vruntime)"):
    r, sim = A.run_one(name, T=40.0, seed=1, profile="adversarial")
    G[name] = sim.log
R["G_gantt"] = G
# waits distribution (skewed) for CDF
W = {}
for name in ("Resource hierarchy", "Atomic greedy (bypass)", "CFS-DP (vruntime)", "MLFQ-DP (proposed)", "Conflict-aware FIFO"):
    ws = []
    for s in range(1, 31):
        r, sim = A.run_one(name, T=3000.0, seed=s, profile="skewed")
        ws += [w for x in sim.waits for w in x]
    W[name] = sorted(ws)[::max(1, len(ws) // 400)]
R["H_waits"] = W

json.dump(R, open("results.json", "w"), indent=1, default=str)
print("saved", round(time.time() - t0, 1), "s")
