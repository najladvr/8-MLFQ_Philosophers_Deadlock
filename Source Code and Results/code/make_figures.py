import json, math
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Circle, Rectangle, Polygon, FancyArrowPatch

plt.rcParams.update({"font.family": "Carlito", "font.size": 10, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.grid": True, "grid.alpha": 0.25,
                     "figure.dpi": 100, "savefig.dpi": 200, "savefig.bbox": "tight"})
BLUE, DARK, LIGHT = "#2E74B5", "#1F3864", "#DEEAF6"
ORANGE, GREEN, GRAY, RED, PURPLE, GOLD = "#ED7D31", "#548235", "#7F7F7F", "#C00000", "#7030A0", "#BF9000"
OUT = "../fig/"
R = json.load(open("results.json"))
D = json.load(open("demo_traces.json"))
TH = json.load(open("threads_results.json"))


def box(ax, x, y, w, h, text, fc=LIGHT, ec=BLUE, fs=9, bold=False, tc="black", style="round,pad=0.02,rounding_size=0.08", lw=1.3):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=style, fc=fc, ec=ec, lw=lw))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs,
            fontweight="bold" if bold else "normal", color=tc)


def arrow(ax, p, q, color=DARK, ls="-", lw=1.4, rad=0.0, style="-|>", ms=12):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle=style, mutation_scale=ms, color=color, lw=lw, ls=ls,
                                 connectionstyle=f"arc3,rad={rad}", shrinkA=0, shrinkB=0))


def blank(w, h, xlim, ylim):
    fig, ax = plt.subplots(figsize=(w, h))
    ax.set_xlim(*xlim); ax.set_ylim(*ylim); ax.axis("off"); ax.set_aspect("equal"); ax.grid(False)
    return fig, ax

# ---------- 1 layers
fig, ax = blank(7.2, 4.6, (0, 12), (0, 7.6))
box(ax, 0.3, 5.6, 8.2, 1.5, "APPLICATION LAYER\nphilosopher threads: think  →  hungry  →  eat", fc="#EEF3FA", bold=True)
box(ax, 0.3, 3.4, 8.2, 1.7, "RESOURCE-ARBITRATION LAYER (fork protocol / waiter)\nwho may hold which fork, and in what order\nDEADLOCK and STARVATION of forks arise here", fc="#FDE9D9", ec=ORANGE, bold=True)
box(ax, 0.3, 1.5, 8.2, 1.4, "KERNEL CPU SCHEDULER (MLFQ, CFS, RR, ...)\nchooses among RUNNABLE threads only", fc="#E2EFD9", ec=GREEN, bold=True)
box(ax, 0.3, 0.2, 8.2, 0.8, "CPU cores", fc="#F2F2F2", ec=GRAY, bold=True)
for y0, y1 in ((5.6, 5.1), (3.4, 2.9), (1.5, 1.0)):
    arrow(ax, (4.4, y0), (4.4, y1))
ax.text(9.0, 6.35, "threads call\nlock() / request()", fontsize=9, va="center", color=DARK)
ax.text(9.0, 4.25, "blocked threads wait\nhere — they are NOT\nin any ready queue", fontsize=9, va="center", color=ORANGE, fontweight="bold")
ax.text(9.0, 2.2, "decides CPU order,\nnever releases a lock", fontsize=9, va="center", color=GREEN, fontweight="bold")
fig.savefig(OUT + "layers.png"); plt.close(fig)

# ---------- 2 RAG
fig, ax = blank(5.2, 5.0, (-3.3, 3.3), (-3.1, 3.3))
n = 5
ang = [math.radians(90 + 72 * k) for k in range(n)]
P = [(2.2 * math.cos(a), 2.2 * math.sin(a)) for a in ang]
F = []
for i in range(n):
    a = (ang[i - 1] + (ang[i] if i else ang[0] + 2 * math.pi)) / 2 if i == 0 else (ang[i - 1] + ang[i]) / 2
    a = ang[i] - math.radians(36)
    F.append((1.25 * math.cos(a), 1.25 * math.sin(a)))
for i in range(n):
    ax.add_patch(Circle(P[i], 0.45, fc=LIGHT, ec=BLUE, lw=1.6))
    ax.text(*P[i], f"P{i}", ha="center", va="center", fontweight="bold", color=DARK)
    ax.add_patch(Rectangle((F[i][0] - 0.25, F[i][1] - 0.25), 0.5, 0.5, fc="#FDE9D9", ec=ORANGE, lw=1.6))
    ax.text(*F[i], f"F{i}", ha="center", va="center", fontsize=9, fontweight="bold", color=ORANGE)
def shorten(a, b, ra, rb):
    d = np.array(b) - np.array(a); L = np.linalg.norm(d); u = d / L
    return tuple(np.array(a) + u * ra), tuple(np.array(b) - u * rb)
for i in range(n):
    a, b = shorten(F[i], P[i], 0.32, 0.47); arrow(ax, a, b, color=DARK, lw=1.8)
    a, b = shorten(P[i], F[(i + 1) % n], 0.47, 0.32); arrow(ax, a, b, color=RED, ls="--", lw=1.6)
ax.plot([], [], color=DARK, lw=1.8, label="assignment: fork held by philosopher")
ax.plot([], [], color=RED, ls="--", lw=1.6, label="request: philosopher waits for fork")
ax.legend(loc="lower center", bbox_to_anchor=(0.5, -0.08), frameon=False, fontsize=8.5)
fig.savefig(OUT + "rag.png"); plt.close(fig)

# ---------- 3 MLFQ structure
fig, ax = blank(7.4, 3.9, (0, 14), (0, 7.2))
qs = [("Q0  (highest priority)", "quantum = 8 ticks", 5.2), ("Q1", "quantum = 16 ticks", 3.2), ("Q2  (lowest priority)", "quantum = 32 ticks", 1.2)]
for name, qt, y in qs:
    box(ax, 3.2, y, 5.2, 1.5, f"{name}\n{qt}\nround-robin inside the queue", fc=LIGHT, fs=9)
box(ax, 10.6, 3.2, 2.8, 1.5, "CPU", fc="#E2EFD9", ec=GREEN, bold=True, fs=11)
box(ax, 0.1, 5.4, 2.1, 1.1, "new job", fc="#F2F2F2", ec=GRAY)
arrow(ax, (2.2, 5.95), (3.2, 5.95))
for _, _, y in qs:
    arrow(ax, (8.4, y + 0.75), (10.6, 3.95), color=GREEN)
arrow(ax, (5.8, 5.2), (5.8, 4.7), color=RED); ax.text(6.0, 4.95, "quantum used → demote", fontsize=8.5, color=RED, va="center")
arrow(ax, (5.8, 3.2), (5.8, 2.7), color=RED); ax.text(6.0, 2.95, "quantum used → demote", fontsize=8.5, color=RED, va="center")
ax.annotate("", xy=(3.0, 6.45), xytext=(3.0, 1.9), arrowprops=dict(arrowstyle="-|>", color=PURPLE, lw=1.6, connectionstyle="arc3,rad=-0.0"))
ax.text(0.15, 3.9, "every S ticks:\npriority boost\n(all jobs → Q0)", fontsize=8.5, color=PURPLE, va="center", fontweight="bold")
arrow(ax, (12.0, 4.7), (12.0, 5.5), color=BLUE)
box(ax, 10.6, 5.5, 2.9, 1.3, "blocks for I/O\n(stays at same level)", fc="#F2F2F2", ec=GRAY, fs=8.5)
fig.savefig(OUT + "mlfq.png"); plt.close(fig)

# ---------- 4 CFS tree
fig, ax = blank(7.4, 3.9, (0, 14), (0, 7.2))
nodes = {"r": (4.2, 6.2, 120), "a": (2.0, 4.4, 80), "b": (6.4, 4.4, 150), "c": (0.9, 2.6, 50), "d": (3.1, 2.6, 95), "e": (5.3, 2.6, 135), "f": (7.5, 2.6, 170)}
edges = [("r", "a"), ("r", "b"), ("a", "c"), ("a", "d"), ("b", "e"), ("b", "f")]
for u, v in edges:
    ax.plot([nodes[u][0], nodes[v][0]], [nodes[u][1], nodes[v][1]], color=GRAY, lw=1.3, zorder=1)
for k, (x, y, v) in nodes.items():
    hl = k == "c"
    ax.add_patch(Circle((x, y), 0.55, fc=("#E2EFD9" if hl else LIGHT), ec=(GREEN if hl else BLUE), lw=2.0 if hl else 1.3, zorder=2))
    ax.text(x, y, str(v), ha="center", va="center", fontweight="bold", zorder=3, color=DARK)
ax.annotate("leftmost node = smallest vruntime\n→ next task to run (cached pointer)", xy=(0.9, 2.0), xytext=(0.2, 0.5), fontsize=8.5, color=GREEN,
            arrowprops=dict(arrowstyle="-|>", color=GREEN), fontweight="bold")
ax.text(4.2, 7.0, "red-black tree keyed by vruntime", ha="center", fontsize=9.5, color=DARK, fontweight="bold")
box(ax, 9.0, 3.6, 4.8, 2.6, "vruntime update\nΔvr = Δt × 1024 / weight\n\nnice 0 → weight 1024\nnice 5 → weight 335\nnice −5 → weight 3121", fc="#FFF2CC", ec=GOLD, fs=9.5)
ax.text(11.4, 2.7, "insert: O(log n)\npick leftmost: O(1) (cached)\nremove: O(log n)", ha="center", fontsize=8.8, color=DARK)
fig.savefig(OUT + "cfs_tree.png"); plt.close(fig)

# ---------- 5 CFS vruntime demo
fig, axs = plt.subplots(1, 2, figsize=(7.6, 3.2), gridspec_kw={"width_ratios": [1.7, 1]})
names, weights = D["cfs"]["names"], D["cfs"]["weights"]
cols = [BLUE, ORANGE, GREEN]
for s, e, i, lv, vr in D["cfs"]["timeline"]:
    if s > 800: break
    axs[0].plot([s * 0.25, e * 0.25], [vr, vr + (e - s) * 1024 / weights[i]], color=cols[i], lw=1.8, label=names[i])
axs[0].set_xlabel("time (ms)"); axs[0].set_ylabel("vruntime (ticks, weighted)")
axs[0].set_title("(a) vruntime of three CPU-bound tasks", fontsize=10)
_h, _l = axs[0].get_legend_handles_labels(); _u = dict(zip(_l, _h)); axs[0].legend(_u.values(), _u.keys(), fontsize=8, frameon=False, loc="upper left")
cpu = D["cfs"]["cpu"]; tot = sum(cpu); ws = sum(weights)
x = np.arange(3)
axs[1].bar(x - 0.2, [c / tot * 100 for c in cpu], 0.4, color=BLUE, label="measured")
axs[1].bar(x + 0.2, [w / ws * 100 for w in weights], 0.4, color="#9DC3E6", label="ideal (weight share)")
axs[1].set_xticks(x); axs[1].set_xticklabels(["A\nnice 0", "B\nnice 0", "C\nnice 5"], fontsize=8.5)
axs[1].set_ylabel("CPU share (%)"); axs[1].set_title("(b) CPU share", fontsize=10); axs[1].legend(fontsize=8, frameon=False)
fig.tight_layout(); fig.savefig(OUT + "cfs_vruntime.png"); plt.close(fig)

# ---------- 6 MLFQ gantt
fig, ax = plt.subplots(figsize=(7.6, 2.6))
lvcol = {0: GREEN, 1: GOLD, 2: RED}
for s, e, i, lv, vr in D["mlfq_timeline"]:
    ax.barh(2 - i, (e - s) * 0.25, left=s * 0.25, height=0.6, color=lvcol[lv], edgecolor="white", lw=0.4)
ax.set_yticks([2, 1, 0]); ax.set_yticklabels(["interactive", "batch-1", "batch-2"])
ax.set_xlabel("time (ms)"); ax.grid(axis="x", alpha=0.25); ax.grid(axis="y", alpha=0)
for lv, c in lvcol.items():
    ax.barh([], [], color=c, label=f"running at Q{lv}")
ax.legend(ncol=3, fontsize=8, frameon=False, loc="upper center", bbox_to_anchor=(0.5, 1.22))
fig.tight_layout(); fig.savefig(OUT + "mlfq_gantt.png"); plt.close(fig)

# ---------- 7 architecture
fig, ax = blank(7.4, 4.4, (0, 14.8), (0, 8.4))
box(ax, 0.2, 1.0, 3.0, 6.4, "", fc="#EEF3FA")
ax.text(1.7, 7.0, "Philosopher threads", ha="center", fontweight="bold", color=DARK, fontsize=9.5)
for i in range(5):
    box(ax, 0.6, 5.9 - i * 1.15, 2.2, 0.8, f"P{i}", fc="white", fs=9)
box(ax, 4.6, 0.6, 6.4, 7.4, "", fc="#FDF3EA", ec=ORANGE)
ax.text(7.8, 7.55, "MLFQ-DP arbiter (monitor, one lock)", ha="center", fontweight="bold", color=ORANGE, fontsize=9.5)
for k, (lab, y) in enumerate((("Level Q0  —  allotment 4", 6.1), ("Level Q1  —  allotment 8", 5.1), ("Level Q2  —  allotment 16", 4.1))):
    box(ax, 5.0, y, 3.4, 0.8, lab, fc="white", fs=8.5)
ax.text(6.7, 3.65, "sorted by (level, arrival)", ha="center", fontsize=8, color=GRAY)
box(ax, 5.0, 2.0, 3.4, 1.2, "Reservation set\n(forks of blocked\nhigher-precedence waiters)", fc="#FFF2CC", ec=GOLD, fs=8)
box(ax, 8.8, 5.3, 1.9, 1.6, "Fork table\nF0 … F4\nfree / held", fc="white", fs=8.5)
box(ax, 8.8, 3.3, 1.9, 1.6, "Boost timer\nevery S:\nall → Q0", fc="#EADCF4", ec=PURPLE, fs=8.5)
box(ax, 8.8, 1.1, 1.9, 1.7, "Accounting\nused[p] += eat\ndemote if ≥ allot", fc="white", fs=8)
box(ax, 11.8, 3.2, 2.8, 2.0, "Metrics logger\nmeals, waits,\nJain index", fc="#E2EFD9", ec=GREEN, fs=9)
arrow(ax, (2.8, 4.9), (4.6, 4.9)); ax.text(3.7, 5.25, "request(p)", ha="center", fontsize=8.5)
arrow(ax, (4.6, 3.3), (2.8, 3.3)); ax.text(3.7, 2.95, "grant(p)", ha="center", fontsize=8.5)
arrow(ax, (2.8, 2.0), (4.6, 2.0), color=GRAY); ax.text(3.7, 1.65, "release(p)", ha="center", fontsize=8.5)
arrow(ax, (11.0, 4.2), (11.8, 4.2), color=GREEN)
fig.savefig(OUT + "architecture.png"); plt.close(fig)

# ---------- 8 state machine
fig, ax = blank(7.4, 3.5, (0, 14.5), (0, 6.8))
for x, lab, fc, ec in ((0.4, "THINKING", "#EEF3FA", BLUE), (5.9, "HUNGRY\n(waiting at level ℓ)", "#FFF2CC", GOLD), (11.0, "EATING\n(holds both forks)", "#E2EFD9", GREEN)):
    box(ax, x, 2.6, 3.1, 1.6, lab, fc=fc, ec=ec, bold=True, fs=10)
arrow(ax, (3.5, 3.4), (5.9, 3.4)); ax.text(4.7, 3.7, "request(p)", ha="center", fontsize=8.5)
arrow(ax, (9.0, 3.4), (11.0, 3.4)); ax.text(10.0, 3.7, "grant", ha="center", fontsize=8.5)
ax.text(10.0, 2.95, "both forks free\n& not reserved", ha="center", va="top", fontsize=7.2)
ax.plot([12.55, 12.55, 1.95], [2.6, 1.3, 1.3], color=DARK, lw=1.5)
arrow(ax, (1.95, 1.3), (1.95, 2.6))
ax.text(7.2, 0.7, "finish(p): release both forks, charge eating time, demote if allotment is used up", ha="center", fontsize=8.8, color=DARK)
ax.text(7.45, 5.9, "periodic boost: every S time units all levels are reset to Q0", ha="center", fontsize=8.8, color=PURPLE, fontweight="bold")
arrow(ax, (7.45, 5.55), (7.45, 4.2), color=PURPLE, ls="--")
fig.savefig(OUT + "state_machine.png"); plt.close(fig)

# ---------- 9 flowchart
fig, ax = blank(6.2, 8.4, (0, 12.6), (0, 17.2))
def fbox(cx, cy, w, h, text, fc=LIGHT, ec=BLUE, fs=8.8):
    box(ax, cx - w / 2, cy - h / 2, w, h, text, fc=fc, ec=ec, fs=fs)
def dia(cx, cy, w, h, text, fs=8.3):
    ax.add_patch(Polygon([(cx, cy + h / 2), (cx + w / 2, cy), (cx, cy - h / 2), (cx - w / 2, cy)], fc="#FFF2CC", ec=GOLD, lw=1.3))
    ax.text(cx, cy, text, ha="center", va="center", fontsize=fs)
cx = 4.5
fbox(cx, 16.4, 5.6, 1.0, "Event: request(p) or finish(p)", fc="#F2F2F2", ec=GRAY)
fbox(cx, 14.9, 5.6, 1.0, "tick(now): boost due?  then all levels := Q0")
fbox(cx, 13.4, 5.6, 1.0, "W := hungry philosophers\nsort W by (level, arrival time)")
fbox(cx, 11.9, 5.6, 1.0, "R := {} (reserved forks);  G := {}")
dia(cx, 10.0, 5.2, 2.0, "next waiter p in W\nexists?")
dia(cx, 7.2, 5.2, 2.0, "forks a, b of p\nboth free?")
dia(cx, 4.4, 5.2, 2.0, "a and b both\nnot in R ?")
fbox(cx, 1.8, 5.0, 1.2, "GRANT: mark a, b held,\np := EATING;  G := G + {p}", fc="#E2EFD9", ec=GREEN)
fbox(9.8, 5.8, 3.4, 1.5, "RESERVE: R := R + {a, b}\n(blocks lower-precedence\nneighbours)", fc="#FDE9D9", ec=ORANGE, fs=8.3)
fbox(9.8, 10.0, 3.4, 1.0, "return G (granted set)", fc="#F2F2F2", ec=GRAY)
for p, q in (((cx, 15.9), (cx, 15.4)), ((cx, 14.4), (cx, 13.9)), ((cx, 12.9), (cx, 12.4)), ((cx, 11.4), (cx, 11.0)),
             ((cx, 9.0), (cx, 8.2)), ((cx, 6.2), (cx, 5.4)), ((cx, 3.4), (cx, 2.4))):
    arrow(ax, p, q)
ax.text(cx + 0.15, 8.55, "yes", fontsize=8.5); ax.text(cx + 0.15, 5.75, "yes", fontsize=8.5); ax.text(cx + 0.15, 2.95, "yes", fontsize=8.5)
arrow(ax, (cx + 2.6, 10.0), (8.1, 10.0)); ax.text(cx + 3.0, 10.2, "no", fontsize=8.5)
ax.plot([cx + 2.6, 9.8, 9.8], [7.2, 7.2, 6.55], color=DARK, lw=1.4); arrow(ax, (9.8, 6.7), (9.8, 6.55)); ax.text(cx + 3.0, 7.4, "no", fontsize=8.5)
ax.plot([cx + 2.6, 9.8, 9.8], [4.4, 4.4, 5.05], color=DARK, lw=1.4); arrow(ax, (9.8, 4.9), (9.8, 5.05)); ax.text(cx + 3.0, 4.6, "no", fontsize=8.5)
ax.plot([cx + 2.5, 12.2, 12.2], [1.8, 1.8, 11.0], color=GRAY, lw=1.3, ls="--")
ax.plot([11.5, 12.2], [5.8, 5.8], color=GRAY, lw=1.3, ls="--")
ax.annotate("", xy=(cx + 0.0, 11.0), xytext=(12.2, 11.0), arrowprops=dict(arrowstyle="-|>", color=GRAY, lw=1.3, ls="--"))
ax.text(12.35, 6.5, "next waiter", fontsize=8, color=GRAY, rotation=90, va="center")
fig.savefig(OUT + "flowchart.png"); plt.close(fig)

# ---------- 10 threads results
fig, axs = plt.subplots(1, 2, figsize=(7.6, 3.1))
sel = [t for t in TH if t["strategy"] in ("hier", "greedy", "mlfq")]
labs = {"hier": "Resource\nhierarchy", "greedy": "Atomic\ngreedy", "mlfq": "MLFQ-DP"}
cols = {"hier": GRAY, "greedy": ORANGE, "mlfq": BLUE}
x = np.arange(5)
for k, t in enumerate(sel):
    axs[0].bar(x + (k - 1) * 0.27, t["meals"], 0.27, color=cols[t["strategy"]], label=labs[t["strategy"]].replace("\n", " "))
    axs[1].bar(x + (k - 1) * 0.27, t["maxw"], 0.27, color=cols[t["strategy"]])
for a, yl, tt in ((axs[0], "meals in 6 s", "(a) meals per philosopher"), (axs[1], "max wait (ms)", "(b) worst waiting time")):
    a.set_xticks(x); a.set_xticklabels([f"P{i}" for i in range(5)]); a.set_ylabel(yl); a.set_title(tt, fontsize=10)
axs[0].legend(fontsize=8, frameon=False, ncol=1, loc="upper right")
fig.tight_layout(); fig.savefig(OUT + "threads.png"); plt.close(fig)

# ---------- 11 Exp A
A1, A2, A3 = R["A1_naive_by_scheduler"], R["A2_hier_by_scheduler"], R["A3_window_sensitivity"]
fig, axs = plt.subplots(1, 2, figsize=(7.6, 3.2), gridspec_kw={"width_ratios": [1, 1.25]})
names = list(A1.keys()); x = np.arange(4)
axs[0].bar(x - 0.2, [A1[k]["rate"] * 100 for k in names], 0.4, color=RED, label="naive left→right")
axs[0].bar(x + 0.2, [A2[k]["rate"] * 100 for k in names], 0.4, color=GREEN, label="resource hierarchy")
axs[0].set_xticks(x); axs[0].set_xticklabels(["FIFO", "RR\n(q=8)", "MLFQ", "CFS"], fontsize=9)
axs[0].set_ylabel("runs that deadlock (%)"); axs[0].set_title("(a) 100 runs, window ≤ 8 ticks", fontsize=10); axs[0].legend(fontsize=8, frameon=False, loc="upper left")
Ws = list(A3.keys())
for k, c, m in (("FIFO", GRAY, "o"), ("RR (q=8)", GREEN, "s"), ("MLFQ", BLUE, "^"), ("CFS", RED, "D")):
    axs[1].plot([int(w) for w in Ws], [A3[w][k] * 100 for w in Ws], marker=m, color=c, label=k, lw=1.6, ms=5)
axs[1].set_xlabel("max CPU time between the two lock() calls (ticks)"); axs[1].set_ylabel("runs that deadlock (%)")
axs[1].set_title("(b) naive protocol, 60 runs per point", fontsize=10); axs[1].legend(fontsize=8, frameon=False)
fig.tight_layout(); fig.savefig(OUT + "expA.png"); plt.close(fig)

# ---------- 12 Gantt starvation
G = R["G_gantt"]
fig, axs = plt.subplots(2, 1, figsize=(7.6, 3.6), sharex=True)
for ax, (name, ttl) in zip(axs, (("Atomic greedy (bypass)", "(a) atomic greedy: philosopher 0 never eats"), ("MLFQ-DP (proposed)", "(b) MLFQ-DP: philosopher 0 is served"))):
    for p, s, e in G[name]:
        if s > 20: continue
        lane = {0: 2, 1: 1, 4: 0}[p]
        ax.barh(lane, e - s, left=s, height=0.6, color={0: GREEN, 1: BLUE, 4: ORANGE}[p], edgecolor="white", lw=0.5)
    ax.set_yticks([2, 1, 0]); ax.set_yticklabels(["P0", "P1", "P4"]); ax.set_title(ttl, fontsize=10, loc="left"); ax.grid(axis="y", alpha=0)
    ax.axvline(0.7, color=RED, ls=":", lw=1.2)
axs[1].set_xlabel("time units")
axs[1].text(0.8, 2.45, "P0 becomes hungry", color=RED, fontsize=8)
fig.tight_layout(); fig.savefig(OUT + "gantt_starve.png"); plt.close(fig)

# ---------- 13 trade-off
S = R["B_strategies"]["skewed"]
fig, ax = plt.subplots(figsize=(6.4, 3.8))
mk = {"Naive (left-then-right)": ("x", RED), "Resource hierarchy": ("o", GRAY), "Room limit (N-1)": ("s", GRAY), "Atomic greedy (bypass)": ("^", ORANGE),
      "Atomic strict FIFO": ("v", GREEN), "Conflict-aware FIFO": ("D", GREEN), "CFS-DP (vruntime)": ("P", PURPLE), "MLFQ-DP (proposed)": ("*", BLUE)}
for k, (m, c) in mk.items():
    v = S[k]
    ax.scatter(v["throughput"], v["max_wait"], marker=m, color=c, s=90 if m != "*" else 220, zorder=3)
    dx, dy = 0.006, 0.6
    ax.annotate(k.replace(" (proposed)", ""), (v["throughput"], v["max_wait"]), xytext=(6, -12 if k.startswith("Naive") else 4), textcoords="offset points", fontsize=8)
ax.set_xlabel("throughput (meals per time unit)"); ax.set_ylabel("mean of per-run worst wait (time units)")
ax.set_title("Skewed workload, N = 5 (lower wait and higher throughput are better)", fontsize=9)
fig.tight_layout(); fig.savefig(OUT + "tradeoff.png"); plt.close(fig)

# ---------- 14 CDF
W = R["H_waits"]
fig, ax = plt.subplots(figsize=(6.4, 3.4))
for name, c, ls in (("Resource hierarchy", GRAY, "-"), ("Atomic greedy (bypass)", ORANGE, "-"), ("Conflict-aware FIFO", GREEN, "--"), ("CFS-DP (vruntime)", PURPLE, "-"), ("MLFQ-DP (proposed)", BLUE, "-")):
    w = np.array(W[name]); y = np.arange(1, len(w) + 1) / len(w)
    ax.plot(w, y, color=c, ls=ls, lw=1.8, label=name)
ax.set_xlabel("waiting time before eating (time units)"); ax.set_ylabel("cumulative fraction"); ax.set_xlim(0, 40)
ax.legend(fontsize=8, frameon=False, loc="lower right")
fig.tight_layout(); fig.savefig(OUT + "cdf.png"); plt.close(fig)

# ---------- 15 ablation
C1, C2 = R["C_ablation"], R["C_ablation_adv"]
keys = list(C1.keys())
fig, axs = plt.subplots(1, 2, figsize=(7.6, 3.3))
x = np.arange(len(keys))
axs[0].bar(x - 0.2, [C1[k]["p99_wait"] for k in keys], 0.4, color=BLUE, label="p99 wait")
axs[0].bar(x + 0.2, [C1[k]["max_wait"] for k in keys], 0.4, color="#9DC3E6", label="mean worst wait")
axs[0].set_xticks(x); axs[0].set_xticklabels([k.replace(" (", "\n(").replace("no ", "no\n").replace("CFS-DP, ", "CFS-DP\n") for k in keys], fontsize=6.5)
axs[0].set_ylabel("time units"); axs[0].set_title("(a) skewed workload", fontsize=10); axs[0].legend(fontsize=8, frameon=False)
axs[1].bar(x, [C2[k]["meals"][0] for k in keys], color=[RED if C2[k]["meals"][0] == 0 else GREEN for k in keys])
axs[1].set_xticks(x); axs[1].set_xticklabels([k.replace(" (", "\n(").replace("no ", "no\n").replace("CFS-DP, ", "CFS-DP\n") for k in keys], fontsize=6.5)
axs[1].set_ylabel("meals of philosopher 0"); axs[1].set_title("(b) adversarial workload", fontsize=10)
fig.tight_layout(); fig.savefig(OUT + "ablation.png"); plt.close(fig)

# ---------- 16 sensitivity
Sn = R["D_sensitivity"]
fig, axs = plt.subplots(1, 3, figsize=(7.8, 2.9))
bk = list(Sn["boost"].keys()); lab = [("none" if b == "None" else str(int(float(b)))) for b in bk]
ax2 = axs[0].twinx(); ax2.grid(False); ax2.spines["right"].set_visible(True)
axs[0].plot(range(len(bk)), [Sn["boost"][b]["max_wait"] for b in bk], "o-", color=BLUE); ax2.plot(range(len(bk)), [Sn["boost"][b]["throughput"] for b in bk], "s--", color=ORANGE)
axs[0].set_xticks(range(len(bk))); axs[0].set_xticklabels(lab, fontsize=7.5); axs[0].set_xlabel("boost interval S"); axs[0].set_ylabel("worst wait", color=BLUE); ax2.set_ylabel("throughput", color=ORANGE); ax2.set_ylim(0.7, 0.85); ax2.set_ylim(0.7, 0.85)
Kk = list(Sn["K"].keys())
ax3 = axs[1].twinx(); ax3.grid(False); ax3.spines["right"].set_visible(True)
axs[1].plot(range(len(Kk)), [Sn["K"][k]["max_wait"] for k in Kk], "o-", color=BLUE); ax3.plot(range(len(Kk)), [Sn["K"][k]["throughput"] for k in Kk], "s--", color=ORANGE)
axs[1].set_xticks(range(len(Kk))); axs[1].set_xticklabels(Kk); axs[1].set_xlabel("number of levels K"); ax3.set_ylim(0.7, 0.85)
Aa = list(Sn["allot"].keys())
ax4 = axs[2].twinx(); ax4.grid(False); ax4.spines["right"].set_visible(True)
axs[2].plot(range(len(Aa)), [Sn["allot"][k]["max_wait"] for k in Aa], "o-", color=BLUE); ax4.plot(range(len(Aa)), [Sn["allot"][k]["throughput"] for k in Aa], "s--", color=ORANGE)
axs[2].set_xticks(range(len(Aa))); axs[2].set_xticklabels([str(int(float(a))) for a in Aa]); axs[2].set_xlabel("base allotment (Q0)")
ax4.set_ylabel("throughput", color=ORANGE); ax4.set_ylim(0.7, 0.85)
fig.tight_layout(); fig.savefig(OUT + "sensitivity.png"); plt.close(fig)

# ---------- 17 scalability
E = R["E_scalability"]
fig, axs = plt.subplots(1, 2, figsize=(7.6, 3.1))
Ns = list(E.keys())
for name, c, m in (("Resource hierarchy", GRAY, "o"), ("Atomic greedy (bypass)", ORANGE, "^"), ("Conflict-aware FIFO", GREEN, "D"), ("CFS-DP (vruntime)", PURPLE, "P"), ("MLFQ-DP (proposed)", BLUE, "*")):
    axs[0].plot([int(n) for n in Ns], [E[n][name]["throughput"] / int(n) for n in Ns], marker=m, color=c, label=name.replace(" (proposed)", ""), lw=1.5)
    axs[1].plot([int(n) for n in Ns], [E[n][name]["max_wait"] for n in Ns], marker=m, color=c, lw=1.5)
axs[0].set_xlabel("number of philosophers N"); axs[0].set_ylabel("meals per time unit per philosopher"); axs[0].set_title("(a) per-philosopher throughput", fontsize=10)
axs[1].set_xlabel("number of philosophers N"); axs[1].set_ylabel("mean worst wait"); axs[1].set_title("(b) worst waiting time", fontsize=10)
axs[0].legend(fontsize=7.5, frameon=False)
fig.tight_layout(); fig.savefig(OUT + "scalability.png"); plt.close(fig)
print("figures done")
