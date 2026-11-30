"""Paper figures (vector PDF, 8 pt text). Reads the saved jsonl files only."""
import json, numpy as np, matplotlib
matplotlib.use("pdf"); import matplotlib.pyplot as plt
from scipy.stats import pearsonr
plt.rcParams.update({"font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8, "legend.fontsize": 7, "xtick.labelsize": 7, "ytick.labelsize": 7,
                     "font.family": "serif", "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42, "lines.linewidth": 1.1})
OUT = "../paper/figs/"; BLUE, ORANGE, GREY, GREEN, RED = "#2f6db5", "#d9822b", "#888888", "#3a9a5b", "#c0392b"
key = lambda r: (r["steps"], r["lr"], r["roll"], float(r["noise"]))
# ---- CEM push, 37 models: kept share (ep.jsonl), success scale 1 (mpcep), scale 0.1 (fix37)
E, M1, F = {}, {}, {}
for l in open("ep.jsonl"):
    r = json.loads(l); o = r["once"]["8"]["ep"]; E[key(r)] = (np.mean(np.array(o["start"]) - o["real"]) / np.mean(np.array(o["start"]) - o["img"]))
for l in open("mpcep.jsonl"):
    r = json.loads(l)
    if r["tag"] != "simep" and "8" in r["plan"]: M1[key(r)] = np.mean(np.array(r["plan"]["8"]["ep_t"]) > 0)
for l in open("damp.jsonl"):
    r = json.loads(l)
    if r["tag"] == "fix37" and "8" in r["plan"]: F[key(r)] = np.mean(np.array(r["plan"]["8"]["ep_t"]) > 0)
K = [k for k in F if k in M1 and k in E]; kp = np.array([E[k] for k in K]); a = np.array([M1[k] for k in K]); b = np.array([F[k] for k in K])
# ---- MPPI 37
MO, MP = {}, {}
for l in open("mppi37.jsonl"):
    r = json.loads(l)
    if r["tag"] == "m37once": o = r["once"]["8"]; MO[key(r)] = (o["ch_start"] - o["ch_real"]) / (o["ch_start"] - o["ch_img"])
    else: MP.setdefault(key(r), {})[r["damp"]] = r["plan"]["8"]["success"]
KM = [k for k in MO if k in MP and len(MP[k]) == 2]; mk = np.array([MO[k] for k in KM]); m1 = np.array([MP[k][1.0] for k in KM]); m01 = np.array([MP[k][0.1] for k in KM])
# ---- wind 13
WO, WM = {}, {}
for l in open("task2.jsonl"):
    r = json.loads(l)
    if r["task"] != "wind" or r["sim"]: continue
    if r["tag"] == "task2" and "once" in r and r["damp"] == 1.0: o = r["once"]["8"]; WO[key(r)] = (o["ch_start"] - o["ch_real"]) / (o["ch_start"] - o["ch_img"])
    if r["tag"] == "task2mpc" and "8" in r["plan"]: WM.setdefault(key(r), {})[r["damp"]] = r["plan"]["8"]["success"]
KW = [k for k in WO if k in WM and len(WM[k]) >= 2]; wk = np.array([WO[k] for k in KW]); w1 = np.array([WM[k][1.0] for k in KW]); w01 = np.array([WM[k][0.1] for k in KW])
print("CEM push", len(K), "MPPI", len(KM), "wind", len(KW))

# ===== Figure 1: two panels, full width
fig, ax = plt.subplots(1, 2, figsize=(6.9, 2.45))
A = ax[0]; A.plot([0, 1], [0, 1], color=GREY, lw=.8, ls="--", zorder=0)
A.scatter(a, b, s=16, c=BLUE, label=f"push, CEM ({len(K)} models)", edgecolor="white", lw=.4)
A.scatter(m1, m01, s=16, c=ORANGE, marker="s", label=f"push, MPPI ({len(KM)} models)", edgecolor="white", lw=.4)
A.scatter(w1, w01, s=20, c=GREEN, marker="^", label=f"wind, CEM ({len(KW)} models)", edgecolor="white", lw=.4)
A.set_xlabel("MPC success, model as trained"); A.set_ylabel("MPC success, disk motion ×0.1")
A.set_xlim(0, 1.02); A.set_ylim(0, 1.02); A.set_aspect("equal"); A.legend(loc="lower right", frameon=False, handletextpad=.2)
A.set_title("(a) Shrinking predicted motion raises success", loc="left")
B = ax[1]
B.scatter(kp, a, s=16, c=BLUE, edgecolor="white", lw=.4, label=f"push, CEM  r={pearsonr(kp, a)[0]:+.2f}")
B.scatter(mk, m1, s=16, c=ORANGE, marker="s", edgecolor="white", lw=.4, label=f"push, MPPI  r={pearsonr(mk, m1)[0]:+.2f}")
B.scatter(wk, w1, s=20, c=GREEN, marker="^", edgecolor="white", lw=.4, label=f"wind, CEM  r={pearsonr(wk, w1)[0]:+.2f}")
B.set_xlabel("kept share = real progress / promised progress"); B.set_ylabel("MPC success, model as trained")
B.set_ylim(0, 1.02); B.legend(loc="lower right", frameon=False, handletextpad=.2)
B.set_title("(b) One plan per start predicts MPC success", loc="left")
fig.tight_layout(w_pad=2.0); fig.savefig(OUT + "fig1_main.pdf"); plt.close(fig)

# ===== Figure 2: success vs scale, 6 base models and the simulator (H8, CEM)
bases = [(1000, 0.001, 1, 0.0), (500, 0.003, 1, 0.0), (300, 0.003, 1, 0.0), (200, 0.003, 1, 0.0), (150, 0.003, 1, 0.0), (500, 0.003, 1, 0.1)]
S = {bb: {} for bb in bases}
for bb in bases:
    if bb in M1: S[bb][1.0] = M1[bb]
    if bb in F: S[bb][0.1] = F[bb]
for l in open("damp.jsonl"):
    r = json.loads(l)
    if r["tag"] == "dampmpc" and key(r) in S and "8" in r["plan"]: S[key(r)][r["damp"]] = r["plan"]["8"]["success"]
sim = {}
for l in open("damp.jsonl"):
    r = json.loads(l)
    if r["tag"] == "simdamp" and "8" in r["plan"]: sim[r["damp"]] = r["plan"]["8"]["success"]
sim[1.0] = 0.9531
lab = {(1000, 0.001, 1, 0.0): "1000 steps", (500, 0.003, 1, 0.0): "500 steps", (300, 0.003, 1, 0.0): "300 steps", (200, 0.003, 1, 0.0): "200 steps",
       (150, 0.003, 1, 0.0): "150 steps", (500, 0.003, 1, 0.1): "500 steps, noisy"}
cols = plt.cm.viridis(np.linspace(0, .9, len(bases)))
fig, A = plt.subplots(figsize=(3.35, 2.3))
for c, bb in zip(cols, bases):
    d = sorted(x for x in S[bb] if x >= 0.1 and x in (0.1, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0)); A.plot(d, [S[bb][x] for x in d], "o-", ms=2.5, color=c, label=lab[bb])
d = sorted(x for x in sim if x >= 0.1); A.plot(d, [sim[x] for x in d], "k--", lw=1.6, label="true simulator")
A.set_xscale("log"); A.set_xticks([0.1, 0.25, 0.5, 1, 2]); A.set_xticklabels(["0.1", "0.25", "0.5", "1", "2"]); A.axvline(1, color=GREY, lw=.6, ls=":")
A.set_xlabel("scale on predicted disk motion"); A.set_ylabel("MPC success (H=8)"); A.set_ylim(0, 1.02)
A.legend(frameon=False, fontsize=6, ncol=2, loc="lower left", handlelength=1.6, columnspacing=.8)
fig.tight_layout(); fig.savefig(OUT + "fig2_scale.pdf"); plt.close(fig)

# ===== Figure 3: mechanism (H8 CEM): real progress per block vs imagined first-block progress
R = {}
for l in open("mech.jsonl"):
    r = json.loads(l)
    if not r["sim"]: R.setdefault((r["steps"], float(r["noise"])), {})[r["damp"]] = r["plan"]["8"]
fig, A = plt.subplots(figsize=(3.35, 2.6))
for c, (mm, nm) in zip((BLUE, ORANGE, RED), (((500, 0.0), "500 steps"), ((200, 0.0), "200 steps"), ((500, 0.1), "500 steps, noisy"))):
    d = sorted(R[mm]); A.plot(d, [R[mm][x]["prog1"] for x in d], "o-", ms=3, color=c, label=nm + ": real")
    A.plot(d, [R[mm][x]["img1"] for x in d], "x--", ms=3, color=c, lw=.9, label=nm + ": imagined")
A.set_xscale("log"); A.set_xticks([0.1, 0.5, 1, 2]); A.set_xticklabels(["0.1", "0.5", "1", "2"])
A.set_xlabel("scale on predicted disk motion"); A.set_ylabel("disk progress per block")
A.legend(frameon=False, fontsize=6, ncol=2, loc="upper center", bbox_to_anchor=(.45, -0.3), handlelength=1.8, columnspacing=.6)
fig.tight_layout(); fig.savefig(OUT + "fig3_mech.pdf"); plt.close(fig)

# ===== Figure 4: MPPI rule: kept share vs gain from shrinking
fig, A = plt.subplots(figsize=(3.35, 2.1)); g = m01 - m1
A.axhline(0, color=GREY, lw=.6); A.axvline(.64, color=RED, lw=.8, ls="--")
A.scatter(mk, g, s=14, c=np.where(g < -0.05, RED, ORANGE), edgecolor="white", lw=.4)
A.text(.63, .33, "shrink if kept share < .64", color=RED, fontsize=6.5, ha="right")
A.set_xlabel("kept share (MPPI, model as trained)"); A.set_ylabel("success gain from ×0.1")
fig.tight_layout(); fig.savefig(OUT + "fig4_mppi.pdf"); plt.close(fig)
print("CEM mean", a.mean().round(3), b.mean().round(3), "MPPI", m1.mean().round(3), m01.mean().round(3), "wind", w1.mean().round(3), w01.mean().round(3))

# ===== Figure 5: (a) planted errors in the simulator's imagination, push; (b) two-disk task, 12 models
P = {}
for l in open("plant.jsonl"):
    r = json.loads(l)
    if not r.get("tau"): P[(r["task"], r["sim_k"], r["sim_rot"], r.get("sim_reach") or 0.0, r["damp"])] = r["plan"]["8"]["success"]
conds = [("exact", 1.0, 0.0, 0.0), ("size\n×3", 3.0, 0.0, 0.0), ("reach\n+.06", 1.0, 0.0, 0.06), ("reach\n+.08", 1.0, 0.0, 0.08), ("turn\n30°", 1.0, 30.0, 0.0), ("turn\n60°", 1.0, 60.0, 0.0)]
Q = {}
for l in open("push2.jsonl"):
    r = json.loads(l)
    if r["tag"] != "p2b" or r["sim"] or "once" in r: continue
    Q.setdefault((r["steps"], r["roll"], r["noise"]), {})[r["damp"]] = r["plan"]["8"]["success"]
KQ = [k for k in Q if len(Q[k]) == 3]; q1 = np.array([Q[k][1.0] for k in KQ]); q05 = np.array([Q[k][0.5] for k in KQ]); q01 = np.array([Q[k][0.1] for k in KQ])
fig, ax = plt.subplots(1, 2, figsize=(6.9, 2.3), gridspec_kw={"width_ratios": [1.5, 1]})
A = ax[0]; x = np.arange(len(conds)); w = .38
A.bar(x - w / 2, [P[("push", k, t, re, 1.0)] for _, k, t, re in conds], w, color=GREY, label="as imagined (d=1)")
A.bar(x + w / 2, [P[("push", k, t, re, 0.1)] for _, k, t, re in conds], w, color=BLUE, label="disk motion ×0.1")
A.set_xticks(x); A.set_xticklabels([c[0] for c in conds]); A.set_ylim(0, 1.05); A.set_ylabel("MPC success")
A.legend(loc="upper right", frameon=False, ncol=2, bbox_to_anchor=(1, 1.12)); A.set_title("(a) Simulator with one planted error, push", loc="left", pad=12)
B = ax[1]; B.plot([0, 1], [0, 1], color=GREY, lw=.8, ls="--", zorder=0)
B.scatter(q1, q01, s=14, c=ORANGE, marker="s", edgecolor="white", lw=.4, label=f"×0.1 (mean {q01.mean():.2f})")
B.scatter(q1, q05, s=16, c=BLUE, edgecolor="white", lw=.4, label=f"×0.5 (mean {q05.mean():.2f})")
B.set_xlim(0, 1.02); B.set_ylim(0, 1.02); B.set_aspect("equal"); B.set_xlabel(f"success, as trained (mean {q1.mean():.2f})"); B.set_ylabel("success, motion shrunk")
B.legend(loc="lower right", frameon=False, handletextpad=.2); B.set_title(f"(b) Two disks, {len(KQ)} models", loc="left")
fig.tight_layout(w_pad=1.5); fig.savefig(OUT + "fig5_two.pdf"); plt.close(fig)

# ===== Figure 6: stop at the goal; dead zone (fixed-amount cut) vs scaling. (a) simulator, (b) learned-model means
def rows(f, **kw):
    for l in open(f):
        r = json.loads(l)
        if all(r.get(k, 0.0 if k == "tau" else None) == v for k, v in kw.items()): yield r
arms = [("as trained", dict(damp=1.0, tau=0.0), GREY), ("×0.5", dict(damp=0.5, tau=0.0), ORANGE), ("×0.1", dict(damp=0.1, tau=0.0), RED), ("dead zone .01", dict(damp=1.0, tau=0.01), BLUE)]
def sim(f, tag, **kw): return [np.mean([r["plan"]["8"]["success"] for r in rows(f, tag=tag, sim=True, sim_reach=0.0, **a, **kw)] or [np.nan]) for _, a, _ in arms]
SA = [("push,\nstop at goal", sim("stop.jsonl", "holdsim")), ("sliding\ndisk", [b if np.isnan(a) else a for a, b in zip(sim("stop.jsonl", "slidesim2"), sim("stop.jsonl", "slidesim", hold=False))]),
      ("two disks", [P[("push2", 1.0, 0.0, 0.0, 1.0)], P[("push2", 1.0, 0.0, 0.0, 0.5)], P[("push2", 1.0, 0.0, 0.0, 0.1)], next(rows("plant.jsonl", tag="p2dz", sim_reach=0.0, tau=0.01))["plan"]["8"]["success"]])]
def lm(f, tag, ks=None, **kw):
    D = {}
    for r in (r for r in rows(f, tag=tag, sim=False, **kw) if "8" in r.get("plan", {})):
        for i, (_, a, _) in enumerate(arms):
            if all(r.get(k, 0.0) == v for k, v in a.items()): D.setdefault((r["steps"], r["roll"], float(r["noise"])), {})[i] = r["plan"]["8"]["success"]
    return D
H6 = lm("stop.jsonl", "hold6"); S6 = lm("stop.jsonl", "slide6"); T2 = lm("push2.jsonl", "p2b")
for k, v in lm("push2.jsonl", "p2dz").items(): T2.setdefault(k, {}).update({3: v[3]} if 3 in v else {})
DZ = {}
for l in open("stop.jsonl"):
    r = json.loads(l)
    if r["tag"] == "dz37": DZ[key(r)] = np.mean(np.array(r["plan"]["8"]["ep_t"]) > 0) if "ep_t" in r["plan"]["8"] else r["plan"]["8"]["success"]
K37 = [k for k in K if k in DZ]
def mean_arms(D): return [np.mean([D[k][i] for k in D if i in D[k]]) if any(i in D[k] for k in D) else np.nan for i in range(4)], len(D)
LB = []
for name, D in [("push,\nstop at goal", H6), ("sliding\ndisk", S6), ("two disks", T2)]:
    m, n = mean_arms(D); LB.append((f"{name}\n({n} models)", m))
LB.append((f"push, original\nrule ({len(K37)} models)", [np.mean([M1[k] for k in K37]), np.nan, np.mean([F[k] for k in K37]), np.mean([DZ[k] for k in K37])]))
fig, ax = plt.subplots(1, 2, figsize=(6.9, 2.3), gridspec_kw={"width_ratios": [3, 4]}); w = .2
for j, (A, data, title) in enumerate([(ax[0], SA, "(a) True simulator"), (ax[1], LB, "(b) Learned models, mean success")]):
    x = np.arange(len(data))
    for i, (lab, _, c) in enumerate(arms):
        A.bar(x + (i - 1.5) * w, [d[1][i] for d in data], w, color=c, label=lab if j == 0 else None)
    A.set_xticks(x); A.set_xticklabels([d[0] for d in data]); A.set_ylim(0, 1.05); A.set_title(title, loc="left")
ax[0].set_ylabel("MPC success"); fig.legend(loc="upper center", ncol=4, frameon=False, bbox_to_anchor=(0.5, 1.02))
fig.tight_layout(rect=(0, 0, 1, 0.92), w_pad=1.5); fig.savefig(OUT + "fig6_stop.pdf"); plt.close(fig)
print("fig6 sim", [(d[0].replace(chr(10), " "), np.round(d[1], 2).tolist()) for d in SA]); print("fig6 learned", [(d[0].replace(chr(10), " "), np.round(d[1], 3).tolist()) for d in LB])
