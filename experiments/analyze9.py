"""Round 8: lengths 1-16. Full MPC per episode (mpcep.jsonl H1-8, longep.jsonl H12-16 run per offset) for the 24 models that plan.
Which cheap check picks the length? One-plan scores per start from ep.jsonl."""
import json, numpy as np
import world as W
from scipy.stats import spearmanr
Hs = (1, 2, 4, 8, 12, 16); M, SIM, E = {}, {}, {}
key = lambda r: (r["steps"], r["lr"], r["roll"], float(r["noise"]))
for l in open("mpcep.jsonl"):
    r = json.loads(l)
    if r["tag"] == "simep": SIM.update({int(H): np.array(v["ep_t"]) for H, v in r["plan"].items()}); continue
    M.setdefault(key(r), {}).update({int(H): np.array(v["ep_t"]) for H, v in r["plan"].items()})
half = {}
for l in open("longep.jsonl"):
    r = json.loads(l); [half.setdefault((key(r), int(H)), {}).update({r["offsets"] if "offsets" in r else len(half.get((key(r), int(H)), {})): np.array(v["ep_t"])}) for H, v in r["plan"].items()]
for (k, H), d in half.items(): M[k][H] = np.concatenate([d[i] for i in sorted(d)])
for l in open("ep.jsonl"):
    r = json.loads(l); E[key(r)] = {int(H): {q: np.array(v["ep"][q]) for q in ("img", "real", "start")} for H, v in r["once"].items()}
Ep = W.episodes("push", 64, 0, "tune"); S = np.concatenate([Ep[o][0] for o in (50, 75)]); G = np.concatenate([Ep[o][1] for o in (50, 75)])
u = lambda v: v / (np.linalg.norm(v, axis=1, keepdims=True) + 1e-9); behind = (u(S[:, 2:4] - S[:, :2]) * u(G[:, 2:4] - S[:, 2:4])).sum(1)
sim_hard = (SIM[8] > 0) & (SIM[1] <= 0)
A = [k for k in M if 12 in M[k] and 16 in M[k]]; succ = lambda k, H: (M[k][H] > 0).mean()
best = {k: max(Hs, key=lambda H: succ(k, H)) for k in A}
print(len(A), "models. full MPC best:", {H: sum(best[k] == H for k in A) for H in Hs})
print("mean success by length:", {H: round(np.mean([succ(k, H) for k in A]), 3) for H in Hs})
print(f"{'model':>22}" + "".join(f"{'H' + str(H):>6}" for H in Hs))
for k in sorted(A, key=lambda k: -max(succ(k, H) for H in Hs)): print(f"{str(k):>22}" + "".join(f"{succ(k, H):6.2f}" for H in Hs))
def report(nm, score, show=True):
    pick = {k: max(Hs, key=lambda H: score(k, H)) for k in A}; lost = np.mean([succ(k, best[k]) - succ(k, pick[k]) for k in A])
    if show: print(f"{nm:>46} picks {dict((H, sum(pick[k] == H for k in A)) for H in Hs)} agree {np.mean([pick[k] == best[k] for k in A]):.2f} lost {lost:.3f}")
    return lost
prog = lambda k, H, m: (E[k][H]["start"][m] - E[k][H]["real"][m]).mean()
kept = lambda k, H, m: prog(k, H, m) / max((E[k][H]["start"][m] - E[k][H]["img"][m]).mean(), 1e-6)
allm = np.ones(len(S), bool); mh = lambda k: (E[k][1]["start"] - E[k][1]["real"]) <= 0.005
print()
for lab, m in (("all", lambda k: allm), ("sim-hard", lambda k: sim_hard), ("geometry-hard", lambda k: behind < 0), ("model-hard", mh)):
    report("real progress, " + lab, lambda k, H: prog(k, H, m(k))); report("kept share, " + lab, lambda k, H: kept(k, H, m(k)))
for H in Hs: report(f"always H{H}", lambda k, h, H=H: h == H)
