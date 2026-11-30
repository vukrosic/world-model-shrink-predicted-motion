"""Round 7b: one-plan check restricted to hard starts. Hard labels: (a) simulator planner (needs H8, not H1),
(b) geometry only: the agent is not behind the disk (angle between agent->disk and disk->goal), (c) the model's own H1 one plan makes no real progress."""
import json, numpy as np
import world as W
from scipy.stats import spearmanr
Hs = (1, 2, 4, 8); M, SIM, E = {}, {}, {}
for l in open("mpcep.jsonl"):
    r = json.loads(l)
    if r["tag"] == "simep": SIM.update({int(H): np.array(v["ep_t"]) for H, v in r["plan"].items()}); continue
    M.setdefault((r["steps"], r["lr"], r["roll"], float(r["noise"])), {}).update({int(H): np.array(v["ep_t"]) for H, v in r["plan"].items()})
for l in open("ep.jsonl"):
    r = json.loads(l); E[(r["steps"], r["lr"], r["roll"], float(r["noise"]))] = {int(H): {q: np.array(v["ep"][q]) for q in ("img", "real", "start")} for H, v in r["once"].items()}
Ep = W.episodes("push", 64, 0, "tune"); S = np.concatenate([Ep[o][0] for o in (50, 75)]); G = np.concatenate([Ep[o][1] for o in (50, 75)])
u = lambda v: v / (np.linalg.norm(v, axis=1, keepdims=True) + 1e-9)
behind = (u(S[:, 2:4] - S[:, :2]) * u(G[:, 2:4] - S[:, 2:4])).sum(1)  # +1 = agent directly behind the disk, pushing toward goal
sim_hard = (SIM[8] > 0) & (SIM[1] <= 0)
print("geometry vs simulator label: mean 'behind' on easy", round(behind[SIM[1] > 0].mean(), 2), "on hard", round(behind[sim_hard].mean(), 2))
K = sorted(k for k in M if k in E); A = [k for k in K if max((M[k][H] > 0).mean() for H in Hs) >= 0.3]
best = {k: max(Hs, key=lambda H: (M[k][H] > 0).mean()) for k in A}; succ = lambda k, H: (M[k][H] > 0).mean()
def report(nm, score):
    pick = {k: max(Hs, key=lambda H: score(k, H)) for k in A}
    print(f"{nm:>44} picks {dict((H, sum(pick[k] == H for k in A)) for H in Hs)} agree {np.mean([pick[k] == best[k] for k in A]):.2f} lost {np.mean([succ(k, best[k]) - succ(k, pick[k]) for k in A]):.3f}")
print("full MPC best:", {H: sum(best[k] == H for k in A) for H in Hs}, f"({len(A)} models)")
prog = lambda k, H, m: (E[k][H]["start"][m] - E[k][H]["real"][m]).mean()
kept = lambda k, H, m: prog(k, H, m) / max((E[k][H]["start"][m] - E[k][H]["img"][m]).mean(), 1e-6)
allm = np.ones(len(S), bool)
for lab, m in (("all starts", lambda k: allm), ("simulator-hard", lambda k: sim_hard), ("geometry-hard (behind < 0)", lambda k: behind < 0),
               ("geometry-hard (behind < 0.5)", lambda k: behind < 0.5), ("model-hard (own H1 plan: no real progress)", lambda k: (E[k][1]["start"] - E[k][1]["real"]) <= 0.005)):
    report("real progress, " + lab, lambda k, H: prog(k, H, m(k)))
    report("kept share, " + lab, lambda k, H: kept(k, H, m(k)))
    report("solved by one plan, " + lab, lambda k, H: (E[k][H]["real"][m(k)] < W.THR["push"]).mean())
for H in Hs: report(f"always H{H}", lambda k, h, H=H: h == H)
