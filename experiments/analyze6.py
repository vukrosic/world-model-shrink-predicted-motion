"""Round 6c: a short MPC trial (6 replanning blocks instead of 22-32) from the same 128 starts. Does it rank models and pick
the planning length that full MPC (round 3) prefers?"""
import json, numpy as np
from scipy.stats import spearmanr
P, S = {}, {}
for l in open("results.jsonl"):
    r = json.loads(l); k = (r["steps"], r["lr"], r["roll"], float(r.get("noise", 0)))
    if r.get("tag") == "r3": P.setdefault(k, {}).update({int(H): v["success"] for H, v in r["plan"].items()})
for l in open("short.jsonl"):
    r = json.loads(l); S[(r["steps"], r["lr"], r["roll"], float(r["noise"]))] = {int(H): v for H, v in r["plan"].items()}
K = sorted(k for k in S if k in P); Hs = (1, 2, 4, 8); print(len(K), "models")
for nm, f in (("short success", lambda k, H: S[k][H]["success"]), ("-short final dist", lambda k, H: -S[k][H]["dist"])):
    print(f"{nm:>18} rank models, Spearman with full MPC success: " + " ".join(f"H{H} {spearmanr([f(k, H) for k in K], [P[k][H] for k in K])[0]:+.2f}" for H in Hs))
A = [k for k in K if max(P[k].values()) >= 0.3]; best = {k: max(Hs, key=lambda H: P[k][H]) for k in A}
for nm, f in (("short success", lambda k, H: S[k][H]["success"]), ("-short final dist", lambda k, H: -S[k][H]["dist"])):
    pick = {k: max(Hs, key=lambda H: f(k, H)) for k in A}
    print(f"{nm:>18} picks {dict((H, sum(pick[k] == H for k in A)) for H in Hs)} (full MPC best {dict((H, sum(best[k] == H for k in A)) for H in Hs)}) agree {np.mean([pick[k] == best[k] for k in A]):.2f} lost {np.mean([P[k][best[k]] - P[k][pick[k]] for k in A]):.3f}")
print("mean short success by H (planning models):", {H: round(np.mean([S[k][H]['success'] for k in A]), 3) for H in Hs})
print("mean full success by H (planning models):", {H: round(np.mean([P[k][H] for k in A]), 3) for H in Hs})
