"""Round 8b: which single number tracks the gain from planning long (success at H12 minus H4) and the best length, across 24 models?"""
import json, numpy as np
from scipy.stats import spearmanr
exec(open("analyze9.py").read().split("print(len(A)")[0])
best = {k: max(Hs, key=lambda H: succ(k, H)) for k in A}
R = {key(json.loads(l)): json.loads(l) for l in open("results.jsonl") if json.loads(l).get("tag") == "once"}
long_gain = {k: succ(k, 12) - succ(k, 4) for k in A}; long_gain8 = {k: max(succ(k, 8), succ(k, 12), succ(k, 16)) - max(succ(k, 1), succ(k, 2), succ(k, 4)) for k in A}
lb = {k: np.log2(best[k]) for k in A}; top = {k: max(succ(k, H) for H in Hs) for k in A}
allm = np.ones(len(S), bool)
prog = lambda k, H, m: (E[k][H]["start"][m] - E[k][H]["real"][m]).mean()
kept = lambda k, H, m: prog(k, H, m) / max((E[k][H]["start"][m] - E[k][H]["img"][m]).mean(), 1e-6)
C = {"kept share H4 (one plan)": lambda k: kept(k, 4, allm), "kept share H8": lambda k: kept(k, 8, allm), "kept share H16": lambda k: kept(k, 16, allm),
     "kept H16 / kept H4": lambda k: kept(k, 16, allm) / kept(k, 4, allm), "real progress H16 - H4": lambda k: prog(k, 16, allm) - prog(k, 4, allm),
     "kept share H8, sim-hard": lambda k: kept(k, 8, sim_hard), "real progress H16 - H4, sim-hard": lambda k: prog(k, 16, sim_hard) - prog(k, 4, sim_hard),
     "-err1": lambda k: -R[k]["err"][0], "-err3": lambda k: -R[k]["err"][2], "-growth err3/err1": lambda k: -R[k]["err"][2] / R[k]["err"][0],
     "-disk err1": lambda k: -R[k]["err_obj"][0], "MPC success at H4 (costly)": lambda k: succ(k, 4)}
print(f"{'candidate':>36} {'gain H4->H12':>13} {'long-vs-short':>14} {'log2 best H':>12} {'top success':>12}")
for nm, f in C.items():
    x = [f(k) for k in A]
    print(f"{nm:>36} " + " ".join(f"{spearmanr(x, [t[k] for k in A])[0]:+13.2f}" for t in (long_gain, long_gain8, lb, top)))
