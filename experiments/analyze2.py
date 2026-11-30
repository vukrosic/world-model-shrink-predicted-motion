"""Round 2: at equal one-move error, does the speed at which guesses get worse (from the 3-move test) predict the best
planning length? Uses every push / no-shaping model with 64 episodes per offset (rounds 1 and 2)."""
import json, numpy as np
from scipy.stats import spearmanr, rankdata
R = [json.loads(l) for l in open("results.jsonl")]; M = {}
for r in R:
    if r["task"] != "push" or r["shape"] != 0 or r["sim"] or r.get("tag") not in ("big", "kill1", "r2", "roll"): continue
    k = (r["steps"], r["width"], r["lr"], r["roll"], r.get("noise", 0)); d = M.setdefault(k, {"row": r, "s": {}})
    for H, v in r["plan"].items(): d["s"][int(H)] = v["success"]
X = []
for k, d in M.items():
    r, s = d["row"], d["s"]
    if not all(H in s for H in (1, 2, 4, 8)): continue
    e, eo = r["err"], r.get("err_obj")
    X.append(dict(k=k, err1=e[0], g3=e[2] / e[0], g8=e[7] / e[0], err3=e[2], err8=e[7], c=r["c"], s=s, top=max(s.values()), best=max((1, 2, 4, 8), key=lambda H: s[H]), gain84=s[8] - s[4], gain82=s[8] - s[2]))
def pspear(x, y, z):  # rank partial correlation of x and y with z held fixed
    rx, ry, rz = rankdata(x), rankdata(y), rankdata(z); res = lambda a: a - np.polyval(np.polyfit(rz, a, 1), rz)
    return np.corrcoef(res(rx), res(ry))[0, 1]
for floor in (0.3, 0.45):
    A = [x for x in X if x["top"] >= floor]; f = lambda n: np.array([x[n] for x in A])
    print(f"\n== {len(A)} models with best success >= {floor}")
    for t in ("best", "gain84", "gain82"):
        print(f"{t:>7}: spearman err1 {spearmanr(f('err1'), f(t))[0]:+.2f} | err3 {spearmanr(f('err3'), f(t))[0]:+.2f} | growth err3/err1 {spearmanr(f('g3'), f(t))[0]:+.2f} | c {spearmanr(f('c'), f(t))[0]:+.2f}"
              f" || with err1 held fixed: growth {pspear(f('g3'), f(t), f('err1')):+.2f}, err3 {pspear(f('err3'), f(t), f('err1')):+.2f}, c {pspear(f('c'), f(t), f('err1')):+.2f}, top success {pspear(f('top'), f(t), f('err1')):+.2f}")
print("\nmodels sorted by err1 (best success >= 0.3)")
for x in sorted([x for x in X if x["top"] >= 0.3], key=lambda x: x["err1"]):
    print(f"{str(x['k']):>32} err1 {x['err1']:.5f} err3/err1 {x['g3']:4.1f} err8/err1 {x['g8']:5.1f} | " + " ".join(f"{x['s'][H]:.2f}" for H in (1, 2, 4, 8)) + f" | best {x['best']} gain8-4 {x['gain84']:+.2f}")
