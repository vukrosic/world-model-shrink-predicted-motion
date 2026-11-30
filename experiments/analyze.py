"""Kill test: across learned models, does the horizon that plans best move with the match-decay rate?
Groups results.jsonl rows (64 episodes per offset, push, no shaping) by model, then rank-correlates."""
import json, numpy as np
from scipy.stats import spearmanr
R = [json.loads(l) for l in open("results.jsonl")]
M = {}
for r in R:
    if r["task"] != "push" or r["shape"] != 0 or r.get("tag") not in ("big", "kill1"): continue
    k = ("sim",) if r["sim"] else (r["steps"], r["width"], r["lr"]); M.setdefault(k, {"row": r, "s": {}})
    for H, v in r["plan"].items(): M[k]["s"][int(H)] = v["success"]
rows = []
print(f"{'model':>22} {'c':>7} {'1-c':>8} {'rho1':>7} {'objrho1':>7} {'err1':>8} {'err8':>8} | " + " ".join(f"H{H:<3}" for H in (1, 2, 4, 8, 12)) + " | bestH gain8-2")
for k, d in sorted(M.items(), key=lambda kv: kv[1]["row"].get("c", 2)):
    r, s = d["row"], d["s"]; Hs = [H for H in (1, 2, 4, 8) if H in s]; best = max(Hs, key=lambda H: s[H]); g = s.get(8, np.nan) - s.get(2, np.nan); top = max(s.values())
    print(f"{str(k):>22} {r.get('c', 1):7.4f} {1 - r.get('c', 1):8.5f} {r.get('rho', [1])[0]:7.4f} {r.get('rho_obj', [1])[0]:7.3f} {r.get('err', [0])[0]:8.5f} {r.get('err', [0]*8)[7]:8.5f} | " + " ".join(f"{s.get(H, float('nan')):.2f}" for H in (1, 2, 4, 8, 12)) + f" | {best:>3} {g:+.2f}")
    if k != ("sim",) and top >= 0.3: rows.append((r["c"], r["rho_obj"][0], r["err"][7], best, g, top))
a = np.array(rows); print(f"\n{len(a)} learned models that plan at all (best success >= 0.3)")
for j, n in ((0, "c"), (1, "object rho1"), (2, "err at block 8"), (5, "best success")):
    print(f"spearman({n}, best H) = {spearmanr(a[:, j], a[:, 3])[0]:+.2f}   spearman({n}, gain H8-H2) = {spearmanr(a[:, j], a[:, 4])[0]:+.2f}")
