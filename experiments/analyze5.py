"""Round 6b: how many start states does the one-plan check need? Subsample the 128 starts of each model's one plan (ep.jsonl,
tag once-ep), recompute kept share, and correlate with round-3 MPC success at the same length across the 37 models."""
import json, numpy as np
from scipy.stats import spearmanr
P, E = {}, {}
for l in open("results.jsonl"):
    r = json.loads(l); k = (r["steps"], r["lr"], r["roll"], float(r.get("noise", 0)))
    if r.get("tag") == "r3": P.setdefault(k, {}).update({int(H): v["success"] for H, v in r["plan"].items()})
for l in open("ep.jsonl"):
    r = json.loads(l); E[(r["steps"], r["lr"], r["roll"], float(r["noise"]))] = {int(H): {q: np.array(v["ep"][q]) for q in ("img", "real", "start")} for H, v in r["once"].items()}
K = sorted(k for k in E if k in P); print(len(K), "models")
rng = np.random.default_rng(0); Hs = (1, 2, 4, 8)
kept = lambda e, i: (e["start"][i] - e["real"][i]).mean() / max((e["start"][i] - e["img"][i]).mean(), 1e-6)
print(f"{'starts':>6} " + " ".join(f"{'H' + str(H) + ' mean / 10th pct':>20}" for H in Hs))
for N in (4, 8, 16, 32, 64, 128):
    cells = []
    for H in Hs:
        y = [P[k][H] for k in K]
        rs = [spearmanr([kept(E[k][H], idx) for k in K], y)[0] for idx in (rng.choice(128, N, replace=False) for _ in range(200 if N < 128 else 1))]
        cells.append(f"{np.mean(rs):+.2f} / {np.percentile(rs, 10):+.2f}")
    print(f"{N:>6} " + " ".join(f"{c:>20}" for c in cells))
