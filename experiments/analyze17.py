"""Round 12: MPPI on all 37 models, H8, motion scale 1 vs 0.1. Rule: shrink only when the one-plan kept share (MPPI, unshrunk) is below t.
Threshold t chosen leave-one-out (fit on 36 models, apply to the held-out one)."""
import json, numpy as np
from scipy.stats import spearmanr
key = lambda r: (r["steps"], r["lr"], r["roll"], float(r["noise"])); O, P = {}, {}
for l in open("mppi37.jsonl"):
    r = json.loads(l)
    if r["tag"] == "m37once": o = r["once"]["8"]; O[key(r)] = (o["ch_start"] - o["ch_real"]) / (o["ch_start"] - o["ch_img"])
    else: P.setdefault(key(r), {})[r["damp"]] = r["plan"]["8"]["success"]
K = [k for k in O if k in P and len(P[k]) == 2]; kept = np.array([O[k] for k in K]); s1 = np.array([P[k][1.0] for k in K]); s01 = np.array([P[k][0.1] for k in K]); g = s01 - s1
print(len(K), "models. MPPI H8 mean: scale 1", s1.mean().round(3), " scale 0.1", s01.mean().round(3), " best of the two per model", np.maximum(s1, s01).mean().round(3))
print(f"gain >.05: {(g > .05).sum()}, loss >.05: {(g < -.05).sum()}, min {g.min():+.2f} max {g.max():+.2f}")
print(f"Spearman kept share vs MPPI success (scale 1): {spearmanr(kept, s1)[0]:+.2f};  vs gain from shrinking: {spearmanr(kept, g)[0]:+.2f}")
lo = s1 > 0.3
print(f"  among models with MPPI success > .3 ({lo.sum()}): kept vs gain {spearmanr(kept[lo], g[lo])[0]:+.2f}")
ts = np.unique(np.round(kept, 3))
def gain_rule(t, idx): return np.where(kept[idx] < t, s01[idx], s1[idx]).mean()
loo = []
for i in range(len(K)):
    tr = np.array([j for j in range(len(K)) if j != i]); t = max(ts, key=lambda t: gain_rule(t, tr)); loo.append(s01[i] if kept[i] < t else s1[i])
print(f"leave-one-out rule: mean success {np.mean(loo):.3f}  (never shrink {s1.mean():.3f}, always shrink {s01.mean():.3f}, oracle {np.maximum(s1, s01).mean():.3f})")
t_all = max(ts, key=lambda t: gain_rule(t, np.arange(len(K)))); print(f"threshold on all models: kept share < {t_all:.2f} -> shrink ({(kept < t_all).sum()} models)")
for k in sorted(K, key=lambda k: -O[k]): print(f"{str(k):>24} kept {O[k]:.2f}  scale1 {P[k][1.0]:.2f}  scale0.1 {P[k][0.1]:.2f}")
