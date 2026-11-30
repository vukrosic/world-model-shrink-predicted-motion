"""Round 14 analysis: two-disk task (push2, balanced data). Kept share (one plan per start, H8, model as trained) vs MPC success,
and the shrink gain, next to the one-disk push numbers. Direction cosine on contact from phantom.jsonl (last push2 rows)."""
import json, numpy as np
from scipy.stats import spearmanr, pearsonr

R = [json.loads(l) for l in open("push2.jsonl")]; R = [r for r in R if r["tag"] == "p2b" and not r["sim"]]
key = lambda r: (r["steps"], r["roll"], r["noise"])
K, S1, S01, S05 = {}, {}, {}, {}
for r in R:
    if "once" in r:
        o = r["once"]["8"]; K[key(r)] = (o["ch_start"] - o["ch_real"]) / (o["ch_start"] - o["ch_img"])
    elif r["damp"] == 1.0: S1[key(r)] = r["plan"]["8"]["success"]
    elif r["damp"] == 0.5: S05[key(r)] = r["plan"]["8"]["success"]
    else: S01[key(r)] = r["plan"]["8"]["success"]
C = {}
for l in open("phantom.jsonl"):
    r = json.loads(l)
    if r["task"] == "push2": C[(r["steps"], r["roll"], r["noise"])] = np.mean([r["d0"]["cos"], r["d1"]["cos"]])  # later rows (balanced data) overwrite earlier ones
ks = sorted(K, key=lambda k: -K[k])
print("steps roll noise | kept | d1 d0.1 gain | d0.5 gain | cos")
for k in ks: print(*k, f"| {K[k]:.2f} | {S1[k]:.2f} {S01[k]:.2f} {S01[k] - S1[k]:+.2f} | {S05[k]:.2f} {S05[k] - S1[k]:+.2f} |", f"{C[k]:.2f}" if k in C else "")
k_, a, b = np.array([K[k] for k in ks]), np.array([S1[k] for k in ks]), np.array([S01[k] for k in ks])
print(f"n={len(ks)} kept vs success: pearson {pearsonr(k_, a)[0]:+.2f} spearman {spearmanr(k_, a)[0]:+.2f}")
print(f"mean success d1 {a.mean():.3f} d0.1 {b.mean():.3f}; gain>.05: {(b - a > .05).sum()}, loss>.05: {(b - a < -.05).sum()}; kept vs gain spearman {spearmanr(k_, b - a)[0]:+.2f}")
c = np.array([S05[k] for k in ks]); print(f"d0.5: mean {c.mean():.3f}; gain>.05: {(c - a > .05).sum()}, loss>.05: {(c - a < -.05).sum()}, max {np.max(c - a):+.2f} min {np.min(c - a):+.2f}; among models with d1 success > .3: {a[a > .3].mean():.3f} -> {c[a > .3].mean():.3f} (n={(a > .3).sum()})")
