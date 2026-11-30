"""Round 13b: wind task, 13 learned models. Kept share (one-plan check, unfixed model, H8) vs H8 CEM-MPC success at
scale 1 and 0.1. Does kept share rank the models, and does shrinking help?"""
import json, numpy as np
from scipy.stats import spearmanr, pearsonr
O, M = {}, {}
for l in open("task2.jsonl"):
    r = json.loads(l)
    if r["task"] != "wind" or r["sim"]: continue
    k = (r["steps"], r["lr"], r["roll"], r["noise"])
    if r["tag"] == "task2" and "once" in r and r["damp"] == 1.0:
        o = r["once"]["8"]; O[k] = (o["ch_start"] - o["ch_real"]) / (o["ch_start"] - o["ch_img"])
    if r["tag"] == "task2mpc" and "8" in r["plan"]: M.setdefault(k, {})[r["damp"]] = r["plan"]["8"]["success"]
K = sorted(k for k in O if k in M and 1.0 in M[k] and 0.1 in M[k])
kp = np.array([O[k] for k in K]); a = np.array([M[k][1.0] for k in K]); b = np.array([M[k][0.1] for k in K])
for k, x, y, z in zip(K, kp, a, b): print(k, f"kept {x:.3f}  d1 {y:.2f}  d0.1 {z:.2f}  gain {z-y:+.2f}")
print(len(K), "models")
print("kept vs success d1: spearman %.2f pearson %.2f" % (spearmanr(kp, a)[0], pearsonr(kp, a)[0]))
print("kept vs success d0.1: spearman %.2f" % spearmanr(kp, b)[0])
print("kept vs gain: spearman %.2f" % spearmanr(kp, b - a)[0])
print("mean d1 %.3f  d0.1 %.3f  gain>0.05: %d  loss>0.02: %d" % (a.mean(), b.mean(), (b - a > .05).sum(), (b - a < -.02).sum()))
for t in (.5, .64, .75): print("rule t=%.2f: %.3f  (shrunk %d)" % (t, np.where(kp < t, b, a).mean(), (kp < t).sum()))
print("oracle %.3f" % np.maximum(a, b).mean())
