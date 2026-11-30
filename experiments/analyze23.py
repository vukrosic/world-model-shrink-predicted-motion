"""Round 15: dead zone (predicted disk moves shorter than tau set to zero) vs scale 0.1 on the 37 push models, CEM H8, original success rule.
Compares with fix37 (scale 0.1) and mpcep (scale 1); kept share from ep.jsonl."""
import json, numpy as np
from scipy.stats import spearmanr
key = lambda r: (r["steps"], r["lr"], r["roll"], float(r["noise"]))
E, M1, F, Z = {}, {}, {}, {}
for l in open("ep.jsonl"):
    r = json.loads(l); o = r["once"]["8"]["ep"]; E[key(r)] = np.mean(np.array(o["start"]) - o["real"]) / np.mean(np.array(o["start"]) - o["img"])
for l in open("mpcep.jsonl"):
    r = json.loads(l)
    if r["tag"] != "simep" and "8" in r["plan"]: M1[key(r)] = np.mean(np.array(r["plan"]["8"]["ep_t"]) > 0)
for l in open("damp.jsonl"):
    r = json.loads(l)
    if r["tag"] == "fix37" and "8" in r["plan"]: F[key(r)] = np.mean(np.array(r["plan"]["8"]["ep_t"]) > 0)
for l in open("stop.jsonl"):
    r = json.loads(l)
    if r["tag"] == "dz37": Z[key(r)] = r["plan"]["8"]["success"]
K = sorted(Z, key=lambda k: -E[k]); a = np.array([M1[k] for k in K]); b = np.array([F[k] for k in K]); z = np.array([Z[k] for k in K]); kp = np.array([E[k] for k in K])
print("steps lr roll noise | kept | d1 | x0.1 | dz.01")
for k, x, y, w, q in zip(K, a, b, z, kp): print(*k, f"| {q:.2f} | {x:.2f} | {y:.2f} | {w:.2f}")
print(f"n={len(K)} mean d1 {a.mean():.3f}  x0.1 {b.mean():.3f}  dz {z.mean():.3f}  best-of(x0.1,dz) {np.maximum(b, z).mean():.3f}")
for nm, v in (("x0.1", b), ("dz", z)): print(f"{nm}: gain>.05 {(v - a > .05).sum()}, loss>.05 {(v - a < -.05).sum()}, max loss {np.min(v - a):+.2f}")
nz = np.array([k[3] == 0 for k in K]); print(f"noise 0 (n={nz.sum()}): d1 {a[nz].mean():.3f} x0.1 {b[nz].mean():.3f} dz {z[nz].mean():.3f}; noise .1 (n={(~nz).sum()}): d1 {a[~nz].mean():.3f} x0.1 {b[~nz].mean():.3f} dz {z[~nz].mean():.3f}")
print(f"dz - x0.1 vs kept share: spearman {spearmanr(kp, z - b)[0]:+.2f}")
