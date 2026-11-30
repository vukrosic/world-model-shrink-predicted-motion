"""Round 8e: over all 37 models, does promised progress alone (no real execution) rank MPC success like kept share does?"""
import json, numpy as np
from scipy.stats import spearmanr
exec(open("analyze9.py").read().split("A = [k for k")[0])
K = [k for k in M if k in E]; Hs4 = (1, 2, 4, 8); succ = lambda k, H: (M[k][H] > 0).mean()
pr = lambda k, H: (E[k][H]["start"] - E[k][H]["img"]).mean(); rp = lambda k, H: (E[k][H]["start"] - E[k][H]["real"]).mean()
print(len(K), "models")
for nm, f in (("kept share", lambda k, H: rp(k, H) / pr(k, H)), ("-promised (no real run)", lambda k, H: -pr(k, H)), ("real progress", rp),
              ("-promised at H16 (no real run)", lambda k, H: -pr(k, 16)), ("-promise growth P16/P4", lambda k, H: -pr(k, 16) / pr(k, 4))):
    print(f"{nm:>32} " + " ".join(f"H{H} {spearmanr([f(k, H) for k in K], [succ(k, H) for k in K])[0]:+.2f}" for H in Hs4))
print("\npromised vs real progress, mean over models by length:")
for H in Hs: print(f"  H{H}: promised {np.mean([pr(k, H) for k in K]):.3f} (range {min(pr(k, H) for k in K):.3f}-{max(pr(k, H) for k in K):.3f}), real {np.mean([rp(k, H) for k in K]):.3f} (range {min(rp(k, H) for k in K):.3f}-{max(rp(k, H) for k in K):.3f})")
