"""Round 13a: does the MPPI-fit rule (shrink when kept share < .64) transfer to CEM without refitting? CEM kept share from ep.jsonl (H8),
CEM success at scale 1 (mpcep.jsonl) and 0.1 (damp.jsonl fix37), 37 models."""
import json, numpy as np
from scipy.stats import spearmanr
exec(open("analyze16.py").read().split('print(len(K), "models")')[0])
for H in (4, 8):
    kp = np.array([kept(k, H) for k in K]); a = np.array([s1(k, H) for k in K]); b = np.array([sf(k, H) for k in K])
    for t in (0.5, 0.64, 0.75):
        r = np.where(kp < t, b, a).mean(); print(f"H{H} t={t}: rule {r:.3f}  never {a.mean():.3f}  always {b.mean():.3f}  oracle {np.maximum(a, b).mean():.3f}  shrunk {(kp < t).sum()}")
