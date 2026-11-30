"""Round 9b: shrink the model's imagined disk motion to 0.1x (fix) for all 37 models. Who gains, and does the one-plan check (run on the
unfixed model) predict the gain and the fixed success? Also H16 with the fix vs without for the 6 base models."""
import json, numpy as np
from scipy.stats import spearmanr
exec(open("analyze9.py").read().split("A = [k for k")[0])
F, F16 = {}, {}
for l in open("damp.jsonl"):
    r = json.loads(l)
    if r["tag"] == "fix37": F.setdefault(key(r), {}).update({int(H): np.array(v["ep_t"]) for H, v in r["plan"].items()})
    if r["tag"] == "damp16": F16.setdefault(key(r), []).append(np.array(r["plan"]["16"]["ep_t"]))
K = [k for k in F if k in M and k in E]; s1 = lambda k, H: (M[k][H] > 0).mean(); sf = lambda k, H: (F[k][H] > 0).mean()
pr = lambda k, H: (E[k][H]["start"] - E[k][H]["img"]).mean(); rp = lambda k, H: (E[k][H]["start"] - E[k][H]["real"]).mean(); kept = lambda k, H: rp(k, H) / pr(k, H)
print(len(K), "models")
for H in (4, 8):
    g = np.array([sf(k, H) - s1(k, H) for k in K])
    print(f"H{H}: mean success {np.mean([s1(k, H) for k in K]):.3f} -> {np.mean([sf(k, H) for k in K]):.3f}; gain mean {g.mean():+.3f}, models gaining >.05: {(g > .05).sum()}, losing >.05: {(g < -.05).sum()}, min {g.min():+.2f} max {g.max():+.2f}")
print("\nSpearman over models (all measures from the UNFIXED model's one-plan run):")
for nm, f in (("kept share", kept), ("-promised", lambda k, H: -pr(k, H)), ("real progress", rp), ("-disk err1", lambda k, H: -O1[k]["err_obj"][0] if False else 0)):
    if nm == "-disk err1": continue
    for H in (4, 8):
        print(f"{nm:>14} H{H}: vs unfixed success {spearmanr([f(k, H) for k in K], [s1(k, H) for k in K])[0]:+.2f}  vs fixed success {spearmanr([f(k, H) for k in K], [sf(k, H) for k in K])[0]:+.2f}  vs gain from fix {spearmanr([f(k, H) for k in K], [sf(k, H) - s1(k, H) for k in K])[0]:+.2f}")
print(f"unfixed success vs fixed success H8: {spearmanr([s1(k, 8) for k in K], [sf(k, 8) for k in K])[0]:+.2f}")
print("\nper model H4/H8 unfixed -> fixed, kept share H8:")
for k in sorted(K, key=lambda k: -sf(k, 8)): print(f"{str(k):>24} {s1(k, 4):.2f}/{s1(k, 8):.2f} -> {sf(k, 4):.2f}/{sf(k, 8):.2f}   kept {kept(k, 8):.2f}")
print("\nH4 vs H8 winner: unfixed", {h: sum((s1(k, 8) > s1(k, 4)) == (h == 8) for k in K) for h in (4, 8)}, " fixed", {h: sum((sf(k, 8) > sf(k, 4)) == (h == 8) for k in K) for h in (4, 8)})
print("\nH16 with fix vs without (6 base models), and H4/H8/H16 fixed:")
for k, v in F16.items():
    f16 = (np.concatenate(v) > 0).mean(); print(f"{str(k):>24} unfixed H4/H8/H16 {s1(k, 4):.2f}/{s1(k, 8):.2f}/{s1(k, 16) if 16 in M[k] else float('nan'):.2f}   fixed {sf(k, 4):.2f}/{sf(k, 8):.2f}/{f16:.2f}")
