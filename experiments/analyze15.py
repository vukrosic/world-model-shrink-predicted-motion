"""Round 9: calibration stress test. Scale the model's predicted disk motion by d after training (d<1 underpromises, d>1 overpromises).
6 base models x d in {0.5, 0.75, 1, 1.5, 2}. Does the one-plan check still rank full MPC success at H4 and H8?"""
import json, numpy as np
from scipy.stats import spearmanr
key = lambda r: (r["steps"], r["lr"], r["roll"], float(r["noise"]))
bases = [(1000, 0.001, 1, 0.0), (500, 0.003, 1, 0.0), (300, 0.003, 1, 0.0), (200, 0.003, 1, 0.0), (150, 0.003, 1, 0.0), (500, 0.003, 1, 0.1)]
O, P = {}, {}   # O[(base,d)] = once row, P[(base,d)][H] = success
def add_once(r, d): O[(key(r), d)] = r
for l in open("ep.jsonl"):
    r = json.loads(l)
    if key(r) in bases: add_once(r, 1.0)
for l in open("mpcep.jsonl"):
    r = json.loads(l)
    if r["tag"] != "simep" and key(r) in bases: P.setdefault((key(r), 1.0), {}).update({int(H): np.mean(np.array(v["ep_t"]) > 0) for H, v in r["plan"].items()})
for l in open("damp.jsonl"):
    r = json.loads(l); d = r["damp"]
    if r["tag"] == "damp": add_once(r, d)
    else: P.setdefault((key(r), d), {}).update({int(H): v["success"] for H, v in r["plan"].items()})
D = (0.5, 0.75, 1.0, 1.5, 2.0); V = [(b, d) for b in bases for d in D if (b, d) in O and (b, d) in P]
print(len(V), "variants")
ep = lambda v, H, q: np.array(O[v]["once"][str(H)]["ep"][q])
pr = lambda v, H: (ep(v, H, "start") - ep(v, H, "img")).mean(); rp = lambda v, H: (ep(v, H, "start") - ep(v, H, "real")).mean()
def rankagree(v, H):  # scale-free: do starts the model expects to go well actually go well? Spearman over 128 starts of promised vs real progress
    return spearmanr(ep(v, H, "start") - ep(v, H, "img"), ep(v, H, "start") - ep(v, H, "real"))[0]
def endrank(v, H):  # Spearman over starts of imagined final distance vs real final distance
    return spearmanr(ep(v, H, "img"), ep(v, H, "real"))[0]
M = {"kept share": lambda v, H: rp(v, H) / pr(v, H), "-|1-kept share|": lambda v, H: -abs(1 - rp(v, H) / pr(v, H)),
     "-promised": lambda v, H: -pr(v, H), "-promised H16": lambda v, H: -pr(v, 16), "real progress": rp,
     "-chosen-plan error": lambda v, H: -O[v]["once"][str(H)]["ch_err"], "-err3": lambda v, H: -O[v]["err"][2], "-disk err1": lambda v, H: -O[v]["err_obj"][0],
     "rank agree progress": rankagree, "rank agree end dist": endrank}
print("\nMPC success table (H4/H8):")
for b in bases: print(f"{str(b):>24} " + "  ".join(f"d{d}: {P[(b, d)][4]:.2f}/{P[(b, d)][8]:.2f}" for d in D if (b, d) in P))
print("\nkept share at H8 / promised H8 / real H8:")
for b in bases: print(f"{str(b):>24} " + "  ".join(f"d{d}: {rp((b, d), 8) / pr((b, d), 8):.2f}/{pr((b, d), 8):.3f}/{rp((b, d), 8):.3f}" for d in D if (b, d) in O))
print("\nA. Spearman with MPC success over all variants | B. mean within-base Spearman over the 5 scales")
for nm, f in M.items():
    a = [spearmanr([f(v, H) for v in V], [P[v][H] for v in V])[0] for H in (4, 8)]
    b = [np.nanmean([spearmanr([f((bb, d), H) for d in D], [P[(bb, d)][H] for d in D])[0] for bb in bases]) for H in (4, 8)]
    print(f"{nm:>22}  A: H4 {a[0]:+.2f} H8 {a[1]:+.2f}   B: H4 {b[0]:+.2f} H8 {b[1]:+.2f}")
