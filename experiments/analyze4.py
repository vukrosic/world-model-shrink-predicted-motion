"""Round 6: does the one-plan check beat plain error measures at predicting MPC success, and does it pick the planning length?
Uses round-3 MPC success (tag r3) and the one-plan run from 128 start states (tag once), 37 models."""
import json, numpy as np
from scipy.stats import spearmanr
R = [json.loads(l) for l in open("results.jsonl")]; O, P = {}, {}
for r in R:
    k = (r["steps"], r["lr"], r["roll"], r.get("noise", 0))
    if r.get("tag") == "once": O[k] = r
    if r.get("tag") == "r3": P.setdefault(k, {}).update({int(H): v["success"] for H, v in r["plan"].items()})
Hs = (1, 2, 4, 8); K = [k for k in O if k in P and all(H in P[k] for H in Hs)]
print(len(K), "models with both runs")

def once(k, H):
    o = O[k]["once"][str(H)]; st = o["ch_start"]; real = st - o["ch_real"]; prom = st - o["ch_img"]
    return dict(kept=real / prom if prom > 0 else np.nan, real=real, prom=prom, ch_err=o["ch_err"], rd_err=o["rd_err"],
                exploit=o["ch_err"] / o["rd_err"], gap=o["ch_real"] - o["ch_img"])

# measures that depend on H (from the one plan) and measures that do not (3-move test)
perH = {"kept share": lambda k, H: once(k, H)["kept"], "real progress (one plan)": lambda k, H: once(k, H)["real"],
        "-real-imagined gap": lambda k, H: -once(k, H)["gap"], "-error on chosen plan": lambda k, H: -once(k, H)["ch_err"],
        "-error on random plan": lambda k, H: -once(k, H)["rd_err"], "-exploit ratio": lambda k, H: -once(k, H)["exploit"]}
plain = {"-err1": lambda k, H: -O[k]["err"][0], "-err3": lambda k, H: -O[k]["err"][2], "-err8": lambda k, H: -O[k]["err"][7],
         "-err at H": lambda k, H: -O[k]["err"][H - 1], "-disk err1": lambda k, H: -O[k]["err_obj"][0], "-disk err8": lambda k, H: -O[k]["err_obj"][7]}
M = {**perH, **plain}

print("\nA. Spearman with MPC success at each length, across models")
print(f"{'measure':>26} " + " ".join(f"  H{H:<3}" for H in Hs) + "  mean-over-H")
for name, f in M.items():
    row = [spearmanr([f(k, H) for k in K], [P[k][H] for k in K])[0] for H in Hs]
    mean = spearmanr([np.mean([f(k, H) for H in Hs]) for k in K], [np.mean([P[k][H] for H in Hs]) for k in K])[0]
    print(f"{name:>26} " + " ".join(f"{x:+.2f} " for x in row) + f"  {mean:+.2f}")

print("\nB. Pooled over (model, length) pairs: one number per pair, Spearman with MPC success")
for name, f in M.items():
    print(f"{name:>26} {spearmanr([f(k, H) for k in K for H in Hs], [P[k][H] for k in K for H in Hs])[0]:+.2f}")

A = [k for k in K if max(P[k].values()) >= 0.3]
best = {k: max(Hs, key=lambda H: P[k][H]) for k in A}
print(f"\nC. Picking the length: {len(A)} models that plan (best success >= 0.3). MPC best length counts:",
      {H: sum(best[k] == H for k in A) for H in Hs})
for name, f in perH.items():
    pick = {k: max(Hs, key=lambda H: f(k, H)) for k in A}
    lost = np.mean([P[k][best[k]] - P[k][pick[k]] for k in A])
    print(f"{name:>26} picks {dict((H, sum(pick[k] == H for k in A)) for H in Hs)}  agree {np.mean([pick[k] == best[k] for k in A]):.2f}  success lost vs best {lost:.3f}")
for H in Hs: print(f"{'always H' + str(H):>26} success lost vs best {np.mean([P[k][best[k]] - P[k][H] for k in A]):.3f}")

print("\nD. Within one model, across lengths: mean Spearman over the 24 planning models (4 lengths each)")
for name, f in perH.items():
    print(f"{name:>26} {np.nanmean([spearmanr([f(k, H) for H in Hs], [P[k][H] for H in Hs])[0] for k in A]):+.2f}")
print("mean MPC success by length (planning models):", {H: round(np.mean([P[k][H] for k in A]), 3) for H in Hs})
print("mean kept share by length (planning models):", {H: round(np.nanmean([once(k, H)['kept'] for k in A]), 3) for H in Hs})
