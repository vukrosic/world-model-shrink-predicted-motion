"""Round 8c: threshold rule, leave one model out. Rule: plan short length a if score < t, else long length b; (a, b, t) fitted on
the other 23 models to maximize their mean MPC success, applied to the held-out model."""
import numpy as np
exec(open("analyze10.py").read().split('print(f"{\'candidate\'')[0])
def loo(f):
    lost = []
    for k0 in A:
        tr = [k for k in A if k != k0]; xs = sorted(f(k) for k in tr); best_rule, bv = None, -1
        for a in Hs:
            for b in Hs:
                for t in [xs[0] - 1] + [(xs[i] + xs[i + 1]) / 2 for i in range(len(xs) - 1)] + [xs[-1] + 1]:
                    v = np.mean([succ(k, b if f(k) >= t else a) for k in tr])
                    if v > bv: bv, best_rule = v, (a, b, t)
        a, b, t = best_rule; lost.append(succ(k0, best[k0]) - succ(k0, b if f(k0) >= t else a))
    return np.mean(lost)
for nm in ("kept share H4 (one plan)", "kept share H8", "-err1", "-err3", "-disk err1", "MPC success at H4 (costly)"):
    print(f"{nm:>30} leave-one-out success lost {loo(C[nm]):.3f}")
print(f"{'best single length (H8)':>30} success lost {np.mean([succ(k, best[k]) - succ(k, 8) for k in A]):.3f}")
