"""Round 8d: promise growth. Promised progress of one plan (imagination only, no real execution) at long vs short length."""
import numpy as np
from scipy.stats import spearmanr
exec(open("analyze11.py").read().split("for nm in (")[0])
pr = lambda k, H: (E[k][H]["start"] - E[k][H]["img"]).mean()
C2 = {"-promise P16/P4 (no real run)": lambda k: -pr(k, 16) / pr(k, 4), "-promise P8/P4 (no real run)": lambda k: -pr(k, 8) / pr(k, 4),
      "-promise P16 (no real run)": lambda k: -pr(k, 16), "-promise P8": lambda k: -pr(k, 8), "kept share H4": C["kept share H4 (one plan)"], "-err3": C["-err3"]}
print(f"{'candidate':>32} {'gain H4->H12':>13} {'long-vs-short':>14} {'log2 best H':>12} {'top success':>12} {'LOO lost':>9}")
for nm, f in C2.items():
    x = [f(k) for k in A]
    print(f"{nm:>32} " + " ".join(f"{spearmanr(x, [t[k] for k in A])[0]:+13.2f}" for t in (long_gain, long_gain8, lb, top)) + f" {loo(f):9.3f}")
