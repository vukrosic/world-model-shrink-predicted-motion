"""Per-model curves: MPC success, one-plan kept share and promised / real progress over lengths 1-16."""
import numpy as np
exec(open("analyze10.py").read().split('print(f"{\'candidate\'')[0])
pr = lambda k, H, m: (E[k][H]["start"][m] - E[k][H]["img"][m]).mean()
print(f"{'model':>22} | MPC success H1..H16          | kept share                   | real progress                  | promised")
for k in sorted(A, key=lambda k: -top[k]):
    print(f"{str(k):>22} | " + " ".join(f"{succ(k, H):.2f}" for H in Hs) + " | " + " ".join(f"{kept(k, H, allm):.2f}" for H in Hs) + " | " + " ".join(f"{prog(k, H, allm):+.3f}"[1:] if prog(k,H,allm)>=0 else f"{prog(k, H, allm):.2f}" for H in Hs) + " | " + " ".join(f"{pr(k, H, allm):.3f}" for H in Hs))
