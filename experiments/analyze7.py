"""Round 7: where does the gain from planning further come from? Per-episode full MPC (mpcep.jsonl, tag r3ep) for 37 models.
Each start is labelled by the true simulator planner: easy = solved planning 1 block ahead; hard = needs 8 blocks (H8 solves, H1 not)."""
import json, numpy as np
from scipy.stats import spearmanr
Hs = (1, 2, 4, 8); M, SIM = {}, {}
for l in open("mpcep.jsonl"):
    r = json.loads(l)
    if r["tag"] == "simep": SIM.update({int(H): np.array(v["ep_t"]) for H, v in r["plan"].items()}); continue
    k = (r["steps"], r["lr"], r["roll"], float(r["noise"])); M.setdefault(k, {}).update({int(H): np.array(v["ep_t"]) for H, v in r["plan"].items()})
easy = SIM[1] > 0; hard = (SIM[8] > 0) & ~easy; none = SIM[8] <= 0
print(f"starts: easy {easy.sum()}, hard {hard.sum()}, simulator fails {none.sum()}; simulator solve block, easy {SIM[1][easy].mean():.1f}, hard (H8) {SIM[8][hard].mean():.1f}")
K = sorted(M); A = [k for k in K if max((M[k][H] > 0).mean() for H in Hs) >= 0.3]; print(len(K), "models,", len(A), "plan")
print(f"\n{'':>14}" + "".join(f"{'H' + str(H):>8}" for H in Hs))
for nm, msk in (("easy", easy), ("hard", hard), ("sim fails", none), ("all", np.ones_like(easy))):
    print(f"{nm:>14}" + "".join(f"{np.mean([(M[k][H][msk] > 0).mean() for k in A]):8.3f}" for H in Hs))
g = lambda k, msk: (M[k][8][msk] > 0).mean() - (M[k][4][msk] > 0).mean()
print(f"\nmean gain H4->H8: easy {np.mean([g(k, easy) for k in A]):+.3f}, hard {np.mean([g(k, hard) for k in A]):+.3f}, sim fails {np.mean([g(k, none) for k in A]):+.3f}")
g2 = lambda k, msk: (M[k][8][msk] > 0).mean() - (M[k][2][msk] > 0).mean()
print(f"mean gain H2->H8: easy {np.mean([g2(k, easy) for k in A]):+.3f}, hard {np.mean([g2(k, hard) for k in A]):+.3f}")
print("\nsolve block among solved episodes (planning models):")
for H in Hs: print(f"  H{H}: easy {np.mean([M[k][H][easy & (M[k][H] > 0)].mean() for k in A]):.1f}  hard {np.mean([M[k][H][hard & (M[k][H] > 0)].mean() for k in A]):.1f}")
print("\nfraction of all solves that happen after block 6:", {H: round(np.mean([(M[k][H] > 6).sum() / max((M[k][H] > 0).sum(), 1) for k in A]), 2) for H in Hs})
best = {k: max(Hs, key=lambda H: (M[k][H] > 0).mean()) for k in A}
for nm, msk in (("easy", easy), ("hard", hard)):
    pick = {k: max(Hs, key=lambda H: (M[k][H][msk] > 0).mean()) for k in A}
    print(f"best length on {nm} starts only agrees with overall best: {np.mean([pick[k] == best[k] for k in A]):.2f}, picks {dict((H, sum(pick[k] == H for k in A)) for H in Hs)}")
