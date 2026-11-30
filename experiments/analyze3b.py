"""Round 3b: one plan from the same 128 start states for every model. Promised progress = start distance - imagined final
distance; real progress = start distance - real final distance. Joins with round 3 MPC success."""
import json, numpy as np
from scipy.stats import spearmanr, rankdata
R = [json.loads(l) for l in open("results.jsonl")]; O, P = {}, {}
for r in R:
    k = (r["steps"], r["lr"], r["roll"], r.get("noise", 0))
    if r.get("tag") == "once": O[k] = r
    if r.get("tag") == "r3": P.setdefault(k, {}).update({int(H): v["success"] for H, v in r["plan"].items()})
Hs = (1, 2, 4, 8, 12, 16); rows = []
print(f"{'model':>24} err1   g3  | real progress H1..H16            | promised progress H1..H16        | kept share H1..H16      | MPC best")
for k, r in sorted(O.items(), key=lambda kv: kv[1]["err"][0]):
    o = {int(H): v for H, v in r["once"].items()}; st = o[1]["ch_start"]
    real = [st - o[H]["ch_real"] for H in Hs]; prom = [st - o[H]["ch_img"] for H in Hs]; kept = [a / b if b > 0 else np.nan for a, b in zip(real, prom)]
    s = P.get(k, {}); best = max((1, 2, 4, 8), key=lambda H: s[H]) if s else None; top = max(s.values()) if s else 0
    print(f"{str(k):>24} {r['err'][0]:.5f} {r['err'][2]/r['err'][0]:4.1f} | " + " ".join(f"{x:+.3f}" for x in real) + " | " + " ".join(f"{x:+.3f}" for x in prom) + " | " + " ".join(f"{x:4.2f}" for x in kept) + f" | {best} ({top:.2f})")
    rows.append(dict(k=k, err1=r["err"][0], g3=r["err"][2] / r["err"][0], real=real, prom=prom, kept=kept, best=best, top=top, s=s, oneshot_best=Hs[int(np.argmax(real))]))
A = [x for x in rows if x["top"] >= 0.3]; f = lambda n: np.array([x[n] for x in A])
print(f"\n{len(A)} planning models")
print("spearman(MPC best H, one-shot best H by real progress):", round(spearmanr(f("best"), f("oneshot_best"))[0], 2))
for i, H in enumerate(Hs): print(f"H{H}: mean kept share {np.nanmean([x['kept'][i] for x in rows]):.2f}; spearman(kept share, 3-move growth) {spearmanr([x['kept'][i] for x in rows], [x['g3'] for x in rows])[0]:+.2f}, (kept share, err1) {spearmanr([x['kept'][i] for x in rows], [x['err1'] for x in rows])[0]:+.2f}")
for H, i in ((4, 2), (8, 3)):
    print(f"spearman(MPC success at H{H}, kept share at H{H}) over all models {spearmanr([x['s'][H] for x in rows if x['s']], [x['kept'][i] for x in rows if x['s']])[0]:+.2f}; real progress {spearmanr([x['s'][H] for x in rows if x['s']], [x['real'][i] for x in rows if x['s']])[0]:+.2f}")
g = lambda x: x["s"][8] - x["s"][4]
print("spearman(MPC gain H4->H8, real progress H8 - H4):", round(spearmanr([g(x) for x in A], [x["real"][3] - x["real"][2] for x in A])[0], 2), "| (gain, kept share H8 - H4):", round(spearmanr([g(x) for x in A], [x["kept"][3] - x["kept"][2] for x in A])[0], 2))
