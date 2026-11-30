"""Round 3: why planning too far hurts. For each model and planning length: the model's error on the plan it chose vs on a
random plan (exploit ratio), and how much better the chosen plan looked in imagination than it was in reality."""
import json, numpy as np
from scipy.stats import spearmanr
R = [json.loads(l) for l in open("results.jsonl")]; M = {}
for r in R:
    if r.get("tag") != "r3": continue
    k = (r["steps"], r["lr"], r["roll"], r["noise"]); d = M.setdefault(k, {"row": r, "p": {}}); d["p"].update({int(H): v for H, v in r["plan"].items()})
print(f"{'model (steps,lr,roll,noise)':>28} err1    g3  | success H1 H2 H4 H8 | exploit ratio H1 H2 H4 H8 | real-imagined gap H1 H2 H4 H8")
rows = []
for k, d in sorted(M.items(), key=lambda kv: kv[1]["row"]["err"][0]):
    r, p = d["row"], d["p"]; e = r["err"]; Hs = (1, 2, 4, 8)
    ex = [p[H]["ch_err"] / p[H]["rd_err"] for H in Hs]; gap = [p[H]["ch_real"] - p[H]["ch_img"] for H in Hs]
    print(f"{str(k):>28} {e[0]:.5f} {e[2]/e[0]:4.1f} | " + " ".join(f"{p[H]['success']:.2f}" for H in Hs) + " | " + " ".join(f"{x:4.2f}" for x in ex) + " | " + " ".join(f"{x:+.3f}" for x in gap))
    for i, H in enumerate(Hs): rows.append(dict(k=k, H=H, s=p[H]["success"], ex=ex[i], gap=gap[i], cerr=p[H]["ch_err"], rerr=p[H]["rd_err"], img=p[H]["ch_img"], real=p[H]["ch_real"], err1=e[0], g3=e[2] / e[0]))
A = [x for x in rows]; f = lambda n, B=A: np.array([x[n] for x in B])
print(f"\nall {len(A)} (model, length) cells: mean exploit ratio by length:", {H: round(float(np.mean([x['ex'] for x in A if x['H'] == H])), 2) for H in (1, 2, 4, 8)})
print("mean real-imagined gap by length:", {H: round(float(np.mean([x['gap'] for x in A if x['H'] == H])), 3) for H in (1, 2, 4, 8)})
print("mean real cost of chosen plan by length:", {H: round(float(np.mean([x['real'] for x in A if x['H'] == H])), 3) for H in (1, 2, 4, 8)})
print("spearman(success, real-imagined gap) within each length:", {H: round(spearmanr([x['s'] for x in A if x['H'] == H], [x['gap'] for x in A if x['H'] == H])[0], 2) for H in (1, 2, 4, 8)})
print("spearman(success, chosen-plan error) within each length:", {H: round(spearmanr([x['s'] for x in A if x['H'] == H], [x['cerr'] for x in A if x['H'] == H])[0], 2) for H in (1, 2, 4, 8)})
print("spearman(success, exploit ratio) within each length:", {H: round(spearmanr([x['s'] for x in A if x['H'] == H], [x['ex'] for x in A if x['H'] == H])[0], 2) for H in (1, 2, 4, 8)})
# does the change in success from H4 to H8 follow the change in chosen-plan error?
D = {}
for x in A: D.setdefault(x["k"], {})[x["H"]] = x
dd = [(v[8]["s"] - v[4]["s"], v[8]["cerr"] / v[4]["cerr"], v[8]["gap"] - v[4]["gap"], v[8]["img"] - v[4]["img"]) for v in D.values() if max(v[H]["s"] for H in v) >= 0.3]
dd = np.array(dd); print(f"\n{len(dd)} planning models: spearman(gain H4->H8, chosen-error ratio H8/H4) {spearmanr(dd[:,0], dd[:,1])[0]:+.2f}; (gain, gap change) {spearmanr(dd[:,0], dd[:,2])[0]:+.2f}; (gain, imagined improvement) {spearmanr(dd[:,0], -dd[:,3])[0]:+.2f}")
