"""Round 14: blurred contact in learned models. Held-out blocks binned by the gap between dot and disk edge at block start;
mean real and predicted disk move per bin, and the share of blocks where the model predicts a move > 0.005 while the real disk stays put.
python3 analyze22.py --task push --steps 500 --noise 0.1"""
import argparse, json, numpy as np, torch, world as W, hz

p = argparse.ArgumentParser(); p.add_argument("--task", default="push"); p.add_argument("--steps", type=int, default=500); p.add_argument("--roll", type=int, default=1); p.add_argument("--noise", type=float, default=0)
q = p.parse_args(); a = argparse.Namespace(world=0, width=64, layers=2, lr=3e-3, batch=128, steps=q.steps, roll=q.roll, noise=q.noise)
X, U = W.collect(q.task, 400, 24, 0); m, mu, sd, _ = hz.train(q.task, a, X, U); Xh, Uh = W.collect(q.task, 1024, 12, 1000)
s0 = Xh[:, :-1].reshape(-1, X.shape[-1]); s1 = Xh[:, 1:].reshape(-1, X.shape[-1]); u = Uh.reshape(-1, 2)
with torch.no_grad(): z = m((torch.from_numpy(s0) - torch.from_numpy(mu)) / torch.from_numpy(sd), torch.from_numpy(u)).numpy() * sd + mu
gap = np.linalg.norm(s0[:, :2] - s0[:, 2:4], axis=1) - W.RA - W.RB; rn = np.linalg.norm(s1[:, 2:4] - s0[:, 2:4], axis=1); pn = np.linalg.norm(z[:, 2:4] - s0[:, 2:4], axis=1)
bins = [(-1, 0.05), (0.05, 0.15), (0.15, 0.25), (0.25, 0.35), (0.35, 2)]  # one block moves the dot at most 0.2
row = dict(task=q.task, steps=q.steps, roll=q.roll, noise=q.noise, bins={})
for lo, hi in bins:
    i = (gap >= lo) & (gap < hi); still = i & (rn < 1e-6)
    row["bins"][f"{lo}-{hi}"] = dict(n=int(i.sum()), real=round(float(rn[i].mean()), 4), pred=round(float(pn[i].mean()), 4), false_move=round(float((pn[still] > 0.005).mean()), 3))
print(json.dumps(row)); open("contact.jsonl", "a").write(json.dumps(row) + "\n")
