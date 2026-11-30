"""Round 14: why shrinking fails on two disks. Phantom motion test on held-out transitions.
For each disk, split held-out blocks into no-contact (the real disk does not move) and contact (it moves > 0.005).
phantom = mean predicted disk move on no-contact blocks; on contact blocks: predicted / real move size (over-promise)
and the cosine between predicted and real move (direction).
python3 analyze20.py --task push2 --steps 500 --noise 0.1"""
import argparse, json, numpy as np, torch, world as W, hz

p = argparse.ArgumentParser(); p.add_argument("--task", default="push"); p.add_argument("--steps", type=int, default=500); p.add_argument("--roll", type=int, default=1); p.add_argument("--noise", type=float, default=0)
q = p.parse_args()
a = argparse.Namespace(world=0, width=64, layers=2, lr=3e-3, batch=128, steps=q.steps, roll=q.roll, noise=q.noise)
X, U = W.collect(q.task, 400, 24, 0); m, mu, sd, _ = hz.train(q.task, a, X, U)
Xh, Uh = W.collect(q.task, 512, 12, 1000)
s0 = Xh[:, :-1].reshape(-1, X.shape[-1]); s1 = Xh[:, 1:].reshape(-1, X.shape[-1]); u = Uh.reshape(-1, 2)
with torch.no_grad(): z = m((torch.from_numpy(s0) - torch.from_numpy(mu)) / torch.from_numpy(sd), torch.from_numpy(u)).numpy() * sd + mu
row = dict(task=q.task, steps=q.steps, roll=q.roll, noise=q.noise)
for k, i in enumerate(range(2, X.shape[-1] if q.task == "push2" else 4, 2)):
    real = s1[:, i:i + 2] - s0[:, i:i + 2]; pred = z[:, i:i + 2] - s0[:, i:i + 2]; rn = np.linalg.norm(real, axis=1); pn = np.linalg.norm(pred, axis=1)
    nc, c = rn < 1e-6, rn > 0.005
    cos = (real[c] * pred[c]).sum(1) / np.maximum(rn[c] * pn[c], 1e-9)
    row[f"d{k}"] = dict(share_contact=round(float(c.mean()), 3), phantom=round(float(pn[nc].mean()), 5), real_contact=round(float(rn[c].mean()), 5),
                       pred_contact=round(float(pn[c].mean()), 5), cos=round(float(cos.mean()), 3), phantom_ratio=round(float(pn[nc].mean() / rn[c].mean()), 3))
print(json.dumps(row)); open("phantom.jsonl", "a").write(json.dumps(row) + "\n")
