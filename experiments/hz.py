"""How far should a learned world model plan? One row = train one dynamics model, measure how fast its imagined
future loses its match with the real one, then plan with MPC at several horizons and record success.

python3 hz.py --task push --steps 400 --H 1,2,4,8 [--sim] [--width 64] [--lr 3e-3] [--tag x]

Match rho_k: cosine between imagined and real states at block k, both measured from the average real state
(pooled over held-out trajectories, states scaled per dimension). Kept share c = sqrt(rho_3 / rho_1).
Planner: CEM over H blocks, execute the first block, replan, for a fixed number of blocks per episode.
The cost is the task's plain distance on the imagined final state (rooms: straight-line distance, so a
short horizon gets stuck at the wall; push: disk distance plus a pull toward the disk, so a short horizon
can still find contact). --sim plans with the true simulator instead (the horizon curve with no model error).
"""
import argparse, json, os, time
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
import world as W

HERE = os.path.dirname(os.path.abspath(__file__)); torch.set_num_threads(1)


class RMS(nn.Module):
    def __init__(s, d): super().__init__(); s.g = nn.Parameter(torch.ones(d))
    def forward(s, x): return s.g * x * torch.rsqrt(x.square().mean(-1, keepdim=True) + 1e-6)


class Block(nn.Module):  # pre-norm SwiGLU residual block, no biases
    def __init__(s, d, h): super().__init__(); s.n = RMS(d); s.up = nn.Linear(d, 2 * h, bias=False); s.dn = nn.Linear(h, d, bias=False)
    def forward(s, x): u, v = s.up(s.n(x)).chunk(2, -1); return x + s.dn(F.silu(u) * v)


class Dyn(nn.Module):
    """Next scaled state = state + f(state, action)."""
    def __init__(s, sd, w, layers):
        super().__init__(); s.inp = nn.Linear(sd + 2, w); s.blocks = nn.Sequential(*[Block(w, 2 * w) for _ in range(layers)]); s.n = RMS(w); s.out = nn.Linear(w, sd)
        nn.init.zeros_(s.out.weight); nn.init.zeros_(s.out.bias)
    damp = 1.0; damp_b = None; nobj = 1; tau = 0.0; sdo = None; slide = False  # damp_b: separate scale for the second disk (push2); None = same as damp
    def forward(s, z, a):
        d = s.out(s.n(s.blocks(s.inp(torch.cat([z, a], -1)))))
        db = s.damp if s.damp_b is None else s.damp_b
        if s.nobj == 2 and (s.damp != 1.0 or db != 1.0): d = torch.cat([d[..., :2], s.damp * d[..., 2:4], db * d[..., 4:6], d[..., 6:]], -1)
        elif s.nobj == 1 and s.damp != 1.0: d = torch.cat([d[..., :2], s.damp * d[..., 2:4], d[..., 4:]], -1)
        if s.tau:  # dead zone: predicted disk moves shorter than tau (table units) become zero, longer ones shrink by tau (soft threshold); slide: its velocity change gets the same factor
            n = (d[..., 2:4] * s.sdo).norm(dim=-1, keepdim=True); f = (n - s.tau).clamp(min=0) / n.clamp(min=1e-9)
            g = 1
            if s.nobj == 2 and not s.slide: n2 = (d[..., 4:6] * s.sdo2).norm(dim=-1, keepdim=True); g = (n2 - s.tau).clamp(min=0) / n2.clamp(min=1e-9)  # push2: second disk gets its own dead zone
            d = torch.cat([d[..., :2], f * d[..., 2:4], (f if s.slide else g) * d[..., 4:6], d[..., 6:]], -1)
        return z + d


def train(task, a, X, U):
    torch.manual_seed(a.world); mu, sd = X.reshape(-1, X.shape[-1]).mean(0), X.reshape(-1, X.shape[-1]).std(0) + 1e-6
    Z = torch.from_numpy((X - mu) / sd); A = torch.from_numpy(U); m = Dyn(X.shape[-1], a.width, a.layers)
    opt = torch.optim.Adam(m.parameters(), a.lr); g = torch.Generator().manual_seed(a.world); N, T = U.shape[:2]
    for i in range(a.steps):
        lr = a.lr * min(1, (i + 1) / 20) * (1 if i < 0.8 * a.steps else (a.steps - i) / (0.2 * a.steps))
        for q in opt.param_groups: q["lr"] = lr
        n = torch.randint(0, N, (a.batch,), generator=g); t = torch.randint(0, T - a.roll + 1, (a.batch,), generator=g)
        z = Z[n, t]; loss = 0
        if a.noise: z = z + a.noise * torch.randn(z.shape, generator=g)  # start from a slightly wrong state, so the model learns to pull back toward real states
        for k in range(a.roll):
            z = m(z, A[n, t + k]); loss = loss + F.mse_loss(z, Z[n, t + k + 1])
        opt.zero_grad(); loss.backward(); opt.step()
    return m, mu.astype(np.float32), sd.astype(np.float32), float(loss.detach()) / a.roll


@torch.no_grad()
def match(m, Xh, Uh, mu, sd, K):
    """rho_k and sharpness s_k for k = 1..K from real starts with real actions."""
    Z = torch.from_numpy((Xh - mu) / sd); A = torch.from_numpy(Uh); z = Z[:, 0]; rho, sh, err, ro, eo = [], [], [], [], []
    cos = lambda p, q: float((p * q).sum() / (p.square().sum() * q.square().sum()).sqrt())
    for k in range(K):
        z = m(z, A[:, k]); r = Z[:, k + 1]; c0 = r.mean(0); p, q = z - c0, r - c0
        rho.append(cos(p, q)); sh.append(float(p.square().sum() / q.square().sum())); err.append(float((z - r).square().mean()))
        # object part only (push: disk position); its change from the start, since most rollouts never touch the disk
        if Z.shape[-1] > 2: d0 = Z[:, 0, 2:]; ro.append(cos(z[:, 2:] - d0, r[:, 2:] - d0)); eo.append(float((z[:, 2:] - r[:, 2:]).square().mean()))
    return rho, sh, err, ro, eo


def update(a, Ac, c, H):
    """CEM: mean and spread of the elite plans. MPPI: softmax-weighted mean over all plans, temperature = lam x cost spread per episode."""
    if a.planner == "mppi":
        w = torch.softmax(-(c - c.min(1, keepdim=True).values) / (a.lam * c.std(1, keepdim=True) + 1e-9), 1)[..., None, None]
        mu = (w * Ac).sum(1); return mu, ((w * (Ac - mu[:, None]) ** 2).sum(1)).sqrt().clamp(min=0.05)
    idx = c.topk(a.elite, 1, largest=False).indices; El = Ac.gather(1, idx[..., None, None].expand(-1, -1, H, 2)); return El.mean(1), El.std(1)


def tcost(task, z, mu_t, sd_t, g):
    """Planner cost on scaled model states z (..., sdim) against full goal states g (..., sdim): the task distance, without shaping."""
    x = z * sd_t + mu_t
    if task == "push2": return (x[..., 2:4] - g[..., 2:4]).norm(dim=-1) + (x[..., 4:6] - g[..., 4:6]).norm(dim=-1)
    if task == "slide": return (x[..., 2:4] + x[..., 4:6] / (1 - W.FR) - g[..., 2:4]).norm(dim=-1)
    return (x[..., 2:4] - g[..., 2:4]).norm(dim=-1)


RA0 = W.RA


def plan_success(task, a, H, model=None, mu=None, sd=None):
    """All offsets' episodes run as one batch; each episode stops counting after its own block budget.
    With a model the whole CEM loop stays in torch (cost = disk-to-goal distance, push without shaping)."""
    E = W.episodes(task, a.eps, a.world, "tune"); S = np.concatenate([E[o][0] for o in a.offsets]); G = np.concatenate([E[o][1] for o in a.offsets])
    Lep = np.concatenate([np.full(len(E[o][0]), 2 * o // W.SKIP + 2) for o in a.offsets]); Lep = np.minimum(Lep, a.budget) if a.budget else Lep; M = len(S); s = S.copy(); hit = np.zeros(M, bool); d = W.dist(task, s, G); tsol = np.full(M, -1)
    gen = torch.Generator().manual_seed(a.world * 100003 + H)
    if model is not None:
        mu_t, sd_t = torch.from_numpy(mu), torch.from_numpy(sd); gt = torch.from_numpy(G.astype(np.float32))[:, None]
    D = dict(n=0, ch_img=0., ch_real=0., ch_err=0., rd_img=0., rd_real=0., rd_err=0.)
    for r in range(int(Lep.max())):
        act = np.flatnonzero((r < Lep) & (~hit | a.hold))  # --hold: keep planning after a hit; success is judged at the end of the budget  # episodes already solved or out of time need no more planning
        if len(act) == 0: break
        m_ = len(act); sa = s[act]; mu_a = torch.zeros(m_, H, 2); std = torch.ones(m_, H, 2)
        with torch.inference_mode():
            if model is not None: z0 = (torch.from_numpy(sa.astype(np.float32)) - mu_t) / sd_t; ga = gt[act]
            for it in range(a.iters):
                Ac = (mu_a[:, None] + std[:, None] * torch.randn(m_, a.n, H, 2, generator=gen)).clamp(-1, 1)
                if model is not None:
                    z = z0[:, None].expand(m_, a.n, -1).reshape(m_ * a.n, -1); f = Ac.reshape(m_ * a.n, H, 2)
                    for t in range(H): z = model(z, f[:, t])
                    c = tcost(task, z.view(m_, a.n, -1), mu_t, sd_t, ga)
                else:
                    x = np.repeat(sa, a.n, 0); pl = Ac.reshape(m_ * a.n, H, 2).numpy().astype(np.float64)
                    for t in range(H):
                        k = 2 + 2 * (task in ("push2", "slide")); xp = x[:, 2:2 + k].copy(); W.RA = RA0 + a.sim_reach; x = W.block(task, x, pl[:, t]); W.RA = RA0  # sim_reach: imagined contact starts sim_reach farther out
                        if a.tau:  # simulator imagination with the dead zone on the disk move of this block
                            dl = x[:, 2:4] - xp[:, :2]; n = np.linalg.norm(dl, axis=1, keepdims=True); f = np.maximum(n - a.tau, 0) / np.maximum(n, 1e-9); x[:, 2:4] = xp[:, :2] + f * dl
                            if task == "slide": x[:, 4:6] = xp[:, 2:4] + f * (x[:, 4:6] - xp[:, 2:4])
                            if task == "push2": dl = x[:, 4:6] - xp[:, 2:4]; n = np.linalg.norm(dl, axis=1, keepdims=True); x[:, 4:6] = xp[:, 2:4] + np.maximum(n - a.tau, 0) / np.maximum(n, 1e-9) * dl
                        if a.damp != 1.0 or a.sim_k != 1.0 or a.sim_rot:  # simulator imagination with planted errors: disk motion x sim_k (size), rotated sim_rot degrees (direction), then x damp
                            dl = (x[:, 2:2 + k] - xp).reshape(len(x), -1, 2); th = np.radians(a.sim_rot); c_, s_ = np.cos(th), np.sin(th)
                            dl = np.stack([c_ * dl[..., 0] - s_ * dl[..., 1], s_ * dl[..., 0] + c_ * dl[..., 1]], -1); x[:, 2:2 + k] = xp + a.damp * a.sim_k * dl.reshape(len(x), -1)  # simulator imagination with shrunk disk motion (per block)
                    c = torch.from_numpy(cost_fn(task, x, np.repeat(G[act], a.n, 0), a.shape)).float().view(m_, a.n)
                if it == 0: Ar = Ac[:, 0].clone()  # one plain random plan per episode, for comparison with the chosen plan
                mu_a, std = update(a, Ac, c, H)
            if model is not None:  # imagined vs real outcome of the chosen plan, and model error on chosen vs random plans
                for nm, P in (("ch", mu_a), ("rd", Ar)):
                    z = z0.clone(); x = sa.copy(); Pn = P.numpy().astype(np.float64)
                    for t in range(H): z = model(z, P[:, t]); x = W.block(task, x, Pn[:, t])
                    xi = (z * sd_t + mu_t).numpy().astype(np.float64); g_ = G[act]
                    D[nm + "_img"] += W.dist(task, xi, g_).sum(); D[nm + "_real"] += W.dist(task, x, g_).sum(); D[nm + "_err"] += np.linalg.norm(xi[:, 2:4] - x[:, 2:4], axis=1).sum()
                D["n"] += m_
        a0 = mu_a[:, 0].numpy().astype(np.float64); s[act] = W.block(task, sa, a0)  # per executed block: push strength and real disk progress
        D["a_norm"] = D.get("a_norm", 0.) + np.linalg.norm(a0, axis=1).sum(); D["prog1"] = D.get("prog1", 0.) + (W.dist(task, sa, G[act]) - W.dist(task, s[act], G[act])).sum(); D["nb"] = D.get("nb", 0) + m_
        if model is not None:
            with torch.inference_mode(): zi = (model(z0, mu_a[:, 0]) * sd_t + mu_t).numpy().astype(np.float64)
            D["img1"] = D.get("img1", 0.) + (W.dist(task, sa, G[act]) - W.dist(task, zi, G[act])).sum()
        nh = act[W.dist(task, s[act], G[act]) < W.THR[task]]; tsol[nh] = r + 1; hit[nh] = True
    d = W.dist(task, s, G); nb = D.pop("nb", 1); per = {k: round(D.pop(k) / nb, 5) for k in ("a_norm", "prog1", "img1") if k in D}
    diag = {k: round(v / max(D["n"], 1), 5) for k, v in D.items() if k != "n"}; diag.update(per)
    if a.save_ep: diag["ep_t"] = tsol.tolist(); diag["ep_d"] = [round(float(v), 4) for v in d]
    if a.hold: diag["passed"] = round(float(hit.mean()), 4); return float((d < W.THR[task]).mean()), float(d.mean()), diag
    return float(hit.mean()), float(d.mean()), diag


def plan_once(task, a, H, model, mu, sd):
    """One CEM plan from every episode's start state (same states for every model). Returns how good the chosen plan looked
    in imagination vs reality, and the model's error on the chosen plan vs on random plans."""
    E = W.episodes(task, a.eps, a.world, "tune"); S = np.concatenate([E[o][0] for o in a.offsets]); G = np.concatenate([E[o][1] for o in a.offsets]); M = len(S)
    gen = torch.Generator().manual_seed(a.world * 7919 + H); mu_t, sd_t = torch.from_numpy(mu), torch.from_numpy(sd); gt = torch.from_numpy(G.astype(np.float32))[:, None]
    mu_a = torch.zeros(M, H, 2); std = torch.ones(M, H, 2)
    with torch.inference_mode():
        z0 = (torch.from_numpy(S.astype(np.float32)) - mu_t) / sd_t
        for it in range(a.iters):
            Ac = (mu_a[:, None] + std[:, None] * torch.randn(M, a.n, H, 2, generator=gen)).clamp(-1, 1)
            z = z0[:, None].expand(M, a.n, -1).reshape(M * a.n, -1); f = Ac.reshape(M * a.n, H, 2)
            for t in range(H): z = model(z, f[:, t])
            c = tcost(task, z.view(M, a.n, -1), mu_t, sd_t, gt)
            if it == 0: Ar = Ac[:, :8].reshape(M * 8, H, 2).clone()
            mu_a, std = update(a, Ac, c, H)
        out = {}
        for nm, P, S0, G0 in (("ch", mu_a, S, G), ("rd", Ar, np.repeat(S, 8, 0), np.repeat(G, 8, 0))):
            z = (torch.from_numpy(S0.astype(np.float32)) - mu_t) / sd_t; x = S0.copy(); Pn = P.numpy().astype(np.float64)
            for t in range(H): z = model(z, P[:, t]); x = W.block(task, x, Pn[:, t])
            xi = (z * sd_t + mu_t).numpy().astype(np.float64); di, dr = W.dist(task, xi, G0), W.dist(task, x, G0)
            out.update({nm + "_img": float(di.mean()), nm + "_real": float(dr.mean()), nm + "_err": float(np.linalg.norm(xi[:, 2:4] - x[:, 2:4], axis=1).mean()), nm + "_start": float(W.dist(task, S0, G0).mean())})
            if nm == "ch": ep = dict(img=[round(float(v), 4) for v in di], real=[round(float(v), 4) for v in dr], start=[round(float(v), 4) for v in W.dist(task, S0, G0)])
    out = {k: round(v, 5) for k, v in out.items()}
    if a.save_ep: out["ep"] = ep
    return out


def cost_fn(task, x, g, shape):
    if task in ("rooms", "reach", "push2", "slide"): return W.dist(task, x, g)
    rb = W.RBS[task]; u = W._unit(x[:, 2:4] - g[:, 2:4]); return W.dist(task, x, g) + shape * np.linalg.norm(x[:, :2] - (x[:, 2:4] + u * (W.RA + rb)), axis=1)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--task", default="push"); p.add_argument("--steps", type=int, default=400); p.add_argument("--width", type=int, default=64); p.add_argument("--layers", type=int, default=2)
    p.add_argument("--lr", type=float, default=3e-3); p.add_argument("--batch", type=int, default=128); p.add_argument("--roll", type=int, default=1); p.add_argument("--noise", type=float, default=0); p.add_argument("--ntraj", type=int, default=400)
    p.add_argument("--T", type=int, default=24); p.add_argument("--H", default="1,2,4,8"); p.add_argument("--sim", action="store_true"); p.add_argument("--world", type=int, default=0)
    p.add_argument("--eps", type=int, default=32); p.add_argument("--offsets", default="50,75"); p.add_argument("--n", type=int, default=64); p.add_argument("--iters", type=int, default=3); p.add_argument("--elite", type=int, default=6)
    p.add_argument("--shape", type=float, default=0.1); p.add_argument("--K", type=int, default=12); p.add_argument("--tag", default=""); p.add_argument("--once", action="store_true"); p.add_argument("--save_ep", action="store_true"); p.add_argument("--budget", type=int, default=0); p.add_argument("--damp", type=float, default=1.0); p.add_argument("--damp_b", type=float, default=None); p.add_argument("--sim_k", type=float, default=1.0); p.add_argument("--sim_rot", type=float, default=0.0); p.add_argument("--sim_reach", type=float, default=0.0); p.add_argument("--hold", action="store_true"); p.add_argument("--tau", type=float, default=0.0); p.add_argument("--planner", default="cem"); p.add_argument("--lam", type=float, default=0.3); p.add_argument("--out", default="results.jsonl")
    a = p.parse_args(); a.offsets = [int(x) for x in a.offsets.split(",")]; Hs = [int(x) for x in a.H.split(",") if int(x) > 0]; t0 = time.time()
    row = dict(tau=a.tau, hold=a.hold, planner=a.planner, lam=a.lam, damp=a.damp, damp_b=a.damp_b, sim_k=a.sim_k, sim_rot=a.sim_rot, sim_reach=a.sim_reach, task=a.task, sim=a.sim, steps=a.steps, width=a.width, layers=a.layers, lr=a.lr, batch=a.batch, roll=a.roll, noise=a.noise, ntraj=a.ntraj, world=a.world, n=a.n, iters=a.iters, shape=a.shape, tag=a.tag)
    m = mu = sd = None
    if not a.sim:
        X, U = W.collect(a.task, a.ntraj, a.T, a.world); Xh, Uh = W.collect(a.task, 256, a.K, 1000 + a.world)
        m, mu, sd, tl = train(a.task, a, X, U); m.damp = a.damp; m.damp_b = a.damp_b; m.nobj = 2 if a.task in ("push2", "slide") else 1; m.tau = a.tau; m.sdo = torch.from_numpy(sd[2:4]); m.sdo2 = torch.from_numpy(sd[4:6]) if a.task == "push2" else None; m.slide = a.task == "slide"; rho, sh, err, ro, eo = match(m, Xh, Uh, mu, sd, a.K)
        row.update(train_loss=round(tl, 5), rho=[round(r, 4) for r in rho], sharp=[round(x, 3) for x in sh], err=[round(e, 5) for e in err], c=round(float(np.sqrt(max(rho[2], 1e-6) / max(rho[0], 1e-6))), 4))
        if ro: row.update(err_obj=[round(e, 6) for e in eo], rho_obj=[round(r, 4) for r in ro], c_obj=round(float(np.sqrt(max(ro[2], 1e-6) / max(ro[0], 1e-6))), 4))
    t1 = time.time(); res = {}
    if a.once:
        row.update(once={H: plan_once(a.task, a, H, m, mu, sd) for H in (1, 2, 4, 8, 12, 16)}, train_s=round(t1 - t0, 2), plan_s=round(time.time() - t1, 2))
        open(os.path.join(HERE, a.out), "a").write(json.dumps(row) + "\n"); print(a.steps, a.roll, a.noise, " ".join(f"H{H}: img {v['ch_img']:.3f} real {v['ch_real']:.3f} err ch/rd {v['ch_err']:.3f}/{v['rd_err']:.3f}" for H, v in row["once"].items()), f"| {row['plan_s']} s"); return
    for H in Hs: sr, dm, dg = plan_success(a.task, a, H, m, mu, sd); res[H] = dict(success=round(sr, 4), dist=round(dm, 4), **dg)
    row.update(plan=res, train_s=round(t1 - t0, 2), plan_s=round(time.time() - t1, 2))
    open(os.path.join(HERE, a.out), "a").write(json.dumps(row) + "\n")
    print(f"{a.task} sim={a.sim} steps={a.steps} w={a.width} c={row.get('c')} rho1={row.get('rho', [None])[0]} obj rho1={row.get('rho_obj', [None])[0]} c_obj={row.get('c_obj')} | " + " ".join(f"H{H}:{v['success']:.2f}" for H, v in res.items()) + f" | {row['train_s']}+{row['plan_s']} s")


if __name__ == "__main__": main()
