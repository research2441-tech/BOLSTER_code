"""Conditional diffusion prior over the 72-number state, and its training loop.

The network predicts the clean state from a noised state, the time step and evidence computed from the
front end (2D joint residuals, joint rotations, camera, body, contact summary).
usage: python model.py [n_seeds]
"""
import os, sys, time
import numpy as np
import torch, torch.nn as nn
from equilibrium import *

T = 1000


def alpha_bar(t):                      # cosine schedule, t in [0,1]
    f = lambda u: np.cos((u + 0.008) / 1.008 * np.pi / 2) ** 2
    return np.clip(f(t) / f(0.0), 1e-5, 0.9999)


def evidence(pb, ob, kp=False):
    """conditioning vector from the front-end body and the scan. kp=True adds the 2D joint residuals (used
    only by the purely learned baselines; BOLSTER treats 2D joints as a measurement in the projection)"""
    n = len(ob["body"]); y0 = np.zeros((n, D)); e = pb.equil(y0, ob, jac=False)
    uv, q = project_px(e["P"], ob["c"], ob["Rc"], ob["f"])
    d = q[..., 2:].mean(1)
    res = np.clip((ob["kp"] - uv) / (15.0 * 2.8 / d)[:, None], -4, 4) * ob["conf"][..., None]
    R = ob["R"][:, :22, :, :2].reshape(n, -1)
    # evidence axes: where one unit of each translation direction moves the image
    hs = np.where(ob["kind"] == 1, SEATH, 0.0)
    h = (e["P"][:, [0, 1, 2, 3, 6, 9, 15, 4, 5, 7, 8], 2] - hs[:, None]) / 0.15
    f = np.c_[(np.c_[res.reshape(n, -1), ob["conf"]] if kp else np.zeros((n, 0))), R, ob["Rc"].reshape(n, -1), d - 2.8, ob["B"].reshape(n, -1),
              (ob["mass"] - 65)[:, None] / 12, (ob["scale"] - 1)[:, None] / 0.05, ob["kind"][:, None], pb.L.meta[ob["body"], 1][:, None] - 1.7,
              np.clip(h, -4, 6), np.clip(e["r"], -2, 4), e["st"][:, :3] * [10, 3, 40], np.zeros((n, 1))]          # last column: spare input, always zero
    return f.astype(np.float32)


class Net(nn.Module):
    def __init__(self, c, w=448, depth=3):
        super().__init__()
        self.inp = nn.Linear(c + D + 32, w)
        self.blocks = nn.ModuleList([nn.Sequential(nn.LayerNorm(w), nn.Linear(w, w), nn.SiLU(), nn.Dropout(0.15), nn.Linear(w, w)) for _ in range(depth)])
        self.out = nn.Sequential(nn.LayerNorm(w), nn.Linear(w, D))
        self.register_buffer("fr", 2.0 ** torch.arange(16) * 3.14159 / 8)
        self.register_buffer("cm", torch.zeros(c)); self.register_buffer("cs", torch.ones(c))

    def forward(self, y, t, c):
        c = (c - self.cm) / self.cs; e = t[:, None] * self.fr
        h = self.inp(torch.cat([y, c, torch.sin(e), torch.cos(e)], 1))
        for b in self.blocks: h = h + b(h)
        return self.out(h)


def make_data(pb, S, reps, seed, bs=400, **kw):
    rng = np.random.default_rng(seed); X, Y = [], []
    for _ in range(reps):
        o = rng.permutation(len(S["kind"]))
        for i in range(0, len(o), bs):
            ob, y = observe(S, o[i:i + bs], rng, **kw); X.append(evidence(pb, ob, True)); Y.append(true_state(S, o[i:i + bs], y, pb.prior))
    return np.concatenate(X), np.concatenate(Y).astype(np.float32)          # first 72 columns are the 2D evidence


def train(X, Y, Xv, Yv, seed, epochs=16, bs=512, lr=1e-3):
    torch.manual_seed(seed); torch.set_num_threads(2); g = np.random.default_rng(seed)
    net = Net(X.shape[1]); net.cm[:] = torch.tensor(X.mean(0)); net.cs[:] = torch.tensor(X.std(0) + 1e-2)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-2); steps = epochs * (len(X) // bs)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=steps, pct_start=0.05)
    Xt, Yt, Xe, Ye = map(torch.tensor, (X, Y, Xv, Yv)); w = torch.ones(D); w[:6] = 2; w[69:] = 2; w[2] = w[71] = 4
    hist, best, state = [], 9e9, None
    def noised(y, u):
        ab = torch.tensor(alpha_bar(u), dtype=torch.float32)[:, None]; return ab.sqrt() * y + (1 - ab).sqrt() * torch.randn_like(y)
    for ep in range(epochs):
        net.train(); p = torch.randperm(len(Xt)); tot = 0
        for i in range(0, len(p) - bs + 1, bs):
            j = p[i:i + bs]; u = g.random(bs); y = Yt[j]
            loss = (w * (net(noised(y, u), torch.tensor(u, dtype=torch.float32), Xt[j]) - y) ** 2).mean()
            opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step(); sch.step(); tot += loss.item()
        net.eval()
        with torch.no_grad():
            torch.manual_seed(1); u = np.random.default_rng(1).random(len(Xe))
            v = (w * (net(noised(Ye, u), torch.tensor(u, dtype=torch.float32), Xe) - Ye) ** 2).mean().item()
        torch.manual_seed(seed * 1000 + ep); hist.append((tot / (len(p) // bs), v))
        if v < best: best, state = v, {k: q.clone() for k, q in net.state_dict().items()}
    net.load_state_dict(state); return net, hist


def error_covariance(net, X, Y, grid):
    """second moment of the clean-state error at each sampling level (the metric of the projection)"""
    C = []; torch.manual_seed(0)
    with torch.no_grad():
        for u in grid:
            ab = float(alpha_bar(u)); yt = ab ** 0.5 * torch.tensor(Y) + (1 - ab) ** 0.5 * torch.randn(Y.shape)
            e = net(yt, torch.full((len(Y),), float(u)), torch.tensor(X)).numpy() - Y
            C.append(e.T @ e / len(e))
    return np.stack(C)


def balance_noise(pb, S, n=1500):
    """how far the simple operator misses balance at the true states of the reference physics"""
    rng = np.random.default_rng(5); i = rng.choice(len(S["kind"]), min(n, len(S["kind"])), replace=False)
    z = {k: v * 0 for k, v in pb.sig.items()}; ob, y = observe(S, i, rng, sig=dict(z, lat=0, depth=0), scan=0.0)
    y = np.zeros((len(i), D)); y = true_state(S, i, y, pb.prior); r = pb.equil(y, ob, jac=False)["r"]
    return r


if __name__ == "__main__":
    ns = int(sys.argv[1]) if len(sys.argv) > 1 else 5
    S, Sv = load_scenes("train"), load_scenes("val"); prior = stiffness_prior(S); pb = Problem(prior)
    r = balance_noise(pb, S); print("operator bias", r.mean(0), "sd", r.std(0))
    Lam = r.T @ r / len(r)
    t0 = time.time(); X, Y = make_data(pb, S, 20, 11); Xv, Yv = make_data(pb, Sv, 12, 12); print("data", X.shape, time.time() - t0, flush=True)
    grid = np.linspace(1, 0, 21)[:-1]
    for s in range(ns):
      for tag, a in (("prior", 72), ("full", 0)):
        t0 = time.time(); net, h = train(X[:, a:], Y, Xv[:, a:], Yv, s); C = error_covariance(net, Xv[:, a:], Yv, grid)
        torch.save(dict(net=net.state_dict(), c=X.shape[1] - a, C=C, grid=grid, prior=prior, Lam=Lam, hist=h), os.path.join(CACHE, "%s%d.pt" % (tag, s)))
        print(tag, "seed", s, "train %.3f val %.3f" % h[-1], "err sd depth %.2f lnk %.2f" % (C[0][2, 2] ** .5, C[0][71, 71] ** .5), "%.0fs" % (time.time() - t0), flush=True)
