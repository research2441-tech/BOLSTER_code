"""BOLSTER sampler, baselines and metrics."""
import os
import numpy as np
import torch
from equilibrium import *
from model import Net, evidence, alpha_bar

STEPS = 20


def load_net(tag, s):
    d = torch.load(os.path.join(CACHE, "%s%d.pt" % (tag, s)), weights_only=False)
    n = Net(d["c"]); n.load_state_dict(d["net"]); n.eval()
    if tag == "prior":                              # mass and stiffness have an analytic Gaussian prior, see denoise()
        C = d["C"].copy()
        for i, u in enumerate(d["grid"]):
            for q in (69, 71): C[i, q] = 0; C[i, :, q] = 0; C[i, q, q] = 1 - alpha_bar(u)
        d["C"] = C
    return n, d


def rep(ob, n): return {k: np.repeat(v, n, 0) for k, v in ob.items()}


def denoise(net, y, u, X, analytic=False):
    """clean-state estimate. The front end says nothing about stiffness and nothing beyond its own reading about
    mass, so for these two the exact posterior mean under a standard normal prior replaces the network output"""
    with torch.no_grad():
        y0 = net(torch.tensor(y, dtype=torch.float32), torch.full((len(y),), float(u)), torch.tensor(X)).numpy().astype(np.float64)
    if analytic: y0[:, [69, 71]] = np.sqrt(alpha_bar(u)) * y[:, [69, 71]]
    return y0


def sample(pb, net, d, ob, S=16, seed=0, steps=4, kp=True, bal=(0, 1, 2), metric="cov", when="all", project=True, X=None,
           fixk=False, iters=2, draw=True):
    """S posterior draws per item.

    Every step predicts the clean state, perturbs it with its own error covariance, perturbs the measurements with
    their noise and solves the projection; the result is a draw of the clean state given the measurements, from which
    the next noise level is sampled. draw=False gives the usual mean-projection sampler (kept as an ablation)."""
    rng = np.random.default_rng(seed); n = len(ob["body"])
    X = evidence(pb, ob) if X is None else X
    o, Xr = rep(ob, S), np.repeat(X, S, 0); y = rng.normal(size=(n * S, D))
    g = np.linspace(1, 0, steps + 1)
    for i in range(steps):
        ab, an = alpha_bar(g[i]), alpha_bar(g[i + 1]) if i + 1 < steps else 1.0
        y0 = denoise(net, y, g[i], Xr, analytic=project)
        C = d["C"][min(int(round(i * len(d["C"]) / steps)), len(d["C"]) - 1)]
        if metric == "iso": C = np.eye(D) * np.trace(C) / D
        elif metric == "diag": C = np.diag(np.diag(C))
        if fixk: y0[:, 71] = 0; C = C.copy(); C[71] = 0; C[:, 71] = 0
        last = i == steps - 1; on = project and (when == "all" or last); eta = None
        if draw:
            w, U = np.linalg.eigh(C); y0 = y0 + rng.normal(size=y0.shape) @ (U * np.sqrt(np.maximum(w, 0))).T
            eta = rng.normal(size=(len(y0), 51))
        if on: y0 = pb.project(y0, o, C, d["Lam"], iters=8 if i == 0 and iters < 8 else iters, kp=kp, bal=bal, noise=eta)
        if last: y = y0; break
        # Gaussian transition q(y_next | y, y0)
        r = ab / an; mu = (np.sqrt(an) * (1 - r) * y0 + np.sqrt(r) * (1 - an) * y) / (1 - ab)
        y = mu + np.sqrt((1 - r) * (1 - an) / (1 - ab)) * rng.normal(size=y.shape)
    return y.reshape(n, S, D)


def point(pb, d, ob, Y, **kw):
    """point estimate: mean of the draws, returned to the constraint set"""
    m = Y.mean(1); C = np.cov((Y - Y.mean(1, keepdims=True)).reshape(-1, D).T) + 1e-4 * np.eye(D)
    if Y[..., 71].std() < 1e-9: C[71] = 0; C[:, 71] = 0
    return pb.project(m, ob, C, d["Lam"], iters=3, kp=False, bal=(0, 1, 2))


def fit(pb, ob, Lam, scene, iters=40, ktrue=None, tol=0.01):
    """optimisation baselines: isotropic prior around the front end, 2D joints, and one scene model, each run to
    convergence (largest step below tol noise units). scene: none | rigid | rigid_cop | band | fixed | free | oracle"""
    n = len(ob["body"]); c = np.eye(D); kt, pr = pb.ktis, pb.prior; y0 = np.zeros((n, D)); L = Lam; sched = []
    bal = {"none": (), "rigid": (0,), "rigid_cop": (0, 1, 2), "band": (0,), "fixed": (0, 1, 2), "free": (0, 1, 2), "oracle": (0, 1, 2)}[scene]
    if scene != "free": c[71, 71] = 0
    if scene in ("rigid", "rigid_cop"):
        # contact at the scanned surface, millimetre indentation only. The contact stiffness is raised step by step:
        # started at its final value, about a quarter of the fits stay stuck inside the support
        sched = list(np.geomspace(2e4, 1e6, 14)); pb.prior = np.tile([np.log(5e7), 1.0], (2, 1)); L = np.diag([0.3, 0.3, 0.3]) ** 2
    if scene == "oracle": y0[:, 71] = ktrue
    y = y0.copy(); act = np.arange(n)
    for it in range(iters):
        if sched: pb.ktis = sched[min(it, len(sched) - 1)]
        o, y1, yy = take(ob, act), y0[act], y[act]
        if scene == "band":                                # class-aware tolerance: only floating or absurd sinking is penalised
            r, J, e = pb.measure(yy, o, True, bal, L); f = e["r"][:, 0] + 1
            off = (f > 0.15) & (f < 4.0); r[off, -1] = 0; J[off, -1] = 0
            JC = J @ c; S = JC @ J.transpose(0, 2, 1) + np.eye(J.shape[1]); rhs = -r - np.einsum("bqd,bd->bq", J, y1 - yy)
            step = y1 + np.einsum("bqd,bq->bd", JC, np.linalg.solve(S, rhs[..., None])[..., 0]) - yy
            new = yy + step * np.minimum(1, 1.0 / np.maximum(np.abs(step).max(1, keepdims=True), 1e-9))
        else: new = pb.project(y1, o, c, L, iters=1, bal=bal, start=yy)
        y[act] = new
        if it + 1 >= len(sched): act = act[np.abs(new - yy).max(1) > tol]
        if len(act) == 0: break
    pb.ktis, pb.prior = kt, pr
    return y


def scores(pb, S, idx, ob, y, has_k=True):
    """per-item errors against the reference physics"""
    clean = dict(ob, dh=np.zeros(len(idx)))
    e = pb.equil(y, clean, maps=True, jac=False); P, Pt = e["P"], S["P"][idx]; kind = S["kind"][idx]
    out = {}
    out["gmpjpe"] = np.linalg.norm(P - Pt, axis=2)[:, :22].mean(1) * 1000
    a = P - P[:, :1] - (Pt - Pt[:, :1]); out["mpjpe"] = np.linalg.norm(a, axis=2)[:, :22].mean(1) * 1000
    out["pelvis_z"] = np.abs(P[:, 0, 2] - Pt[:, 0, 2]) * 1000; out["pelvis_dz"] = (P[:, 0, 2] - Pt[:, 0, 2]) * 1000
    soft = SOFT[kind]; gt = np.maximum(S["g"][idx], 0) * soft; gp = e["g"] * soft
    c = (gt > 0.002) | (gp > 0.006)
    w = np.maximum(c.sum((1, 2)), 1)
    out["pen"] = (gp * c).sum((1, 2)) / w * 1000                                   # conventional penetration depth
    out["sink_err"] = (np.abs(gp - gt) * c).sum((1, 2)) / w * 1000                 # unexplained part: distance to the true indentation
    q = np.quantile(gt.reshape(len(idx), -1), 0.98, 1); out["float"] = ((out["pen"] < 0.3 * (gt * c).sum((1, 2)) / w * 1000)).astype(float)
    if has_k:
        k = e["q"]["k"]; out["lnk"] = np.abs(np.log(k) - np.log(np.clip(S["ksec"][idx], 1e3, 3e6)))
        p, pt = e["p"], S["p"][idx]
        def sm(a):                                                                   # compare at a 5 cm sensor pitch
            a = a[:, :NX // 2 * 2, :NY // 2 * 2]; return a.reshape(len(a), NX // 2, 2, NY // 2, 2).mean((2, 4)).reshape(len(a), -1)
        A, B = sm(p), sm(pt)
        out["p_mae"] = (np.abs(A - B).sum(1) / np.maximum(B.sum(1), 1))
        u = (A > 0) | (B > 0); A0, B0 = A - A.mean(1, keepdims=True), B - B.mean(1, keepdims=True)
        out["p_r"] = (A0 * B0).sum(1) / np.sqrt((A0 ** 2).sum(1) * (B0 ** 2).sum(1) + 1e-9)
        out["p_peak"] = np.abs(A.max(1) - B.max(1)) / 1000
        out["force"] = np.abs(e["r"][:, 0])
    return out


def crps(draws, truth):
    d = np.sort(draws, 1); n = d.shape[1]
    return np.abs(d - truth[:, None]).mean(1) - (d * (2 * np.arange(1, n + 1) - n - 1)).sum(1) / n ** 2
