"""Load-balance operator used by BOLSTER at inference time (deliberately simpler than contact.py).

A support is reduced to one unknown modulus k (N/m^3) per surface, in series with a known tissue
modulus. For a posed body the operator returns three residuals, vertical force and two moments about
the centre of mass, and their derivatives with respect to the full state.

State, in units of the front-end noise (72 numbers):
 0:3 root translation in the ray basis (two lateral axes, depth) | 3:6 root rotation (world)
 6:69 local rotations of joints 1..21 | 69 log mass | 70 log scale | 71 log stiffness
"""
import os
import numpy as np
from numba import njit, prange
from body import Library, rodrigues, PARENT, CACHE, fk
from contact import NX, NY, H_CELL, A_CELL, GRAV
from sim import DESC, support, SEATH

D = 72
SIG = dict(lat=0.02, depth=0.07, root=0.09, joint=0.14, mass=0.10, scale=0.03)
KTIS = 1.5e5
TAU = 0.004                             # m, softplus width of the contact law
MOM = 0.10                              # moment residuals are expressed as offsets in units of 10 cm
H0 = np.stack([support(0)[0], support(1)[0]]); SOFT = np.stack([support(0)[1], support(1)[1]])


def sigma_vec(sk, sig=SIG):
    return np.r_[sig["lat"], sig["lat"], sig["depth"], [sig["root"]] * 3, [sig["joint"]] * 63, sig["mass"], sig["scale"], sk]


@njit(cache=True)
def _pose(R, J, G, P):
    G[0] = R[0]; P[0] = J[0]
    for j in range(1, 24):
        p = PARENT[j]
        for a in range(3):
            P[j, a] = P[p, a]
            for b in range(3):
                P[j, a] += G[p, a, b] * (J[j, b] - J[p, b])
                G[j, a, b] = G[p, a, 0] * R[j, 0, b] + G[p, a, 1] * R[j, 1, b] + G[p, a, 2] * R[j, 2, b]


@njit(parallel=True, cache=True)
def operator(R, t, scale, mass, k, kind, h0, soft, V, J, SEG, wi, ww, ktis, Dm, want_maps, dh):
    """R (B,24,3,3) world-rooted local rotations, t (B,3) pelvis position, V/J/SEG gathered per item.
    returns r (B,3), dr (B,3,75): columns = xyz translation, 72 joint-rotation axes (local) ... see note,
    plus d/dlogmass, d/dlogscale, d/dlogk, pressure maps and indentation maps"""
    B = R.shape[0]; N = V.shape[1]
    r = np.zeros((B, 3)); dr = np.zeros((B, 3, 3 + 72 + 3))
    pm = np.zeros((B, NX, NY) if want_maps else (B, 1, 1), np.float32); gm = np.zeros((B, NX, NY) if want_maps else (B, 1, 1), np.float32)
    Pall = np.zeros((B, 24, 3)); stats = np.zeros((B, 5))
    for b in prange(B):
        G = np.zeros((24, 3, 3)); P = np.zeros((24, 3)); Js = J[b] * scale[b]
        _pose(R[b], Js, G, P)
        A = np.zeros((24, 3))
        for j in range(24):
            for a in range(3):
                P[j, a] += t[b, a] - 0.0
            for a in range(3):
                A[j, a] = P[j, a] - (G[j, a, 0] * Js[j, 0] + G[j, a, 1] * Js[j, 1] + G[j, a, 2] * Js[j, 2])
        Pall[b] = P
        com = np.zeros(3); cs = np.zeros((24, 3))
        for j in range(24):
            for a in range(3):
                s = A[j, a]
                for c in range(3): s += G[j, a, c] * SEG[b, j, 1 + c] * scale[b]
                cs[j, a] = s; com[a] += SEG[b, j, 0] * s
        z = np.full((NX, NY), 9.0); idx = np.full((NX, NY), -1); vx = np.empty((N, 3))
        for n in range(N):
            x0 = x1 = x2 = 0.0
            p0, p1, p2 = V[b, n, 0] * scale[b], V[b, n, 1] * scale[b], V[b, n, 2] * scale[b]
            for q in range(wi.shape[1]):
                w = ww[n, q]
                if w == 0: break
                j = wi[n, q]
                x0 += w * (G[j, 0, 0] * p0 + G[j, 0, 1] * p1 + G[j, 0, 2] * p2 + A[j, 0])
                x1 += w * (G[j, 1, 0] * p0 + G[j, 1, 1] * p1 + G[j, 1, 2] * p2 + A[j, 1])
                x2 += w * (G[j, 2, 0] * p0 + G[j, 2, 1] * p1 + G[j, 2, 2] * p2 + A[j, 2])
            vx[n, 0] = x0; vx[n, 1] = x1; vx[n, 2] = x2
            i = int(np.floor(x0 / H_CELL)); jj = int(np.floor((x1 + 0.5) / H_CELL))
            if 0 <= i < NX and 0 <= jj < NY and x2 < z[i, jj]: z[i, jj] = x2; idx[i, jj] = n
        W = mass[b] * GRAV; kd = kind[b]
        ks = 1.0 / (1.0 / k[b] + 1.0 / ktis)       # support and tissue act in series
        gmax = 0.0; area = 0.0; gsum = 0.0; gapmin = 9.0
        for i in range(NX):
            for jj in range(NY):
                n = idx[i, jj]
                if n < 0 or h0[kd, i, jj] < -1: continue
                g = h0[kd, i, jj] + dh[b] - z[i, jj]
                if g > 0.25: continue
                gapmin = min(gapmin, -g)
                if g < -5 * TAU: continue
                sg = 1.0 / (1.0 + np.exp(-g / TAU)); raw = g
                g = TAU * np.log(1.0 + np.exp(g / TAU))          # smooth contact, exact to 3 mm
                sft = soft[kd, i, jj]; ke = ks if sft else ktis
                f = ke * g * A_CELL
                xr = (i + 0.5) * H_CELL - com[0]; yr = (jj + 0.5) * H_CELL - 0.5 - com[1]
                if sft and raw > 0: gmax = max(gmax, raw); area += A_CELL; gsum += raw * A_CELL
                if want_maps: pm[b, i, jj] = ke * g; gm[b, i, jj] = g
                m0, m1, m2 = 1.0, xr / MOM, yr / MOM
                r[b, 0] += f / W; r[b, 1] += f * m1 / W; r[b, 2] += f * m2 / W
                s = ke * sg * A_CELL / W
                dr[b, 0, 2] -= s; dr[b, 1, 2] -= s * m1; dr[b, 2, 2] -= s * m2
                for a in range(24):
                    dd = Dm[n, a]
                    if dd < 1e-3: continue
                    e0 = vx[n, 0] - P[a, 0]; e1 = vx[n, 1] - P[a, 1]
                    for c in range(3):
                        dz = (G[a, 0, c] * e1 - G[a, 1, c] * e0) * dd
                        q = 3 + 3 * a + c
                        dr[b, 0, q] -= s * dz; dr[b, 1, q] -= s * m1 * dz; dr[b, 2, q] -= s * m2 * dz
                dzs = vx[n, 2] - t[b, 2]
                dr[b, 0, 76] -= s * dzs; dr[b, 1, 76] -= s * m1 * dzs; dr[b, 2, 76] -= s * m2 * dzs
                if sft:
                    dk = f / W * ks / k[b]
                    dr[b, 0, 77] += dk; dr[b, 1, 77] += dk * m1; dr[b, 2, 77] += dk * m2
        for q in range(3): dr[b, q, 75] = -r[b, q]
        F = r[b, 0]
        for a in range(24):                                      # moving the centre of mass sideways
            for c in range(3):
                d0 = d1 = 0.0
                for s_ in range(24):
                    if DESC[s_, a] == 0: continue
                    e0 = cs[s_, 0] - P[a, 0]; e1 = cs[s_, 1] - P[a, 1]; e2 = cs[s_, 2] - P[a, 2]
                    d0 += SEG[b, s_, 0] * (G[a, 1, c] * e2 - G[a, 2, c] * e1); d1 += SEG[b, s_, 0] * (G[a, 2, c] * e0 - G[a, 0, c] * e2)
                dr[b, 1, 3 + 3 * a + c] -= F * d0 / MOM; dr[b, 2, 3 + 3 * a + c] -= F * d1 / MOM
        r[b, 0] -= 1.0
        stats[b, 0] = gmax; stats[b, 1] = area; stats[b, 2] = gsum; stats[b, 3] = com[2]; stats[b, 4] = gapmin
    return r, dr, pm, gm, Pall, stats


class Problem:
    """binds the body library, the noise scales and the stiffness prior"""
    def __init__(self, prior, sig=SIG, ktis=KTIS):
        L = self.L = Library(); self.prior, self.sig, self.ktis = prior, sig, ktis
        o = np.argsort(-L.W, 1)[:, :6]; w = np.take_along_axis(L.W, o, 1); w[w < 1e-3] = 0; w /= w.sum(1, keepdims=True)
        self.wi, self.ww = o.astype(np.int64), w.astype(np.float64); self.Dm = (L.W @ DESC).astype(np.float64)

    def decode(self, y, ob):
        """state in noise units -> physical quantities"""
        s = self.sig
        dt = np.einsum("bij,bj->bi", ob["B"], y[:, :3] * np.array([s["lat"], s["lat"], s["depth"]]))
        R = ob["R"].copy()
        R[:, 0] = rodrigues(y[:, 3:6] * s["root"]) @ R[:, 0]
        R[:, 1:22] = R[:, 1:22] @ rodrigues(y[:, 6:69].reshape(-1, 21, 3) * s["joint"])
        mu, sd = self.prior[ob["kind"]].T
        return dict(t=ob["t"] + dt, R=R, mass=ob["mass"] * np.exp(s["mass"] * y[:, 69]), scale=ob["scale"] * np.exp(s["scale"] * y[:, 70]),
                    k=np.exp(mu + sd * y[:, 71]), body=ob["body"], kind=ob["kind"])

    def equil(self, y, ob, maps=False, jac=True):
        q = self.decode(y, ob); L = self.L; b = q["body"]
        r, dr, pm, gm, P, st = operator(q["R"], q["t"], q["scale"], q["mass"], q["k"], q["kind"], H0, SOFT, L.V[b], L.J[b], L.seg[b],
                                        self.wi, self.ww, self.ktis, self.Dm, maps, ob.get("dh", np.zeros(len(b))))
        out = dict(r=r, p=pm, g=gm, P=P, st=st, q=q)
        if jac:                                                 # chain rule to the state in noise units
            s = self.sig; Jm = np.zeros((len(b), 3, D))
            Jm[:, :, :3] = np.einsum("bqi,bij->bqj", dr[:, :, :3], ob["B"]) * np.array([s["lat"], s["lat"], s["depth"]])
            Jm[:, :, 3:6] = np.einsum("bqi,bji->bqj", dr[:, :, 3:6], q["R"][:, 0]) * s["root"]
            Jm[:, :, 6:69] = dr[:, :, 6:69] * s["joint"]
            Jm[:, :, 69] = dr[:, :, 75] * s["mass"]; Jm[:, :, 70] = dr[:, :, 76] * s["scale"]; Jm[:, :, 71] = dr[:, :, 77] * self.prior[ob["kind"]][:, 1][:, None]
            out["J"] = Jm
        return out

    def reproject(self, q, P, G, ob):
        """2D joint residuals in units of their noise, and derivatives with respect to the state"""
        s = self.sig; n = len(P)
        x = np.einsum("bij,bnj->bni", ob["Rc"], P - ob["c"][:, None]); zc = x[..., 2]
        uv = x[..., :2] / zc[..., None] * ob["f"][:, None, None]
        w = ob["conf"] / ob["px"][:, None]
        r = (uv - ob["kp"]) * w[..., None]
        dP = np.zeros((n, 24, 3, D))
        dP[..., :3] = (ob["B"] * np.array([s["lat"], s["lat"], s["depth"]]))[:, None]
        rel = P - P[:, :1]                                       # root rotation about the pelvis, world axes
        dP[:, :, 0, 4], dP[:, :, 0, 5] = rel[..., 2], -rel[..., 1]
        dP[:, :, 1, 3], dP[:, :, 1, 5] = -rel[..., 2], rel[..., 0]
        dP[:, :, 2, 3], dP[:, :, 2, 4] = rel[..., 1], -rel[..., 0]
        dP[..., 3:6] *= s["root"]
        d = P[:, :, None] - P[:, None, 1:22]                      # n,24,21,3
        ax = G[:, 1:22]                                           # n,21,3,3 columns = local axes
        cr = np.stack([ax[:, None, :, 1] * d[..., 2:3] - ax[:, None, :, 2] * d[..., 1:2],
                       ax[:, None, :, 2] * d[..., 0:1] - ax[:, None, :, 0] * d[..., 2:3],
                       ax[:, None, :, 0] * d[..., 1:2] - ax[:, None, :, 1] * d[..., 0:1]], 2)   # n,24,xyz,21,axis
        cr *= DESC[:, 1:22][None, :, None, :, None]
        dP[..., 6:69] = cr.reshape(n, 24, 3, 63) * s["joint"]
        dP[..., 70] = (P - q["t"][:, None]) * s["scale"]
        dx = np.einsum("bij,bnjd->bnid", ob["Rc"], dP)
        J = (dx[:, :, :2] - (x[..., :2] / zc[..., None])[..., None] * dx[:, :, 2:3]) * (ob["f"][:, None] / zc * w)[..., None, None]
        return r.reshape(n, 48), J.reshape(n, 48, D)

    def measure(self, y, ob, kp=True, bal=(0, 1, 2), Lam=None):
        """stacked, whitened residuals of all active measurements and their Jacobian"""
        e = self.equil(y, ob, jac=len(bal) > 0); r, J = [], []
        if kp:
            G, _ = fk(e["q"]["R"], self.L.J[ob["body"]] * e["q"]["scale"][:, None, None])
            a, b = self.reproject(e["q"], e["P"], G, ob); r.append(a); J.append(b)
        if len(bal):
            rb, Jb = e["r"].copy(), e["J"].copy(); air = e["r"][:, 0] < -0.97       # nothing touches: pull the lowest point down
            if air.any():
                rb[air] = 0; Jb[air] = 0; rb[air, 0] = -np.clip(e["st"][air, 4], 0.01, 0.10) / 0.02
                Jb[air, 0, :3] = -ob["B"][air, 2] * np.array([self.sig["lat"], self.sig["lat"], self.sig["depth"]]) / 0.02
            bal = list(bal); W = np.linalg.inv(np.linalg.cholesky(Lam[np.ix_(bal, bal)]))
            r.append(np.clip(rb[:, bal], -3, 3) @ W.T); J.append(np.einsum("pq,bqd->bpd", W, Jb[:, bal]))
        return np.concatenate(r, 1), np.concatenate(J, 1), e

    def project(self, y0, ob, C, Lam, iters=2, kp=True, bal=(0, 1, 2), start=None, noise=None):
        """Gauss-Newton solution of min |y-y0|^2 in the metric C^-1 plus the whitened measurement residuals.
        C is the error covariance of y0; rows with zero variance stay fixed. Passing a perturbed y0 together
        with unit normal `noise` for the whitened measurements turns the solution into a posterior draw."""
        y = (y0 if start is None else start).copy()
        for it in range(iters):
            r, J, _ = self.measure(y, ob, kp, bal, Lam)
            if noise is not None: r = r + noise[:, :r.shape[1]]
            JC = J @ C; S = JC @ J.transpose(0, 2, 1); S[:, np.arange(S.shape[1]), np.arange(S.shape[1])] += 1.0
            rhs = -r - np.einsum("bqd,bd->bq", J, y0 - y)
            step = y0 + np.einsum("bqd,bq->bd", JC, np.linalg.solve(S, rhs[..., None])[..., 0]) - y
            y = y + step * np.minimum(1, 1.5 / np.maximum(np.abs(step).max(1, keepdims=True), 1e-9))
        return y


def camera(rng, n, target, kind):
    """oblique camera looking at the body; returns centre, rotation (world->cam), focal length in px"""
    el = rng.uniform(np.radians(25), np.radians(65), n); az = rng.uniform(0, 2 * np.pi, n)
    if (kind == 1).any(): az = np.where(kind == 1, rng.uniform(-1.4, 1.4, n), az)      # sitters are seen from the front half
    d = rng.uniform(2.2, 3.4, n)
    f = np.stack([-np.cos(el) * np.cos(az), -np.cos(el) * np.sin(az), -np.sin(el)], 1)
    c = target - d[:, None] * f
    r = np.cross(f, np.array([0, 0, 1.0])); r /= np.linalg.norm(r, axis=1, keepdims=True); u = np.cross(f, r)
    return c, np.stack([r, u, f], 1), np.full(n, 1100.0)


def project_px(P, c, Rc, f):
    q = np.einsum("bij,bnj->bni", Rc, P - c[:, None]); return q[..., :2] / q[..., 2:] * f[:, None, None], q


def observe(S, idx, rng, sig=SIG, px=4.0, bias=None, scan=0.003):
    """emulated monocular front end: noisy body in the scene frame plus noisy 2D joints. S = scene arrays."""
    n = len(idx); kind = S["kind"][idx].astype(np.int64); P = S["P"][idx]
    tgt = P.mean(1) + rng.normal(0, 0.05, (n, 3)); c, Rc, f = camera(rng, n, tgt, kind)
    ray = S["t"][idx] - c; ray /= np.linalg.norm(ray, axis=1, keepdims=True)
    e1 = np.cross(ray, np.array([0, 0, 1.0])); e1 /= np.linalg.norm(e1, axis=1, keepdims=True); e2 = np.cross(ray, e1)
    B = np.stack([e1, e2, ray], 2)
    y = np.clip(rng.normal(size=(n, D)), -3.5, 3.5)
    R = S["R"][idx].copy()
    R[:, 0] = rodrigues(y[:, 3:6] * sig["root"]).transpose(0, 2, 1) @ R[:, 0]
    R[:, 1:22] = R[:, 1:22] @ rodrigues(y[:, 6:69].reshape(-1, 21, 3) * sig["joint"]).transpose(0, 1, 3, 2)
    t = S["t"][idx] - np.einsum("bij,bj->bi", B, y[:, :3] * np.array([sig["lat"], sig["lat"], sig["depth"]]))
    mass = S["mass"][idx] * np.exp(-sig["mass"] * y[:, 69]); scale = S["scale"][idx] * np.exp(-sig["scale"] * y[:, 70])
    uv, q = project_px(P, c, Rc, f)
    # joints on the support side of the body are often hidden
    hid = rng.random((n, 24)) < np.where(P[:, :, 2] < np.median(P[:, :, 2], 1, keepdims=True), 0.45, 0.12)
    kp = uv + rng.normal(size=uv.shape) * np.where(hid, 3 * px, px)[..., None]
    ob = dict(R=R, t=t, B=B, mass=mass, scale=scale, body=S["body"][idx].astype(np.int64), kind=kind, c=c, Rc=Rc, f=f, kp=kp,
              conf=np.where(hid, 1 / 3.0, 1.0), px=np.full(n, px), dh=rng.normal(0, scan, n))
    return ob, y


def take(ob, i): return {k: v[i] for k, v in ob.items()}


def load_scenes(name):
    z = np.load(os.path.join(CACHE, name + ".npz")); return {k: z[k] for k in z.files}


def stiffness_prior(S):
    return np.array([[np.log(S["ksec"][S["kind"] == c]).mean(), np.log(S["ksec"][S["kind"] == c]).std()] for c in (0, 1)])


def true_state(S, idx, y, prior):
    y = y.copy(); c = S["kind"][idx]; y[:, 71] = (np.log(np.clip(S["ksec"][idx], 1e3, 3e6)) - prior[c, 0]) / prior[c, 1]; return y
