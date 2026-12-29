"""Ground-truth scenes: a posed body settles on a support until every generalised force balances.

Unknowns are the height, the three root rotations and 63 joint rotations; joints resist with a passive
stiffness. Contact pressure comes from the bonded-layer solver in contact.py.
usage: python sim.py <folder with extracted BedPress shards>
"""
import glob, os, pickle, sys, importlib
import numpy as np
from multiprocessing import Pool
import contact as C
from contact import XG, YG, NX, NY, A_CELL, GRAV, FAR, layer_kernel, solve_lcp
from body import Library, rodrigues, PARENT, CACHE, skin, fk
from numba import njit

K_TIS_GT = 1.5e5                       # N/m^3, buttock/back soft tissue in series with the support
JSTIFF = np.full(24, 40.0); JSTIFF[[3, 6, 9]] = 90.0; JSTIFF[[12, 15]] = 15.0; JSTIFF[[20, 21, 22, 23, 10, 11, 7, 8]] = 8.0
JSTIFF_SIT = JSTIFF * 15                # upright sitting is held by active muscle
DESC = np.zeros((24, 24))              # DESC[s,a]=1 if a is s or an ancestor of s
for s_ in range(24):
    a_ = s_
    while a_ >= 0: DESC[s_, a_] = 1; a_ = PARENT[a_]
AX = np.eye(3)
XX, YY = np.meshgrid(XG, YG, indexing="ij")
SEAT0, SEAT1, SEATH = 0.55, 1.05, 0.45


class NpUnpickler(pickle.Unpickler):   # the label files hold numpy arrays only; refuse anything else
    OK = {("numpy.core.multiarray", "_reconstruct"), ("numpy._core.multiarray", "_reconstruct"), ("numpy", "ndarray"), ("numpy", "dtype")}
    def find_class(self, m, n):
        if (m, n) in self.OK: return getattr(importlib.import_module(m.replace("numpy.core", "numpy._core")), n)
        raise pickle.UnpicklingError("blocked %s.%s" % (m, n))


def load(p):
    with open(p, "rb") as f: return NpUnpickler(f).load()


@njit(cache=True)
def env_idx(v, nx, ny, h):
    z = np.full((nx, ny), 9.0); idx = np.full((nx, ny), -1)
    for n in range(v.shape[0]):
        i = int(np.floor(v[n, 0] / h)); j = int(np.floor((v[n, 1] + 0.5) / h))
        if 0 <= i < nx and 0 <= j < ny and v[n, 2] < z[i, j]: z[i, j] = v[n, 2]; idx[i, j] = n
    return z, idx


def support(kind):
    if kind == 0: return np.zeros((NX, NY)), np.ones((NX, NY), bool)
    h0 = np.where(XX < SEAT0, -5.0, np.where(XX < SEAT1, SEATH, 0.0))
    return h0, (XX >= SEAT0) & (XX < SEAT1)


def geometry(L, b, scale, R, t):
    v, P = skin(R[None], L.J[b][None] * scale, L.V[b][None] * scale, L.W)
    G, _ = fk(R[None], L.J[b][None] * scale)
    c = P[0] + np.einsum("kij,kj->ki", G[0], (L.seg[b, :, 1:] - L.J[b]) * scale)
    return v[0] + t, P[0] + t, G[0], c + t


def settle_body(L, b, scale, R0, t0, kind, E0, H, mass, stiffen=6.0, itmax=60):
    """R0 (24,3,3) labelled local rotations with the root already in the world frame."""
    h0, soft = support(kind); K = layer_kernel(H); W = mass * GRAV
    C.K_TISSUE = K_TIS_GT
    R, t = R0.copy(), t0.copy(); E, p = E0, None
    frac = L.seg[b, :, 0]
    defl = np.zeros((24, 3))
    v, P, G, c = geometry(L, b, scale, R, t)
    z, idx = env_idx(v, NX, NY, C.H_CELL)
    ok = (idx >= 0) & (h0 > -1)
    t[2] -= np.where(ok & (h0 - z < 0.6), z - h0, 9).min() + 0.01 if kind == 0 else 0.0
    for it in range(itmax):
        v, P, G, c = geometry(L, b, scale, R, t)
        z, idx = env_idx(v, NX, NY, C.H_CELL)
        g = np.where((idx >= 0) & (h0 > -1), h0 - z, -1.0); g[g > 0.25] = -1.0
        p = solve_lcp(g, K, E, soft, p)
        con = p > 0
        if not con.any(): t[2] -= 0.02; continue
        vi = idx[con]; vc = v[vi]; pa = p[con] * A_CELL
        D = L.W[vi] @ DESC                                          # contact cells x joints
        # vertical velocity of each contact point for a unit local rotation about axis k of joint a
        rel = vc[:, None, :] - P[None]                               # n,24,3
        axw = G.transpose(0, 2, 1)                                   # joint, axis, xyz
        J = (axw[None, :, :, 0] * rel[:, :, None, 1] - axw[None, :, :, 1] * rel[:, :, None, 0]) * D[:, :, None]
        relc = c[:, None, :] - P[None]
        Jc = (axw[None, :, :, 0] * relc[:, :, None, 1] - axw[None, :, :, 1] * relc[:, :, None, 0]) * DESC[:, :, None]
        J = np.concatenate([np.ones((len(vi), 1)), J.reshape(len(vi), 72)], 1)
        Jc = np.concatenate([np.ones((24, 1)), Jc.reshape(24, 72)], 1)
        r = J.T @ pa - W * (frac @ Jc)
        kj = np.concatenate([[0.0], np.repeat(JSTIFF_SIT if kind else JSTIFF, 3)]); kj[1:4] = 0
        r = r - kj * np.concatenate([[0.0], defl.ravel()])
        cs = con & soft
        eps = (p[cs] * (g - p / K_TIS_GT)[cs]).sum() / max(p[cs].sum(), 1e-9) / H if cs.any() else 0.0
        Enew = E0 * (1 + stiffen * np.clip(eps, 0, 0.8) ** 2)
        if abs(r[0]) < 0.004 * W and np.abs(r[1:4]).max() < 0.004 * W and np.abs(r[4:]).max() < 1.0 and abs(Enew / E - 1) < 0.01:
            com = frac @ c
            sk = (g - p / K_TIS_GT)[cs]
            return dict(R=R, t=t, p=p, E=E, strain=eps, P=P, com=com, z=z, g=g,
                        ksec=p[cs].sum() / max(sk.sum(), 1e-9) if cs.any() else np.nan)
        E = 0.5 * E + 0.5 * Enew
        kl = np.where(soft, 1 / (1 / K_TIS_GT + 1 / (1.6 * E / H)), K_TIS_GT)[con] * A_CELL
        S = (J * kl[:, None]).T @ J + np.diag(kj) + np.diag(np.r_[50.0, np.full(3, 30.0), np.full(69, 4.0)])
        q = np.linalg.solve(S, r); q = q * min(1.0, 0.12 / max(np.abs(q[1:]).max(), 1e-9), 0.04 / max(abs(q[0]), 1e-9))
        t[2] += q[0]; w = q[1:].reshape(24, 3)
        R = R @ rodrigues(w); defl[1:] += w[1:]
        if np.abs(defl).max() > 0.9: return None
    return None


M_CAM = np.diag([1.0, -1.0, -1.0])     # label camera frame (looking down) to the world frame


def lying_pool(root, pid, step=40):
    out = []
    for d in sorted(glob.glob(f"{root}/P{pid:03d}-M*/T*/align/label/smpl_params_aligned.pkl")):
        q = load(d); a = np.concatenate([q["global_orient"], q["body_pose"]], 1)
        ok = np.isfinite(a).all(1); out.append(a[ok][::step])
    return np.concatenate(out).reshape(-1, 24, 3)


def seated_pose(rng):
    """upright or leaning sitting posture, local axis-angle, y-up T-pose frame rotated into the world"""
    aa = rng.normal(0, 0.05, (24, 3))
    lean = rng.uniform(-0.10, 0.45)
    hip, spread = rng.uniform(1.35, 1.75), rng.uniform(0.0, 0.25)
    aa[1] += [-hip, spread * 0.3, spread]; aa[2] += [-hip, -spread * 0.3, -spread]
    for k in (4, 5): aa[k, 0] += rng.uniform(1.25, 1.65)
    for k in (3, 6, 9): aa[k, 0] += rng.uniform(0.0, 0.18)
    aa[12, 0] += rng.uniform(-0.1, 0.35)
    aa[16] += [rng.uniform(-0.2, 0.5), rng.uniform(-0.5, 0.0), -rng.uniform(1.0, 1.35)]
    aa[17] += [rng.uniform(-0.2, 0.5), rng.uniform(0.0, 0.5), rng.uniform(1.0, 1.35)]
    aa[18, 1] -= rng.uniform(0.2, 1.5); aa[19, 1] += rng.uniform(0.2, 1.5)
    R = rodrigues(aa)
    B = np.array([[0, 0, 1.0], [1, 0, 0], [0, 1, 0]])                  # body z -> X, x -> Y, y -> Z
    R[0] = B @ rodrigues(np.array([lean, 0, 0.0])) @ rodrigues(rng.normal(0, 0.04, 3))
    return R


def make(job):
    seed, kind, aa, elo, ehi, rigid = job[:6]
    rng = np.random.default_rng(seed); L = LIB
    for attempt in range(8):
        b = int(rng.integers(BLO, BHI)) if job[1] >= 0 else 0
        scale = rng.uniform(0.96, 1.04)
        mass = L.meta[b, 0] * scale ** 3 * rng.uniform(0.93, 1.07)
        E0 = float(np.exp(rng.uniform(np.log(elo), np.log(ehi)))); H = float(rng.uniform(0.08, 0.25) if kind == 0 else rng.uniform(0.06, 0.15))
        if rigid: E0 = 5e7
        if len(job) > 6: H = job[6]                                 # several bodies on one support
        if kind == 0:
            R = rodrigues(aa); R[0] = M_CAM @ R[0]
            v, P, G, c = geometry(L, b, scale, R, np.zeros(3))
            t = np.array([1.1 - v[:, 0].min() / 2 - v[:, 0].max() / 2, -(v[:, 1].min() + v[:, 1].max()) / 2, 0.2])
        else:
            R = seated_pose(rng)
            v, P, G, c = geometry(L, b, scale, R, np.zeros(3))
            calf = L.W.argmax(1); m = np.isin(calf, [4, 5, 7, 8, 10, 11]) & (v[:, 2] < P[4, 2] - 0.10)
            t = np.array([SEAT1 + 0.03 - v[m, 0].min(), 0.0, 0.0])
            th = np.isin(calf, [0, 1, 2]); t[2] = SEATH - v[th, 2].min() - 0.02
        s = settle_body(L, b, scale, R, t, kind, E0, H, mass)
        if s is None: continue
        if kind == 1:                                            # keep upright, foot-supported sitting only
            share = s["p"][XX < SEAT1].sum() / s["p"].sum()
            if not (0.5 < share < 0.97 and s["P"][15, 2] > s["P"][0, 2] + 0.40): continue
        break
    else: return None
    hs = SEATH if kind else 0.0
    return dict(kind=kind, body=b, scale=scale, mass=mass, E0=E0, H=H, R=s["R"], t=s["t"], P=s["P"], com=s["com"], p=s["p"].astype(np.float32),
                g=s["g"].astype(np.float32), ksec=s["ksec"], strain=s["strain"], rigid=rigid)


LIB = None; BLO, BHI = 0, 60
def init(lo, hi):
    global LIB, BLO, BHI
    LIB, BLO, BHI = Library(), lo, hi


def split(name, root, pids, bodies, n_lie, n_sit, seed, elo=6e3, ehi=6e4, rigid=False):
    rng = np.random.default_rng(seed)
    pool = np.concatenate([lying_pool(root, i) for i in pids]); sel = rng.choice(len(pool), n_lie, replace=n_lie > len(pool))
    jobs = [(int(seed * 100003 + i), 0, pool[j], elo, ehi, rigid) for i, j in enumerate(sel)] + \
           [(int(seed * 200003 + i), 1, None, elo, ehi, rigid) for i in range(n_sit)]
    with Pool(2, initializer=init, initargs=bodies) as po: out = po.map(make, jobs, chunksize=20)
    out = [o for o in out if o is not None]
    keys = ["kind", "body", "scale", "mass", "E0", "H", "R", "t", "P", "com", "p", "g", "ksec", "strain"]
    np.savez_compressed(os.path.join(CACHE, name + ".npz"), **{k: np.stack([o[k] for o in out]) for k in keys})
    print(name, "asked", len(jobs), "settled", len(out), "median max sink %.1f cm" % (100 * np.median([o["g"].max() for o in out])), flush=True)


def shared(root, n_sup=60, per=8, seed=6):
    """groups of different people lying on the same support"""
    rng = np.random.default_rng(seed); pool = np.concatenate([lying_pool(root, i) for i in (11, 12, 13)]); jobs, gid = [], []
    for g in range(n_sup):
        E = float(np.exp(rng.uniform(np.log(6e3), np.log(6e4)))); H = float(rng.uniform(0.08, 0.25))
        for j in rng.choice(len(pool), per, replace=False): jobs.append((seed * 100003 + len(jobs), 0, pool[j], E, E * 1.0000001, False, H)); gid.append(g)
    with Pool(2, initializer=init, initargs=(46, 60)) as po: out = po.map(make, jobs, chunksize=10)
    ok = [i for i, o in enumerate(out) if o is not None]
    keys = ["kind", "body", "scale", "mass", "E0", "H", "R", "t", "P", "com", "p", "g", "ksec", "strain"]
    np.savez_compressed(os.path.join(CACHE, "shared.npz"), gid=np.array(gid)[ok], **{k: np.stack([out[i][k] for i in ok]) for k in keys}); print("shared", len(ok), "of", len(jobs))


if __name__ == "__main__":
    root = sys.argv[1]
    if len(sys.argv) > 2: shared(root); sys.exit()
    split("train", root, range(1, 10), (0, 40), 4200, 1800, 1)
    split("val", root, [10], (40, 46), 300, 150, 2)
    split("test", root, [11, 12, 13], (46, 60), 400, 200, 3)
    split("soft", root, [11, 12, 13], (46, 60), 130, 70, 4, 3e3, 6e3)
    split("rigid", root, [11, 12, 13], (46, 60), 130, 70, 5, rigid=True)
    shared(root)
