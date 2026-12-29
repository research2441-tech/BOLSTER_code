"""Reference contact mechanics used only to generate ground truth.

Support = isotropic elastic layer of thickness H bonded to a rigid base (exact Fourier-space
influence function), strain-stiffened with load, in series with a soft-tissue compliance.
The unilateral problem p >= 0, gap >= 0 is solved by a constrained conjugate-gradient scheme, and
the body settles in height, pitch and roll until force and both moments balance.
World frame: X along the support, Y across, Z up. Height maps are sampled at H_CELL.
"""
import numpy as np
from scipy import fft as sfft
from numba import njit, prange

H_CELL = 0.025
A_CELL = H_CELL ** 2
NX, NY = 88, 40                    # 2.2 m x 1.0 m
XG = (np.arange(NX) + 0.5) * H_CELL
YG = (np.arange(NY) + 0.5) * H_CELL - 0.5
GRAV = 9.81
K_TISSUE = 6.0e5                   # N/m^3, soft tissue over bone in series with the support
FAR = 9.0


@njit(parallel=True, fastmath=True, cache=True)
def envelope(v, nx=NX, ny=NY, h=H_CELL):
    """lower envelope of vertex sets v (B,N,3) on the height grid; empty cells get FAR"""
    B, N, _ = v.shape
    out = np.full((B, nx, ny), np.float32(FAR), dtype=np.float32)
    for b in prange(B):
        for n in range(N):
            i = int(np.floor(v[b, n, 0] / h)); j = int(np.floor((v[b, n, 1] + 0.5) / h))
            if 0 <= i < nx and 0 <= j < ny and v[b, n, 2] < out[b, i, j]:
                out[b, i, j] = v[b, n, 2]
    return out


def layer_kernel(H, nu=0.30, nx=NX, ny=NY, h=H_CELL):
    """influence spectrum of the bonded layer for unit Young's modulus (zero-padded grid)"""
    kx = 2 * np.pi * sfft.fftfreq(2 * nx, h)[:, None]; ky = 2 * np.pi * sfft.rfftfreq(2 * ny, h)[None]
    q = np.sqrt(kx ** 2 + ky ** 2) * H; q[0, 0] = 1e-6
    kap = 3 - 4 * nu; Q = np.minimum(q, 40.0)
    L = (kap * np.sinh(2 * Q) - 2 * Q) / (kap * np.cosh(2 * Q) + 2 * Q ** 2 + 5 - 12 * nu + 8 * nu ** 2)
    return 2 * (1 - nu ** 2) * H * L / q


def solve_lcp(g, K, E, soft, p0=None, tol=1e-4, itmax=200):
    """pressure for prescribed interference g (m); soft = mask of cells that belong to the layer"""
    nx, ny = g.shape
    def A(p):
        u = p / K_TISSUE
        ps = p * soft
        u = u + soft * sfft.irfft2(sfft.rfft2(ps, (2 * nx, 2 * ny)) * K, (2 * nx, 2 * ny))[:nx, :ny] / E
        return u
    p = np.maximum(g, 0) * 1e5 if p0 is None else np.maximum(p0, 0)
    if g.max() <= 0: return np.zeros_like(g)
    d = np.zeros_like(p); Gold = 1.0; delta = 0.0
    for it in range(itmax):
        r = A(p) - g                                  # >0: gap, want 0 where p>0
        c = p > 0
        G = (r[c] ** 2).sum()
        d = np.where(c, r + delta * G / Gold * d, 0.0); Gold = max(G, 1e-30)
        Ad = A(d)
        den = (Ad[c] * d[c]).sum()
        if den <= 0: break
        a = (r[c] * d[c]).sum() / den
        p = np.maximum(p - a * d, 0)
        neg = (p == 0) & (r < 0)
        if neg.any(): p[neg] -= a * r[neg]; delta = 0.0
        else: delta = 1.0
        if np.sqrt(Gold / max(c.sum(), 1)) < tol * g.max() and not neg.any(): break
    return p


def settle(env, com, W, h0, soft, E0, H, stiffen=6.0, itmax=60):
    """rest height and tilt of a rigid posed body. env: lower envelope with the body in its given frame.
    returns dict or None when the body cannot be balanced"""
    X, Y = np.meshgrid(XG, YG, indexing="ij")
    ok = env < FAR - 1
    K = layer_kernel(H)
    q = np.zeros(3)                                   # dz, slope_x, slope_y about the centre of mass
    q[0] = (h0 - env)[ok].max() * -0.0
    q[0] = -(env - h0)[ok].min() - 0.01               # start 1 cm in
    E, p = E0, None
    xr, yr = X - com[0], Y - com[1]
    for it in range(itmax):
        g = np.where(ok, h0 - (env + q[0] + q[1] * xr + q[2] * yr), -1.0)
        p = solve_lcp(g, K, E, soft, p)
        F = p.sum() * A_CELL; Mx = (p * xr).sum() * A_CELL; My = (p * yr).sum() * A_CELL
        r = np.array([F - W, Mx, My])
        dlt = np.maximum(g, 0)
        c = p > 0
        eps = (p[c & soft] * (dlt - p / K_TISSUE)[c & soft]).sum() / max(p[c & soft].sum(), 1e-9) / H if (c & soft).any() else 0.0
        Enew = E0 * (1 + stiffen * min(max(eps, 0), 0.8) ** 2)
        if abs(r[0]) < 0.004 * W and np.abs(r[1:]).max() < 0.004 * W and abs(Enew / E - 1) < 0.01:
            return dict(q=q, p=p, g=g, E=E, strain=eps)
        E = 0.5 * E + 0.5 * Enew
        kl = np.where(soft, 1 / (1 / K_TISSUE + 1 / (1.6 * E / H)), K_TISSUE) * c
        S = np.array([[kl.sum(), (kl * xr).sum(), (kl * yr).sum()],
                      [(kl * xr).sum(), (kl * xr ** 2).sum(), (kl * xr * yr).sum()],
                      [(kl * yr).sum(), (kl * xr * yr).sum(), (kl * yr ** 2).sum()]]) * A_CELL
        S += np.diag([1.0, 20.0, 20.0])
        step = np.linalg.solve(S, r)
        step = np.clip(step, [-0.03, -0.06, -0.06], [0.03, 0.06, 0.06])
        q = q + 0.9 * step
        if np.abs(q[1:]).max() > 0.35: return None
    return None


if __name__ == "__main__":
    # checks: rigid sphere on a thick layer (Hertz) and a flat wide punch on a thin layer (confined modulus)
    E, H, nu, R = 2e4, 0.60, 0.30, 0.20
    X, Y = np.meshgrid(XG - 1.1, YG, indexing="ij")
    K_TISSUE = 1e12
    d = 0.02
    g = d - (R - np.sqrt(np.maximum(R ** 2 - X ** 2 - Y ** 2, 0)))
    p = solve_lcp(g, layer_kernel(3.0), E, np.ones_like(g, bool), tol=1e-7, itmax=800)
    print("sphere force %.3f N, Hertz %.3f N" % (p.sum() * A_CELL, 4 / 3 * E / (1 - nu ** 2) * np.sqrt(R) * d ** 1.5))
    H = 0.02
    p = solve_lcp(np.where((abs(X) < 0.6) & (abs(Y) < 0.35), 0.002, -1.0), layer_kernel(H), E, np.ones_like(g, bool), tol=1e-7, itmax=800)
    print("thin layer centre pressure %.1f Pa, confined modulus %.1f Pa" % (p[NX // 2, NY // 2], 0.002 / H * E * (1 - nu) / ((1 + nu) * (1 - 2 * nu))))
