"""Leave-one-participant-out test on measured pressure (BedPress, CC-BY-4.0, zenodo.org/records/21714898).

For each labelled frame the body is balanced on a support of given stiffness and the predicted pressure map is
compared with the measured one. Body weight and sensor calibration are not published, so both maps are normalised
to unit load; only the spatial distribution is tested.
usage: python bedpress.py <folder with extracted shards>
"""
import glob, json, os, sys
import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter
from equilibrium import *
from sim import load, M_CAM

ROWS, COLS = 64, 26
KGRID = np.exp(np.linspace(np.log(1.5e4), np.log(4e6), 13))


def body_points(P):
    """joint-based counterparts of the 11 annotated contact centroids (head, shoulders, arms, chest, pelvis, thighs, calves)"""
    m = lambda a, b: 0.5 * (P[:, a] + P[:, b])
    return np.stack([P[:, 15], P[:, 16], P[:, 17], P[:, 18], P[:, 19], P[:, 9], P[:, 0], m(1, 4), m(2, 5), m(4, 7), m(5, 8)], 1)


def frames(root, per=14, seed=0):
    rng = np.random.default_rng(seed); out = []
    for p in range(1, 14):
        for m in range(1, 6):
            c = []
            for d in sorted(glob.glob(f"{root}/P{p:03d}-M{m}/T*/align")):
                q = load(d + "/label/smpl_params_aligned.pkl"); a = np.concatenate([q["global_orient"], q["body_pose"]], 1)
                c += [(d, i, a[i]) for i in np.where(np.isfinite(a).all(1))[0][::25]]
            if len(c) < per: continue
            for j in rng.choice(len(c), per, replace=False):
                d, i, a = c[j]
                im = np.array(Image.open(f"{d}/pressure/{i:06d}.png"), float).T                  # 64 x 26
                an = load(f"{d}/label/centroid/{i:06d}.pkl")["centroids"].astype(float)
                if im.sum() < 3000 or not np.isfinite(an).all(): continue
                out.append(dict(p=p, m=m, aa=a.reshape(24, 3), im=im, an=an))
    return out


def rigid2d(A, B, w, s):
    """rotation + translation (optional fixed reflection) taking points A (metres) to B (metres)"""
    ca, cb = (w[:, None] * A).sum(0) / w.sum(), (w[:, None] * B).sum(0) / w.sum()
    U, _, Vt = np.linalg.svd(((A - ca) * w[:, None]).T @ (B - cb))
    R = Vt.T @ np.diag([1, s * np.sign(np.linalg.det(Vt.T @ U.T))]) @ U.T
    return R, cb - R @ ca


def main(root):
    F = frames(root); n = len(F); print("frames", n, flush=True)
    pr = np.array([[np.log(1e5), 1.0]] * 2); pb = Problem(pr); L = pb.L
    med = int(np.argsort(np.abs(L.meta[:, 1] - 1.70) + np.abs(L.meta[:, 0] / L.meta[:, 1] ** 2 - 23) / 20)[0])
    R = rodrigues(np.stack([f["aa"] for f in F])); R[:, 0] = M_CAM @ R[:, 0]
    b = np.full(n, med); _, P = fk(R, L.J[b]); BP = body_points(P)[..., :2]
    an = np.stack([f["an"] for f in F]); pid = np.array([f["p"] for f in F]); mat = np.array([f["m"] for f in F])
    w = np.array([1, 1, 1, .3, .3, 1, 2, 1, 1, 1, 1.0])
    # sensor pitch: match the within-frame spread of the annotated centroids to that of the posed joints, for a mean
    # stature of 1.70 m (mat rows run along the camera x axis, columns along y; a least-squares scale would shrink)
    ww_ = w[None, :, None] / w.sum(); cen = lambda A: A - (ww_ * A).sum(1, keepdims=True)
    va, vb = (ww_ * cen(an) ** 2).sum(1), (ww_ * cen(BP) ** 2).sum(1)
    prow, pcol = np.sqrt(np.median(vb[:, 0] / va[:, 0])), np.sqrt(np.median(vb[:, 1] / va[:, 1])); s = 1
    e = []
    for i in range(n):
        Bi = an[i] * [prow, pcol]; Q, t = rigid2d(BP[i], Bi, w, s); e.append((w * ((BP[i] @ Q.T + t - Bi) ** 2).sum(1)).sum() / w.sum())
    rms = np.sqrt(np.median(e)); print("pitch %.4f x %.4f m, median anchor rms %.3f m" % (prow, pcol, rms), flush=True)
    B = an * [prow, pcol]
    # participant size from the anchors
    sc = np.ones(14)
    for p in range(1, 14):
        i = pid == p
        if i.any():
            sp = lambda A: np.sqrt((w[:, None] * (A - (w[:, None] * A).sum(-2, keepdims=True) / w.sum()) ** 2).sum((-1, -2)))
            sc[p] = np.clip(np.median(sp(B[i]) / sp(BP[i])), 0.9, 1.12)
    meas = np.stack([gaussian_filter(f["im"], 0.8) for f in F])
    T = [rigid2d(BP[i] * sc[pid[i]], B[i], w, s) for i in range(n)]
    # keep the body axis along X, centred on the grid
    ob = dict(R=R, t=np.zeros((n, 3)), B=np.tile(np.array([[1, 0, 0], [0, 1, 0], [0, 0, -1.0]]), (n, 1, 1)), mass=L.meta[b, 0] * sc[pid] ** 3,
              scale=sc[pid], body=b.astype(np.int64), kind=np.zeros(n, np.int64), dh=np.zeros(n))
    v = np.stack([P[:, :, 0].min(1) + P[:, :, 0].max(1), P[:, :, 1].min(1) + P[:, :, 1].max(1)], 1) / 2 * sc[pid][:, None]
    ob["t"][:, 0] = 1.1 - v[:, 0]; ob["t"][:, 1] = -v[:, 1]; ob["t"][:, 2] = 0.13
    C = np.diag(np.r_[1e-6, 1e-6, 9.0, [1.0] * 3, [1.0] * 63, 1e-6, 1e-6, 0.0]); Lam = np.diag([0.02, 0.05, 0.05]) ** 2
    rr, cc = np.meshgrid(np.arange(ROWS), np.arange(COLS), indexing="ij"); cells = np.stack([rr * prow, cc * pcol], -1).reshape(-1, 2)

    def predict(k, ktis=KTIS):
        pb.ktis = ktis; pb.prior = np.array([[np.log(k), 1.0]] * 2); y = pb.project(np.zeros((n, D)), ob, C, Lam, iters=14, kp=False)
        e = pb.equil(y, ob, maps=True, jac=False); out = np.zeros((n, ROWS, COLS)); dz = np.abs(e["r"][:, 0])
        for i in range(n):
            Q, t = T[i]; xy = (cells - t) @ Q + ob["t"][i, :2]                                          # mat cell -> simulation grid
            a = np.floor(xy[:, 0] / H_CELL).astype(int); c = np.floor((xy[:, 1] + 0.5) / H_CELL).astype(int)
            ok = (a >= 0) & (a < NX) & (c >= 0) & (c < NY); q = np.zeros(len(xy)); q[ok] = gaussian_filter(e["p"][i], 0.7)[a[ok], c[ok]]
            out[i] = gaussian_filter(q.reshape(ROWS, COLS), 0.8)
        return out, dz

    def score(p):
        A = p.reshape(n, -1); M = meas.reshape(n, -1); A = A / A.sum(1, keepdims=True).clip(1e-3); M = M / M.sum(1, keepdims=True)
        r = np.array([np.corrcoef(a + 1e-12 * np.arange(len(a)), m)[0, 1] for a, m in zip(A, M)]); l1 = np.abs(A - M).sum(1) / 2
        area = lambda Z: (Z > 0.12 * Z.max(1, keepdims=True)).sum(1) * prow * pcol
        return np.stack([r, l1, area(A), area(M)], 1)

    rigid, _ = predict(5e7, 1.5e6); SR = score(rigid); tissue, _ = predict(5e7); ST = score(tissue)
    maps = []; SK = []
    for k in KGRID:
        q, dz = predict(k); maps.append(q); SK.append(score(q)); print("k %.2e r %.3f l1 %.3f unbalanced %.3f" % (k, SK[-1][:, 0].mean(), SK[-1][:, 1].mean(), (dz > .1).mean()), flush=True)
    SK = np.stack(SK)                                                                                  # K,n,4
    res = dict(pooled=[], permat=[], rigid=[], tissue=[], pid=[], mat=[], kpool=[], kmat=[])
    kfit = np.zeros((14, 6))
    for p in np.unique(pid):
        tr = pid != p; te = pid == p
        gp = np.array([np.mean([SK[g][tr & (pid == u), 1].mean() for u in np.unique(pid[tr])]) for g in range(len(KGRID))]); ip = int(np.argmin(gp))
        for m in np.unique(mat[te]):
            i = te & (mat == m)
            gm = np.array([np.mean([SK[g][tr & (mat == m) & (pid == u), 1].mean() for u in np.unique(pid[tr & (mat == m)])]) for g in range(len(KGRID))]); im = int(np.argmin(gm))
            kfit[p, m] = KGRID[im]
            for key, X in (("pooled", SK[ip]), ("permat", SK[im]), ("rigid", SR), ("tissue", ST)): res[key].append(X[i].mean(0).tolist())
            res["pid"].append(int(p)); res["mat"].append(int(m)); res["kpool"].append(KGRID[ip]); res["kmat"].append(KGRID[im])
    res.update(n=n, pitch=[prow, pcol], rms=float(rms), kgrid=KGRID.tolist(), curve=[[float(np.mean([SK[g][(mat == m) & (pid == u), 1].mean() for u in np.unique(pid[mat == m])])) for g in range(len(KGRID))] for m in range(1, 6)],
               sat=[float(np.mean([(f["im"] >= 250).sum() for f in F if f["m"] == m])) for m in range(1, 6)], nframes=[int((mat == m).sum()) for m in range(1, 6)])
    json.dump(res, open("results_bedpress.json", "w"))
    pick = [int(np.where((pid == p) & (mat == m))[0][q]) for p, m, q in ((11, 1, 1), (12, 3, 2), (13, 5, 0))]
    kb = [int(np.argmin(np.abs(KGRID - kfit[pid[i], mat[i]]))) for i in pick]
    np.savez_compressed(os.path.join(CACHE, "bed_examples.npz"), meas=meas[pick], rigid=rigid[pick], fit=np.stack([maps[g][i] for g, i in zip(kb, pick)]), pid=pid[pick], mat=mat[pick])
    for key in ("rigid", "tissue", "pooled", "permat"):
        X = np.array(res[key]); print(key, "r %.3f  misplaced load %.3f  area %.3f (measured %.3f)" % tuple(X.mean(0)))


if __name__ == "__main__": main(sys.argv[1])
