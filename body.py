"""Compact 24-joint articulated body built from the open Anny model (Apache-2.0).

Anny's native bones are merged into the 24 joint groups of the SMPL kinematic tree,
the rest pose is moved to a T-pose, and axes follow SMPL (x left, y up, z forward).
SMPL model files are not needed. Run `python body.py` once to cache the body library.
"""
import os
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
CACHE = os.path.join(HERE, "cache")
JN = ["pelvis", "l_hip", "r_hip", "spine1", "l_knee", "r_knee", "spine2", "l_ankle", "r_ankle",
      "spine3", "l_foot", "r_foot", "neck", "l_collar", "r_collar", "head", "l_shoulder",
      "r_shoulder", "l_elbow", "r_elbow", "l_wrist", "r_wrist", "l_hand", "r_hand"]
PARENT = np.array([-1, 0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 9, 9, 12, 13, 14, 16, 17, 18, 19, 20, 21])
# bone whose head gives the joint centre
JBONE = ["root", "upperleg01.L", "upperleg01.R", "spine04", "lowerleg01.L", "lowerleg01.R", "spine03",
         "foot.L", "foot.R", "spine02", "toe2-1.L", "toe2-1.R", "neck01", "clavicle.L", "clavicle.R",
         "head", "upperarm01.L", "upperarm01.R", "lowerarm01.L", "lowerarm01.R", "wrist.L", "wrist.R",
         "finger3-1.L", "finger3-1.R"]
DENSITY = 985.0  # kg/m^3, whole body


def group_of(b):
    s = 0 if b.endswith(".L") else 1
    n = b.split(".")[0]
    if n in ("root", "pelvis", "spine05"): return 0
    if n.startswith("upperleg"): return 1 + s
    if n.startswith("lowerleg"): return 4 + s
    if n == "foot": return 7 + s
    if n.startswith("toe"): return 10 + s
    if n == "spine04": return 3
    if n == "spine03": return 6
    if n in ("spine02", "spine01"): return 9
    if n.startswith("neck"): return 12
    if n in ("head", "eye"): return 15
    if n in ("clavicle", "shoulder01"): return 13 + s
    if n.startswith("upperarm"): return 16 + s
    if n.startswith("lowerarm"): return 18 + s
    if n == "wrist" or n.startswith("metacarpal"): return 20 + s
    if n.startswith("finger"): return 22 + s
    raise KeyError(b)


def rodrigues(a):
    """axis-angle (...,3) -> rotation matrices (...,3,3)"""
    a = np.asarray(a, dtype=np.float64)
    th = np.linalg.norm(a, axis=-1, keepdims=True)
    k = a / np.maximum(th, 1e-9)
    K = np.zeros(a.shape[:-1] + (3, 3))
    K[..., 0, 1], K[..., 0, 2] = -k[..., 2], k[..., 1]
    K[..., 1, 0], K[..., 1, 2] = k[..., 2], -k[..., 0]
    K[..., 2, 0], K[..., 2, 1] = -k[..., 1], k[..., 0]
    s, c = np.sin(th)[..., None], np.cos(th)[..., None]
    return np.eye(3) + s * K + (1 - c) * (K @ K)


def align(u, v):
    u, v = u / np.linalg.norm(u), v / np.linalg.norm(v)
    ax = np.cross(u, v); s = np.linalg.norm(ax); c = u @ v
    return rodrigues(ax / max(s, 1e-9) * np.arctan2(s, c))


def fk(R, J):
    """R (B,24,3,3) local rotations, J (B,24,3) rest joints -> global rot G, joint positions P"""
    B = R.shape[0]
    G = np.empty((B, 24, 3, 3)); P = np.empty((B, 24, 3))
    G[:, 0] = R[:, 0]; P[:, 0] = J[:, 0]
    for j in range(1, 24):
        p = PARENT[j]
        G[:, j] = G[:, p] @ R[:, j]
        P[:, j] = P[:, p] + np.einsum("bij,bj->bi", G[:, p], J[:, j] - J[:, p])
    return G, P


def skin(R, J, V, W):
    """linear blend skinning. V (B,N,3), W (N,24). Returns vertices and joints (pelvis at rest place)."""
    G, P = fk(R, J)
    t = P - np.einsum("bkij,bkj->bki", G, J)
    A = np.concatenate([G.reshape(len(R), 24, 9), t], -1).astype(np.float32)   # B,24,12
    M = np.einsum("nk,bkc->bnc", W, A, optimize=True)
    V = V.astype(np.float32)
    out = np.einsum("bnij,bnj->bni", M[..., :9].reshape(M.shape[0], -1, 3, 3), V) + M[..., 9:]
    return out, P


def volume(V, F):
    a, b, c = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
    return abs(np.einsum("ij,ij->i", a, np.cross(b, c)).sum() / 6)


def build_library(n=60, seed=7):
    import torch, anny
    m = anny.Anny().to(dtype=torch.float32)
    bones = list(m.bone_labels); grp = np.array([group_of(b) for b in bones])
    Wd = m.dense_vertex_bone_weights.numpy()
    W = np.zeros((Wd.shape[0], 24), np.float32)
    for i, g in enumerate(grp): W[:, g] += Wd[:, i]
    F = m.faces.numpy()
    rng = np.random.default_rng(seed)
    I = torch.eye(4)[None, None].repeat(1, m.bone_count, 1, 1)
    Vs, Js, meta = [], [], []
    while len(Vs) < n:
        ph = dict(gender=float(rng.random() < 0.5), age=rng.uniform(0.66, 0.95), muscle=rng.uniform(0.3, 0.8),
                  weight=rng.uniform(0.35, 1.0), height=rng.uniform(0.0, 0.7), proportions=rng.uniform(0.3, 0.8))
        with torch.no_grad(): o = m(pose_parameters=I, phenotype_kwargs=ph)
        T = np.array([[1, 0, 0], [0, 0, 1], [0, -1, 0]], float)           # Anny (z up, -y forward) -> SMPL axes
        V = o["rest_vertices"][0].numpy() @ T.T
        H = o["rest_bone_heads"][0].numpy() @ T.T
        J = np.stack([H[bones.index(b)] for b in JBONE])
        R = np.tile(np.eye(3), (1, 24, 1, 1))                               # straighten into a T-pose
        for s, sg in ((0, 1.0), (1, -1.0)):
            c, e, w, hnd = 16 + s, 18 + s, 20 + s, 22 + s
            R[0, c] = align(J[e] - J[c], np.array([sg, 0, 0]))
            R[0, e] = R[0, c].T @ align(J[w] - J[e], np.array([sg, 0, 0]))
            G2 = R[0, c] @ R[0, e]
            R[0, w] = G2.T @ align(J[hnd] - J[w], np.array([sg, 0, 0]))
            h, k, a = 1 + s, 4 + s, 7 + s
            R[0, h] = align(J[k] - J[h], np.array([0, -1.0, 0]))
            R[0, k] = R[0, h].T @ align(J[a] - J[k], np.array([0, -1.0, 0]))
            R[0, a] = (R[0, h] @ R[0, k]).T
        VT, JT = skin(R, J[None], V[None], W)
        VT, JT = VT[0] - JT[0, 0], JT[0] - JT[0, 0]
        mass, stat = volume(VT.astype(float), F) * DENSITY, VT[:, 1].max() - VT[:, 1].min()
        if not (1.50 <= stat <= 1.92 and 18 <= mass / stat ** 2 <= 34): continue      # adult range only
        Vs.append(VT); Js.append(JT); meta.append([mass, stat, ph["gender"]])
    Vs, Js, meta = np.stack(Vs).astype(np.float32), np.stack(Js).astype(np.float32), np.array(meta)
    # vertex mass weights (area-vector volume shares) for the centre of mass, then thin the vertex set
    key = np.round(Vs.mean(0) / 0.013).astype(int)
    _, keep = np.unique(key, axis=0, return_index=True); keep = np.sort(keep)
    os.makedirs(CACHE, exist_ok=True)
    np.savez_compressed(os.path.join(CACHE, "bodies.npz"), V=Vs[:, keep], J=Js, W=W[keep], meta=meta, seg=segment_mass(Vs, Js, W, F))
    np.savez_compressed(os.path.join(CACHE, "fullmesh.npz"), V=Vs[:3], F=F, W=W)
    return Vs[:, keep].shape, meta


def segment_mass(Vs, Js, W, F):
    """per body: 24 segment mass fractions and segment centres in the rest pose, from signed tetrahedra."""
    out = np.zeros((len(Vs), 24, 4)); g = W.argmax(1)
    for b, V in enumerate(Vs.astype(float)):
        for j in range(24):
            f = F[(g[F] == j).sum(1) >= 2]
            c = V[g == j].mean(0)                       # close the open patch towards its centroid
            a, d, e = V[f[:, 0]] - c, V[f[:, 1]] - c, V[f[:, 2]] - c
            v = np.einsum("ij,ij->i", a, np.cross(d, e)) / 6
            vol = max(abs(v.sum()), 1e-6)
            out[b, j, 0] = vol; out[b, j, 1:] = c
        out[b, :, 0] /= out[b, :, 0].sum()
    return out


class Library:
    def __init__(self):
        z = np.load(os.path.join(CACHE, "bodies.npz"))
        self.V, self.J, self.W, self.meta, self.seg = z["V"], z["J"].astype(float), z["W"], z["meta"], z["seg"]

    def pose(self, body, aa):
        """body (B,) indices, aa (B,24,3) axis-angle. vertices, joints, centre of mass (pelvis at origin)"""
        R = rodrigues(aa); J = self.J[body]
        v, P = skin(R, J, self.V[body], self.W)
        G, _ = fk(R, J); s = self.seg[body]
        c = P + np.einsum("bkij,bkj->bki", G, s[..., 1:] - J)
        return v, P, (s[..., :1] * c).sum(1)


if __name__ == "__main__":
    shp, meta = build_library()
    print(shp, "mass %.0f-%.0f kg, stature %.2f-%.2f m" % (meta[:, 0].min(), meta[:, 0].max(), meta[:, 1].min(), meta[:, 1].max()))
