"""All simulated-benchmark experiments. usage: python experiments.py <part> ; results go to results_*.npz / .json"""
import json, sys, time
import numpy as np, torch
from equilibrium import *
from model import *
from methods import *

torch.set_num_threads(2)
SEEDS = 5; STEPS_DEF, DRAWS = 2, 16
S = load_scenes("train"); prior = stiffness_prior(S); pb = Problem(prior)
nets = {}
def net(tag, s):
    if (tag, s) not in nets: nets[tag, s] = load_net(tag, s)
    return nets[tag, s]
Lam = net("prior", 0)[1]["Lam"]


def draw(name, seed, **kw):
    T = load_scenes(name); idx = np.arange(len(T["kind"])); rng = np.random.default_rng(1000 + seed)
    ob, y = observe(T, idx, rng, **kw); return T, idx, ob, true_state(T, idx, y, prior)


def bolster(ob, s, **kw):
    n, d = net("prior", s); a = dict(S=DRAWS, steps=STEPS_DEF, seed=s); a.update(kw); return sample(pb, n, d, ob, **a)


def run(method, T, idx, ob, yt, s, keep=False):
    n = len(idx); Y = None
    if method == "frontend": y, k = np.zeros((n, D)), False
    elif method in ("none", "rigid", "rigid_cop", "band"): y, k = fit(pb, ob, Lam, method), False
    elif method in ("fixed", "free", "oracle"): y, k = fit(pb, ob, Lam, method, ktrue=yt[:, 71]), True
    elif method == "regress":
        m, _ = net("full", s); y, k = denoise(m, np.zeros((n, D)), 1.0, evidence(pb, ob, True)), True
    elif method == "diffusion":
        m, d = net("full", s); Y = sample(pb, m, d, ob, S=DRAWS, steps=20, project=False, X=evidence(pb, ob, True), seed=s); y, k = Y.mean(1), True
    else:
        opt = {"bolster": {}, "-balance": dict(bal=()), "-joints2d": dict(kp=False), "-moments": dict(bal=(0,)), "-compliance": dict(fixk=True),
               "iso metric": dict(metric="iso"), "diag metric": dict(metric="diag"), "mean sampler": dict(draw=False, steps=20, iters=1), "last only": dict(when="last", steps=4)}[method]
        Y = bolster(ob, s, **opt); y, k = Y.mean(1), True
    r = scores(pb, T, idx, ob, y, k)
    if Y is not None:
        z = Y - yt[:, None]; r["z_depth"] = (Y[..., 2].mean(1) - yt[:, 2]) / np.sqrt(Y[..., 2].var(1, ddof=1) * (1 + 1 / Y.shape[1]))
        r["z_lnk"] = (Y[..., 71].mean(1) - yt[:, 71]) / np.sqrt(np.maximum(Y[..., 71].var(1, ddof=1), 1e-12) * (1 + 1 / Y.shape[1]))
        r["crps_depth"] = crps(Y[..., 2], yt[:, 2]) * pb.sig["depth"] * 1000; r["crps_lnk"] = crps(Y[..., 71], yt[:, 71]) * prior[T["kind"], 1]
    return (r, y, Y) if keep else r


def part_main(only=None):
    out = dict(np.load("results_main.npz")) if only else {}
    for name in ("test", "soft", "rigid"):
        for s in range(SEEDS if name == "test" else 3):
            T, idx, ob, yt = draw(name, s)
            for m in only or ("frontend", "none", "rigid", "rigid_cop", "band", "fixed", "regress", "diffusion", "free", "bolster", "oracle"):
                t = time.time(); r = run(m, T, idx, ob, yt, s)
                for k, v in r.items(): out["%s|%s|%d|%s" % (name, m, s, k)] = v
                print(name, s, m, "G %.1f z %.1f sink %.1f %.0fs" % (r["gmpjpe"].mean(), r["pelvis_z"].mean(), r["sink_err"].mean(), time.time() - t), flush=True)
    np.savez_compressed("results_main.npz", **out)


def part_fits(): part_main(("none", "rigid", "rigid_cop", "band", "fixed", "free", "oracle"))          # refresh the optimisation baselines only


def part_ablation():
    out = {}
    for s in range(SEEDS):
        T, idx, ob, yt = draw("test", s)
        for m in ("-balance", "-moments", "-joints2d", "-compliance", "iso metric", "diag metric", "mean sampler", "last only"):
            r = run(m, T, idx, ob, yt, s)
            for k, v in r.items(): out["%s|%d|%s" % (m, s, k)] = v
            print(s, m, "G %.1f z %.1f sink %.1f" % (r["gmpjpe"].mean(), r["pelvis_z"].mean(), r["sink_err"].mean()), flush=True)
    np.savez_compressed("results_ablation.npz", **out)


def part_ood():
    """does an inferred stiffness matter outside the training range?"""
    out = {}
    for name in ("soft", "rigid"):
        for s in range(3):
            T, idx, ob, yt = draw(name, s)
            for m in ("-compliance", "-balance"):
                for k, v in run(m, T, idx, ob, yt, s).items(): out["%s|%s|%d|%s" % (name, m, s, k)] = v
    np.savez_compressed("results_ood.npz", **out)


def part_sweeps():
    global DRAWS
    DRAWS = 8; out = []
    def rec(kind, val, m, s, r): out.append(dict(kind=kind, val=val, method=m, seed=s, **{k: float(np.mean(v)) for k, v in r.items() if not k.startswith("z_")}, **{k: float(np.std(v)) for k, v in r.items() if k.startswith("z_")}))
    for s in range(3):
        T, idx, ob, yt = draw("test", s)
        for st in (1, 2, 4, 8, 16):
            t = time.time(); Y = bolster(ob, s, steps=st); dt = time.time() - t; y = Y.mean(1); r = scores(pb, T, idx, ob, y)
            r["z_depth"] = (y[:, 2] - yt[:, 2]) / np.sqrt(Y[..., 2].var(1, ddof=1) * (1 + 1 / 16)); r["z_lnk"] = (y[:, 71] - yt[:, 71]) / np.sqrt(Y[..., 71].var(1, ddof=1) * (1 + 1 / 16)); r["sec"] = np.array([dt / len(idx)]); rec("steps", st, "bolster", s, r)
        for sd in (0.03, 0.07, 0.12, 0.18):
            T, idx, ob, yt = draw("test", s, sig=dict(SIG, depth=sd))
            for m in ("rigid", "none", "fixed", "bolster"): rec("depth", sd, m, s, run(m, T, idx, ob, yt, s))
        for px in (2.0, 4.0, 8.0, 16.0):
            T, idx, ob, yt = draw("test", s, px=px)
            for m in ("rigid", "none", "fixed", "bolster"): rec("px", px, m, s, run(m, T, idx, ob, yt, s))
        T, idx, ob, yt = draw("test", s)
        for f in (0.8, 0.9, 1.1, 1.2): rec("mass", f, "bolster", s, run("bolster", T, idx, dict(ob, mass=ob["mass"] * f), yt, s))
        for f in (0.5, 0.7, 1.4, 2.0):
            pb.ktis = KTIS * f; rec("tissue", f, "bolster", s, run("bolster", T, idx, ob, yt, s)); pb.ktis = KTIS
        for b in (-0.02, -0.01, 0.01, 0.02):
            for m in ("rigid", "bolster"): rec("scan", b, m, s, run(m, T, idx, dict(ob, dh=ob["dh"] + b), yt, s))
        print("sweep seed", s, flush=True); json.dump(out, open("results_sweeps.json", "w"))


def part_shared():
    """evidence about one support accumulated over several people: raw pooling of the posteriors, and pooling of the
    posterior means after a linear calibration (offset, gain, noise) fitted on the validation participants"""
    res = []; info = []
    V = load_scenes("val"); iv = np.where(V["kind"] == 0)[0]
    for s in range(SEEDS):
        mv, tv = [], []
        for r in range(3):
            ob, y = observe(V, iv, np.random.default_rng(7000 + 10 * s + r)); yt = true_state(V, iv, y, prior); mv.append(bolster(ob, s, S=24)[..., 71].mean(1)); tv.append(yt[:, 71])
        mv, tv = np.concatenate(mv), np.concatenate(tv); g, c = np.polyfit(tv, mv, 1); s2 = np.var(mv - g * tv - c); info.append((float(g), float(c), float(s2), float(np.corrcoef(mv, tv)[0, 1])))
        T, idx, ob, yt = draw("shared", s); Y = bolster(ob, s, S=24)[..., 71]; m, v = Y.mean(1), np.clip(Y.var(1, ddof=1), 0.05, 0.995); rng = np.random.default_rng(s)
        for q in np.unique(T["gid"]):
            i = rng.permutation(np.where(T["gid"] == q)[0])
            if len(i) < 7: continue
            truth = yt[i, 71].mean()
            for n in range(1, 8):
                j = i[:n]; prec = 1 + (1 / v[j] - 1).sum(); mu = (m[j] / v[j]).sum() / prec
                pc = 1 + n * g * g / s2; mc = g * (m[j] - c).sum() / s2 / pc
                res.append((s, int(q), n, float(abs(mu - truth) * prior[0, 1]), float(prec ** -0.5 * prior[0, 1]), float((mu - truth) * prec ** 0.5), float(abs(truth) * prior[0, 1]), float(abs(mc - truth) * prior[0, 1]), float((mc - truth) * pc ** 0.5)))
    json.dump(dict(rows=res, calib=info), open("results_shared.json", "w")); a = np.array(res); print(info)
    for n in range(1, 8): q = a[a[:, 2] == n]; print(n, "raw %.3f (z %.2f) calibrated %.3f (z %.2f) prior %.3f" % (q[:, 3].mean(), q[:, 5].std(), q[:, 7].mean(), q[:, 8].std(), q[:, 6].mean()))


def part_extra():
    """calibration, identifiability, timing and example cases"""
    T, idx, ob, yt = draw("test", 0); Y = bolster(ob, 0, S=64); soft = SOFT[T["kind"]]
    lev = np.linspace(0.05, 0.95, 19); cov = {}
    for nme, c in (("depth", [2]), ("stiffness", [71]), ("root rotation", [3, 4, 5]), ("joint rotation", list(range(6, 69)))):
        cov[nme] = [float(np.mean([(yt[:, q] >= np.quantile(Y[..., q], .5 - l / 2, 1)) & (yt[:, q] <= np.quantile(Y[..., q], .5 + l / 2, 1)) for q in c])) for l in lev]
    sink = np.where(soft & (T["p"] > 0), T["g"] - T["p"] / 1.5e5, 0); area = (soft & (T["p"] > 0)).sum((1, 2)); ds = sink.sum((1, 2)) / np.maximum(area, 1)
    e = pb.equil(np.repeat(np.zeros((1, D)), len(idx), 0), ob, jac=False)
    Pz = np.stack([pb.equil(Y[:, j], ob, jac=False)["P"][:, 0, 2] for j in range(24)], 1)
    err = np.abs(Y[..., 71].mean(1) - yt[:, 71]) * prior[T["kind"], 1]; sd = Y[..., 71].std(1) * prior[T["kind"], 1]
    r, y, _ = run("bolster", T, idx, ob, yt, 0, True); rr = run("rigid", T, idx, ob, yt, 0, True); rf = run("free", T, idx, ob, yt, 0, True)
    m = pb.equil(y, ob, maps=True, jac=False); mr = pb.equil(rr[1], ob, maps=True, jac=False)
    order = np.argsort(r["gmpjpe"]); lie, sit = np.where(T["kind"] == 0)[0], np.where(T["kind"] == 1)[0]
    med = lambda i: i[np.argsort(r["gmpjpe"][i])[len(i) // 2]]
    softest = lie[np.argsort(T["ksec"][lie])[len(lie) // 10]]; ex = np.array([softest, med(sit), order[-3]])
    np.savez_compressed(os.path.join(CACHE, "examples.npz"), ex=ex, p=T["p"][ex], g=T["g"][ex], ph=m["p"][ex], gh=m["g"][ex], gr=mr["g"][ex], y=y[ex], yr=rr[1][ex], yt=yt[ex], kind=T["kind"][ex], gm=r["gmpjpe"][ex], gmr=rr[0]["gmpjpe"][ex],
                        ksec=T["ksec"][ex], khat=m["q"]["k"][ex], **{"ob_" + k: v[ex] for k, v in ob.items()})
    conf = ob["conf"].mean(1)
    hard = r["gmpjpe"] >= np.quantile(r["gmpjpe"], 0.9)
    fail = {k: [float(v[hard].mean()), float(v[~hard].mean())] for k, v in dict(sink=ds * 1000, conf=conf, seated=T["kind"].astype(float), mass=T["mass"], pose_noise=np.abs(yt[:, 6:69]).mean(1), depth_noise=np.abs(yt[:, 2]), dist=np.linalg.norm(ob["t"] - ob["c"], axis=1), elev=np.degrees(np.arcsin(-ob["Rc"][:, 2, 2]))).items()}
    one = take(ob, slice(0, 1)); tm = {}
    for nme, f in (("fixed / free fit", lambda: fit(pb, one, Lam, "free")), ("rigid fit", lambda: fit(pb, one, Lam, "rigid")), ("BOLSTER, 1 step", lambda: bolster(one, 0, steps=1)), ("BOLSTER, 2 steps", lambda: bolster(one, 0)), ("BOLSTER, 8 steps", lambda: bolster(one, 0, steps=8)), ("regression", lambda: denoise(net("full", 0)[0], np.zeros((1, D)), 1.0, evidence(pb, one, True)))):
        f(); q = []
        for _ in range(15): t = time.time(); f(); q.append(time.time() - t)
        tm[nme] = float(np.median(q) * 1000)
    par = sum(p.numel() for p in net("prior", 0)[0].parameters())
    json.dump(dict(lev=lev.tolist(), cov=cov, ident=dict(sink=ds.tolist(), err=err.tolist(), sd=sd.tolist(), sdz=Pz.std(1).tolist(), kind=T["kind"].tolist()), fail=fail, time_ms=tm, params=par, prior=prior.tolist(), Lam=np.sqrt(np.diag(Lam)).tolist(),
                   hist=[net("prior", s)[1]["hist"] for s in range(SEEDS)]), open("results_extra.json", "w")); print(tm, par, fail)


def part_examples():
    """redo the rigid fit of the three scenes drawn in the qualitative figure"""
    f = os.path.join(CACHE, "examples.npz"); z = dict(np.load(f)); ob = {k[3:]: v for k, v in z.items() if k.startswith("ob_")}
    z["yr"] = fit(pb, ob, Lam, "rigid"); c = dict(ob, dh=ob["dh"] * 0); a, b = (pb.equil(q, c, jac=False)["P"][:, :22] for q in (z["yr"], z["yt"]))
    z["gmr"] = np.linalg.norm(a - b, axis=2).mean(1) * 1000; np.savez(f, **z); print(z["gmr"], z["gm"])


if __name__ == "__main__":
    for p in sys.argv[1:]: globals()["part_" + p]()
