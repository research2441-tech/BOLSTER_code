"""Result figures (grayscale) from the saved results. usage: python figs_results.py <output folder>"""
import json, os, sys
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from equilibrium import *
from sim import DESC
plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "Liberation Serif", "DejaVu Serif"], "mathtext.fontset": "stix", "font.size": 8.5, "axes.labelsize": 8.5, "axes.titlesize": 8.8,
                     "legend.fontsize": 7.6, "xtick.labelsize": 7.8, "ytick.labelsize": 7.8, "savefig.dpi": 400, "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False, "axes.titlelocation": "left", "lines.linewidth": 1.3})
OUT = sys.argv[1]; W1, W2 = 3.45, 7.1
M = np.load("results_main.npz"); A = np.load("results_ablation.npz"); X = json.load(open("results_extra.json")); SW = json.load(open("results_sweeps.json")); BD = json.load(open("results_bedpress.json")); SH = json.load(open("results_shared.json")); SH = np.array(SH["rows"] if isinstance(SH, dict) else SH)
KIND = {n: load_scenes(n)["kind"] for n in ("test", "soft", "rigid")}
NAME = dict(frontend="Front end", none="2D joints only", rigid="Rigid contact", rigid_cop="Rigid + balance point", band="Tolerance band", fixed="Fixed stiffness", regress="Regression", diffusion="Diffusion, unprojected", free="Load balance fit", bolster="BOLSTER", oracle="True stiffness fit")


def get(n, m, k): return np.stack([M[f] for f in M.files if f.startswith("%s|%s|" % (n, m)) and f.endswith("|" + k)])


def ci(v, n=4000):
    g = np.random.default_rng(0); b = [v[g.integers(len(v), size=len(v))].mean() for _ in range(n)]; return np.quantile(b, [.025, .975])


def save(fig, n): fig.savefig("%s/%s.png" % (OUT, n), bbox_inches="tight", pad_inches=0.03); plt.close(fig)


def fig_main():
    fig, ax = plt.subplots(1, 2, figsize=(W2, 2.75), gridspec_kw=dict(width_ratios=[1.25, 1], wspace=0.30))
    ms = ["rigid_cop", "rigid", "none", "band", "diffusion", "regress", "fixed", "free", "bolster"]; k = KIND["test"]
    for i, m in enumerate(ms[::-1]):
        g = get("test", m, "gmpjpe").mean(0)
        for c, mk, fc, dy in ((0, "o", "black", 0.15), (1, "s", "white", -0.15)):
            v = g[k == c]; lo, hi = ci(v); ax[0].plot([lo, hi], [i + dy] * 2, color="black", lw=1.0); ax[0].plot(v.mean(), i + dy, mk, mfc=fc, mec="black", ms=5, label=("Lying" if c == 0 else "Sitting") if i == 0 else None)
    ax[0].set_yticks(range(len(ms))); ax[0].set_yticklabels([NAME[m] for m in ms[::-1]]); ax[0].set_xlim(0, 95); ax[0].set_xlabel("Global joint error (mm)"); ax[0].grid(axis="x", color="0.88", lw=0.6); ax[0].set_axisbelow(True)
    ax[0].legend(loc="lower right", bbox_to_anchor=(1.0, 0.02), handletextpad=0.3); ax[0].set_title("(a) Pose accuracy")
    ax[0].get_yticklabels()[0].set_fontweight("bold")
    off = dict(rigid=(7, -5, "left"), rigid_cop=(7, 5, "left"), none=(-7, 2, "right"), band=(-7, 2, "right"), fixed=(-8, 5, "right"), free=(-9, -4, "right"), bolster=(-3, -14, "center"), regress=(-2, 14, "center"))
    for m in ("rigid_cop", "rigid", "none", "band", "regress", "fixed", "free", "bolster"):
        x, y = get("test", m, "pen").mean(), get("test", m, "pelvis_z").mean(); ax[1].plot(x, y, "o", mfc="black" if m == "bolster" else "0.75", mec="black", ms=6)
        d = off[m]; ax[1].annotate(NAME[m], (x, y), xytext=d[:2], textcoords="offset points", fontsize=7.4, ha=d[2], va="center", fontweight="bold" if m == "bolster" else "normal")
    t = TRUEPEN; ax[1].axvline(t, color="0.4", lw=0.9, ls=(0, (4, 2))); ax[1].text(t + 0.4, 57.5, "reference", fontsize=7.4, ha="left", va="center")
    ax[1].set_xlim(0, 42); ax[1].set_ylim(0, 60); ax[1].set_xlabel("Conventional penetration depth (mm)"); ax[1].set_ylabel("Pelvis height error (mm)"); ax[1].set_title("(b) Penetration and height error")
    save(fig, "main")


def reference_pen():
    T = load_scenes("test"); g = np.maximum(T["g"], 0) * SOFT[T["kind"]]; c = g > 0.002; return float(np.mean(g.sum((1, 2)) / np.maximum(c.sum((1, 2)), 1)) * 1000)


def fig_ident():
    fig, ax = plt.subplots(1, 3, figsize=(W2, 2.45), gridspec_kw=dict(wspace=0.40)); s, e0, e1 = [], [], []
    for nm in ("test", "soft"):                                     # stiffness error against how far the support really sinks
        T = load_scenes(nm); g = np.maximum(T["g"] - T["p"] / KTIS, 0) * SOFT[T["kind"]]; w = T["p"] * SOFT[T["kind"]]
        s.append((g * w).sum((1, 2)) / w.sum((1, 2)) * 1000); e0.append(get(nm, "fixed", "lnk").mean(0)); e1.append(get(nm, "bolster", "lnk").mean(0))
    s, e0, e1 = map(np.concatenate, (s, e0, e1)); q = np.quantile(s, np.linspace(0, 1, 9)); c = np.clip(np.digitize(s, q[1:-1]), 0, 7)
    for e, mk, fc, ls, lb in ((e0, "s", "white", (0, (4, 2)), "Prior mean"), (e1, "o", "black", "-", "BOLSTER")):
        ax[0].errorbar([np.median(s[c == i]) for i in range(8)], [e[c == i].mean() for i in range(8)], yerr=[1.96 * e[c == i].std() / np.sqrt((c == i).sum()) for i in range(8)], marker=mk, mfc=fc, ls=ls, color="black", ms=4, capsize=2, label=lb)
    ax[0].set_xlabel("Support deflection under the load (mm)"); ax[0].set_ylabel("Stiffness error $|\\Delta\\ln k|$"); ax[0].set_ylim(0, None); ax[0].set_xlim(0, None); ax[0].legend(loc="upper left", bbox_to_anchor=(0.05, 1.0)); ax[0].set_title("(a) One person")
    print("defl bins", [float(np.median(s[c == i]).round(1)) for i in range(8)], [float(e0[c == i].mean().round(2)) for i in range(8)], [float(e1[c == i].mean().round(2)) for i in range(8)])
    n = np.arange(1, 8); p0 = SH[SH[:, 2] == 1][:, 6].mean()
    for col, mk, fc, ls, lb in ((3, "s", "white", (0, (4, 2)), "Raw pooling"), (7, "o", "black", "-", "Calibrated pooling")):
        u = np.array([[SH[(SH[:, 2] == i) & (SH[:, 0] == r)][:, col].mean() for r in range(5)] for i in n]); ax[1].errorbar(n, u.mean(1), yerr=u.std(1, ddof=1), marker=mk, mfc=fc, ls=ls, color="black", ms=4, capsize=2, label=lb)
    ax[1].axhline(p0, color="0.5", lw=1); ax[1].text(7.2, p0 - 0.012, "prior mean", ha="right", va="top", fontsize=7.6); ax[1].legend(loc="lower left")
    ax[1].set_xlabel("People seen on the same support"); ax[1].set_ylabel("Stiffness error $|\\Delta\\ln k|$"); ax[1].set_ylim(0, 0.75); ax[1].set_xticks(n); ax[1].set_title("(b) Shared support")
    lab = ["Trained\nrange", "Softer", "Hard"]; O = np.load("results_ood.npz"); wd = 0.36
    ga = lambda nm, mm: np.stack([O[f] for f in O.files if f.startswith("%s|%s|" % (nm, mm)) and f.endswith("|gmpjpe")]).mean(0)
    fx = [np.stack([A["-compliance|%d|gmpjpe" % r] for r in range(5)]).mean(0), ga("soft", "-compliance"), ga("rigid", "-compliance")]; bo = [get(nm, "bolster", "gmpjpe").mean(0) for nm in ("test", "soft", "rigid")]
    for i in range(3):
        for v, dx, fc, h, l in ((fx[i], -wd / 2, "white", "////", "Fixed stiffness"), (bo[i], wd / 2, "0.35", None, "Inferred stiffness")):
            lo, hi = ci(v); ax[2].bar(i + dx, v.mean(), wd * 0.92, fc=fc, ec="black", hatch=h, lw=0.8, label=l if i == 0 else None); ax[2].plot([i + dx] * 2, [lo, hi], color="black", lw=1.1)
    ax[2].set_xticks(range(3)); ax[2].set_xticklabels(lab); ax[2].set_ylabel("Global joint error (mm)"); ax[2].set_ylim(0, 58); ax[2].legend(loc="upper center", ncol=1, handlelength=1.5); ax[2].set_title("(c) Outside the training range"); save(fig, "ident")


def series(kind, m, key):
    v = sorted({r["val"] for r in SW if r["kind"] == kind and r["method"] == m}); y = [[r[key] for r in SW if r["kind"] == kind and r["method"] == m and r["val"] == q] for q in v]; return np.array(v), np.array([np.mean(q) for q in y]), np.array([np.std(q, ddof=1) for q in y])


def fig_robust():
    fig, ax = plt.subplots(1, 4, figsize=(W2, 2.2), gridspec_kw=dict(wspace=0.42)); st = dict(rigid=("s", "0.55", "-"), none=("^", "0.55", (0, (1, 1.2))), fixed=("D", "black", (0, (4, 2))), bolster=("o", "black", "-"))
    for i, (kd, sc, xl) in enumerate((("depth", 100, "Depth noise (cm)"), ("px", 1, "2D joint noise (px)"))):
        for m in ("rigid", "none", "fixed", "bolster"):
            v, y, e = series(kd, m, "gmpjpe"); mk, c, ls = st[m]; ax[i].errorbar(v * sc, y, yerr=e, marker=mk, color=c, ls=ls, ms=4, mfc="white" if m in ("fixed", "none") else c, capsize=1.5, label=NAME[m])
        ax[i].set_xlabel(xl); ax[i].set_ylim(0, None); ax[i].set_xticks([round(q * sc) for q in v])
    ax[0].set_ylabel("Global joint error (mm)")
    for kd, lab, mk, fc, ls in (("mass", "body mass", "o", "black", "-"), ("tissue", "tissue modulus", "s", "white", (0, (4, 2)))):
        v, y, e = series(kd, "bolster", "gmpjpe"); y0 = series("steps", "bolster", "gmpjpe"); b = y0[1][list(y0[0]).index(2)]; v = np.r_[v, 1.0]; y = np.r_[y, b]; o = np.argsort(v); ax[2].plot(v[o], y[o], marker=mk, color="black", mfc=fc, ls=ls, ms=4, label=lab)
    ax[2].set_xlabel("Assumed / true value"); ax[2].set_xscale("log", base=2); ax[2].set_xticks([0.5, 1, 2]); ax[2].set_xticklabels(["0.5", "1", "2"]); ax[2].set_ylim(0, 40); ax[2].legend(loc="upper center", handlelength=2.2)
    for m in ("rigid", "bolster"):
        v, y, e = series("scan", m, "gmpjpe"); v = np.r_[v, 0]; y = np.r_[y, get("test", m, "gmpjpe").mean()]; o = np.argsort(v); mk, c, ls = st[m]; ax[3].plot(v[o] * 100, y[o], marker=mk, color=c, ls=ls, ms=4)
    ax[3].set_xlabel("Scan height error (cm)"); ax[3].set_ylim(0, 115); ax[3].set_xticks([-2, -1, 0, 1, 2])
    for a, t in zip(ax, ("(a)", "(b)", "(c)", "(d)")): a.set_title(t)
    h, l = ax[0].get_legend_handles_labels(); fig.legend(h, l, loc="upper center", ncol=4, bbox_to_anchor=(0.5, 1.10), handlelength=2.6); save(fig, "robust")


def fig_calib():
    fig, ax = plt.subplots(1, 2, figsize=(W1, 1.75), gridspec_kw=dict(wspace=0.45)); l = np.array(X["lev"]); ax[0].plot([0, 1], [0, 1], color="0.6", lw=0.9)
    for (k, v), ls, mk in zip(X["cov"].items(), ("-", (0, (4, 2)), (0, (1, 1.2)), (0, (5, 1.5, 1, 1.5))), ("o", "s", "^", "D")): ax[0].plot(l, v, color="black", ls=ls, marker=mk, ms=2.8, markevery=3, mfc="white", lw=1.0, label=k)
    ax[0].set_xlabel("Nominal coverage"); ax[0].set_ylabel("Observed coverage"); ax[0].set_xlim(0, 1); ax[0].set_ylim(0, 1); ax[0].set_yticks([0, 0.5, 1]); ax[0].set_xticks([0, 0.5, 1]); ax[0].set_title("(a)")
    v, y, e = series("steps", "bolster", "gmpjpe"); ax[1].errorbar(v, y, yerr=e, marker="o", color="black", ms=4, capsize=2); ax[1].set_xscale("log", base=2); ax[1].set_xticks(v); ax[1].set_xticklabels([str(int(q)) for q in v]); ax[1].set_ylim(0, 30); ax[1].set_xlabel("Sampling steps"); ax[1].set_ylabel("Joint error (mm)"); ax[1].set_title("(b)")
    h, q = ax[0].get_legend_handles_labels(); fig.legend(h, q, loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.22), handlelength=2.8, columnspacing=1.2); save(fig, "calib")


def fig_bed():
    z = np.load(os.path.join(CACHE, "bed_examples.npz")); fig = plt.figure(figsize=(W2, 2.75)); wr = []
    for i in range(3): wr += [1, 1, 1, 0.30]
    gs = fig.add_gridspec(1, 14, width_ratios=wr + [0.75, 5.0], wspace=0.12)
    for i in range(3):
        for j, (k, t) in enumerate((("meas", "Meas."), ("fit", "Bal."), ("rigid", "Rigid"))):
            a = fig.add_subplot(gs[0, 4 * i + j]); m = z[k][i]; m = m / m.sum(); a.imshow(m, cmap="gray_r", origin="lower", aspect="auto", vmin=0, vmax=np.quantile(z["meas"][i] / z["meas"][i].sum(), 0.995)); a.set_xticks([]); a.set_yticks([]); a.set_title(t, fontsize=7.6, loc="center", pad=3)
            for q in a.spines.values(): q.set_visible(True); q.set_lw(0.6)
            if j == 1: a.set_xlabel("P%d, surface %d" % (z["pid"][i], z["mat"][i]), fontsize=7.8)
            if i == j == 0: a.text(0, 1.10, "(a) Load maps", transform=a.transAxes, fontsize=8.8, va="bottom")
    a = fig.add_subplot(gs[0, 13]); k = np.array(BD["kgrid"]) / 1e3; C = np.array(BD["curve"])
    for m, (ls, mk) in enumerate((("-", "o"), ((0, (4, 2)), "s"), ((0, (1, 1.2)), "^"), ((0, (5, 1.5, 1, 1.5)), "D"), ("-", "v"))): a.plot(k, C[m], color="black" if m != 4 else "0.55", ls=ls, marker=mk, ms=3, markevery=2, mfc="white", lw=1.0, label="Surface %d" % (m + 1))
    a.set_xscale("log"); a.set_xlabel("Assumed stiffness $k$ (kN/m$^3$)"); a.set_ylabel("Misplaced load"); a.set_ylim(0.34, 0.80); a.legend(loc="upper left", bbox_to_anchor=(0.03, 1.0), ncol=2, columnspacing=0.8, handlelength=1.9, handletextpad=0.4); a.text(0, 1.10, "(b) Load placed wrongly", transform=a.transAxes, fontsize=8.8, va="bottom"); save(fig, "bed")


def fig_qual():
    z = np.load(os.path.join(CACHE, "examples.npz")); pb = Problem(np.array(X["prior"])); L = pb.L; full = np.load(os.path.join(CACHE, "fullmesh.npz")); ob = {k[3:]: z[k] for k in z.files if k.startswith("ob_")}
    fig, ax = plt.subplots(3, 4, figsize=(W2, 4.5), gridspec_kw=dict(width_ratios=[1.75, 1.75, 1.05, 1.05], height_ratios=[1, 1.75, 1], wspace=0.16, hspace=0.75)); lab = ["(a) Lying, soft support", "(b) Sitting", "(c) Failure case"]
    def verts(y):
        q = pb.decode(y, ob); v, _ = skin_(q, L); return v
    from body import skin
    def skin_(q, L): v, P = skin(q["R"], L.J[q["body"]] * q["scale"][:, None, None], L.V[q["body"]] * q["scale"][:, None, None].astype(np.float32), L.W); return v + q["t"][:, None], P
    ref, est, rig = (verts(z[k]) for k in ("yt", "y", "yr"))
    for i in range(3):
        kd = int(z["kind"][i]); hs = SEATH if kd else 0
        for j, (v, t) in enumerate(((est, "BOLSTER %.0f mm" % z["gm"][i]), (rig, "Rigid contact %.0f mm" % z["gmr"][i]))):
            a = ax[i, j]; xx = np.linspace(0, 2.2, 88)
            if kd: a.fill_between([0.55, 1.05], 0.0, SEATH, color="0.88", lw=0); a.plot([0.55, 1.05, 1.05, 1.75], [SEATH, SEATH, 0, 0], color="black", lw=1)
            else: a.fill_between([0, 2.2], -0.16, 0, color="0.88", lw=0); a.plot([0, 2.2], [0, 0], color="black", lw=1)
            a.scatter(ref[i, ::2, 0], ref[i, ::2, 2], s=0.5, color="0.62", lw=0, rasterized=True); a.scatter(v[i, ::3, 0], v[i, ::3, 2], s=0.5, color="black", lw=0, rasterized=True)
            if kd: a.set_xlim(0.2, 1.75); a.set_ylim(-0.05, 1.40)
            else: a.set_xlim(0.05, 2.15); a.set_ylim(-0.16, 0.62)
            a.set_aspect("equal"); a.axis("off"); a.set_title(t, fontsize=8, loc="center", pad=2)
        vm = z["p"][i].max() * 0.9
        for j, (p, t) in enumerate(((z["p"][i], "Reference"), (z["ph"][i], "BOLSTER"))):
            a = ax[i, 2 + j]; r = (slice(16, 72), slice(4, 36)) if kd else (slice(None), slice(None)); a.imshow(p[r].T, cmap="gray_r", origin="lower", vmin=0, vmax=vm, aspect="equal"); a.set_xticks([]); a.set_yticks([]); a.set_title("%s\npeak %.1f kPa" % (t, p.max() / 1000), fontsize=7.6, loc="center", pad=3)
            for q in a.spines.values(): q.set_visible(True); q.set_lw(0.6)
    fig.canvas.draw()
    for i in range(3):
        y = max(q.get_position().y1 for q in ax[i]); fig.text(0.125, y + (0.075 if i != 1 else 0.045), lab[i], fontsize=8.8, fontweight="bold", va="bottom", ha="left")
    save(fig, "qual")


TRUEPEN = reference_pen()
if __name__ == "__main__":
    for f in (sys.argv[2:] or ["main", "ident", "robust", "calib", "bed", "qual"]): globals()["fig_" + f]()
    print("reference penetration %.1f mm" % TRUEPEN)
