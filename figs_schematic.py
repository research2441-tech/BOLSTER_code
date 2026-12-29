"""Schematic figures (grayscale). usage: python figs_schematic.py <output folder>"""
import sys, os
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Polygon, Ellipse, Rectangle
plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "Liberation Serif", "DejaVu Serif"], "mathtext.fontset": "stix", "font.size": 8.5, "savefig.dpi": 400})
OUT = sys.argv[1] if len(sys.argv) > 1 else "."
K = "black"


def box(ax, x, y, w, h, t, fc="white", lw=0.9, fs=8.3, ls="-", bold=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.06", fc=fc, ec=K, lw=lw, ls=ls))
    ax.text(x + w / 2, y + h / 2, t, ha="center", va="center", fontsize=fs, fontweight="bold" if bold else "normal", linespacing=1.18)


def arr(ax, a, b, ls="-", rad=0, lw=0.95, lab=None, lp=None, fs=7.6, ha="center"):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=8, lw=lw, ls=ls, color=K, connectionstyle="arc3,rad=%g" % rad, shrinkA=0, shrinkB=0))
    if lab: ax.text(*lp, lab, fontsize=fs, ha=ha, va="center")


def poly(ax, pts, ls="-", lw=0.95):
    ax.plot(*zip(*pts[:-1]), color=K, lw=lw, ls=ls, solid_joinstyle="miter"); arr(ax, pts[-2], pts[-1], ls=ls, lw=lw)


def architecture():
    """inference loop, outputs and the training path with its dashed reverse-mode gradient"""
    fig, ax = plt.subplots(figsize=(7.1, 4.55)); ax.set_xlim(0, 14.2); ax.set_ylim(-1.55, 7.7); ax.axis("off")
    for x, w, t in ((0.1, 2.5, "Evidence"), (3.35, 7.05, "Posterior sampling (repeated for each noise level)"), (11.6, 2.4, "Output")):
        ax.text(x + w / 2, 7.42, t, ha="center", va="center", fontsize=9, fontweight="bold")
    ax.add_patch(Rectangle((3.35, 0.55), 7.05, 6.5, fc="none", ec="0.45", lw=0.8, ls=(0, (1, 1.5))))
    box(ax, 0.1, 5.55, 2.5, 1.15, "2D joints\nfrom the image"); box(ax, 0.1, 3.45, 2.5, 1.15, "Front-end body\n(pose, shape, depth)", fs=7.8); box(ax, 0.1, 1.35, 2.5, 1.15, "Scene scan,\nempty support")
    box(ax, 4.05, 3.35, 2.1, 1.35, "Denoiser\n$f_\\theta(\\mathbf{y}_t,t,\\mathbf{c})$", fc="0.93")
    box(ax, 7.4, 3.35, 2.7, 1.35, "Projection in the\nmetric $\\mathbf{C}_t^{-1}$", fc="0.80", lw=1.5)
    box(ax, 7.4, 5.55, 2.7, 1.15, "2D joint residual\n$\\mathbf{r}_{\\mathrm{2D}},\\ \\mathbf{J}_{\\mathrm{2D}}$")
    box(ax, 7.4, 1.35, 2.7, 1.15, "Load balance\nresidual $\\mathbf{r}_{\\mathrm{eq}},\\ \\mathbf{J}_{\\mathrm{eq}}$", fc="0.93")
    box(ax, 4.05, 1.35, 2.1, 1.15, "Next noise level\n$\\mathbf{y}_{t'}$", fs=7.8)
    poly(ax, [(2.6, 6.125), (7.4, 6.125)]); arr(ax, (2.6, 4.025), (4.05, 4.025)); ax.text(3.72, 4.28, "$\\mathbf{c}$", fontsize=8.5, ha="center")
    poly(ax, [(2.6, 1.925), (3.0, 1.925), (3.0, 0.92), (8.75, 0.92), (8.75, 1.35)])
    ax.plot([3.0, 3.0], [1.925, 4.025], color=K, lw=0.95); ax.plot([3.0, 3.0], [1.925, 4.025], "o", color=K, ms=2.6)      # the scan also enters c
    arr(ax, (6.15, 4.025), (7.4, 4.025)); ax.text(6.76, 4.33, "$\\hat{\\mathbf{y}}_0$", fontsize=8.5, ha="center")
    arr(ax, (8.75, 5.55), (8.75, 4.70)); arr(ax, (8.75, 2.50), (8.75, 3.35))
    poly(ax, [(7.4, 3.62), (6.76, 3.62), (6.76, 1.925), (6.15, 1.925)]); ax.text(7.04, 2.78, "$\\tilde{\\mathbf{y}}_0$", fontsize=8.5, ha="center")
    arr(ax, (5.1, 2.50), (5.1, 3.35))
    for y, t in ((5.75, "Body mesh"), (4.35, "Indentation and\nstiffness"), (2.95, "Contact pressure"), (1.55, "Ambiguity\n(spread of draws)")): box(ax, 11.6, y, 2.4, 0.95, t)
    ax.plot([10.1, 10.95], [4.025, 4.025], color=K, lw=0.95); ax.plot([10.95, 10.95], [2.025, 6.225], color=K, lw=0.95)
    for y in (6.225, 4.825, 3.425, 2.025): arr(ax, (10.95, y), (11.6, y))
    # training row
    ax.text(0.1, -0.02, "Training only", fontsize=9, fontweight="bold", va="center")
    box(ax, 0.1, -1.42, 2.5, 1.0, "Settled bodies\n$\\mathbf{y}_0$, noised to $\\mathbf{y}_t$"); box(ax, 7.4, -1.42, 2.7, 1.0, "Weighted denoising\nloss $\\mathcal{L}$"); box(ax, 4.05, -1.42, 2.1, 1.0, "Denoiser $f_\\theta$", fc="0.93")
    arr(ax, (2.6, -0.92), (4.05, -0.92)); arr(ax, (6.15, -0.76), (7.4, -0.76)); arr(ax, (7.4, -1.10), (6.15, -1.10), ls=(0, (3, 2)))
    ax.plot([10.75, 11.45], [-0.76, -0.76], color=K, lw=0.95); ax.text(11.6, -0.76, "forward pass", fontsize=7.8, va="center")
    ax.plot([10.75, 11.45], [-1.16, -1.16], color=K, lw=0.95, ls=(0, (3, 2))); ax.text(11.6, -1.16, "reverse-mode gradient", fontsize=7.8, va="center")
    fig.savefig(OUT + "/arch.png", bbox_inches="tight", pad_inches=0.03); plt.close(fig)


def concept():
    """one body profile under three readings of penetration"""
    fig, axs = plt.subplots(1, 3, figsize=(7.1, 2.05)); x = np.linspace(-1, 1, 400)
    body = lambda s: 0.62 * (np.abs(x) ** 2.6) + s
    ttl = ["(a) Rigid scene: overlap is error", "(b) Tolerance: overlap is ignored", "(c) Load balance: overlap is weighed"]
    for k, ax in enumerate(axs):
        s = [0.015, -0.42, -0.26][k]; b = body(s); m = np.abs(x) < 0.97
        ax.plot([-1.3, 1.25], [0, 0], color=K, lw=1.0, ls=(0, (4, 2))); yb = -0.86
        if k == 0: ax.fill_between([-1.25, 1.25], yb, 0, color="0.86", lw=0)
        else:
            surf = np.minimum(0, b); xx = np.r_[-1.25, x, 1.25]; ss = np.r_[0, surf, 0]; ax.fill_between(xx, yb, ss, color="0.86", lw=0)
            if k == 2: ax.fill_between(x, surf, 0, color="0.55", lw=0)
            if k == 1: ax.fill_between(x, surf, 0, facecolor="white", edgecolor="0.4", hatch="////", lw=0)
        ax.plot(x[m], b[m], color=K, lw=2.0); ax.plot([-1.25, 1.25], [yb, yb], color=K, lw=1.4)
        ax.annotate("", (0, s + 0.10), (0, s + 0.62), arrowprops=dict(arrowstyle="-|>", lw=1.4, color=K)); ax.text(0.08, s + 0.47, "$mg$", fontsize=9)
        if k == 2:
            for q in np.linspace(-0.55, 0.55, 7):
                d = -min(0, float(0.62 * abs(q) ** 2.6 + s))
                if d > 0.03: ax.annotate("", (q, -d - 0.015), (q, -d - 0.05 - 0.95 * d), arrowprops=dict(arrowstyle="-|>", lw=0.9, color=K, mutation_scale=6))
            ax.text(-1.2, -0.74, "$\\sum p\\,\\Delta A=mg$", fontsize=8.5, va="center")
        if k == 0: ax.text(0, -0.45, "body lifted,\nno depth cue left", ha="center", va="center", fontsize=8.2)
        if k == 1: ax.text(0, -0.65, "any depth passes", ha="center", va="center", fontsize=8.2)
        ax.text(-1.31, 0.04, "scan", fontsize=7.2, va="bottom", ha="left"); ax.set_xlim(-1.32, 1.28); ax.set_ylim(-0.92, 0.82); ax.axis("off"); ax.set_title(ttl[k], fontsize=8.8, pad=3)
    fig.subplots_adjust(wspace=0.10, left=0.005, right=0.995, top=0.89, bottom=0.01); fig.savefig(OUT + "/concept.png", bbox_inches="tight", pad_inches=0.03); plt.close(fig)


if __name__ == "__main__": architecture(); concept()
