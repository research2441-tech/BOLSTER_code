"""Every number quoted in the paper: means, seed spread, paired tests with Holm correction, bootstrap intervals."""
import json
import numpy as np
from scipy.stats import wilcoxon, rankdata
from equilibrium import load_scenes

M, A, O = np.load("results_main.npz"), np.load("results_ablation.npz"), np.load("results_ood.npz")
KEYS = ("gmpjpe", "mpjpe", "pelvis_z", "pelvis_dz", "pen", "sink_err", "float", "lnk", "p_mae", "p_r", "p_peak", "force", "crps_depth", "crps_lnk", "z_depth", "z_lnk")


def get(z, pre, k): v = [z[f] for f in z.files if f.startswith(pre + "|") and f.split("|")[-1] == k]; return np.stack(v) if v else None


def paired(a, b):
    d = a - b; r = rankdata(np.abs(d)); g = np.random.default_rng(0); bs = [d[g.integers(len(d), size=len(d))].mean() for _ in range(5000)]
    return dict(diff=float(d.mean()), lo=float(np.quantile(bs, .025)), hi=float(np.quantile(bs, .975)), p=float(wilcoxon(a, b).pvalue), rb=float((r[d > 0].sum() - r[d < 0].sum()) / r.sum()))


def holm(d):
    ks = sorted(d, key=lambda k: d[k]["p"]); m = 0
    for i, k in enumerate(ks): m = max(m, min(1, d[k]["p"] * (len(ks) - i))); d[k]["holm"] = m
    return d


def summ(z, pre): return {k: (float(v.mean()), float(v.mean(1).std(ddof=1))) if not k.startswith("z_") else (float(v.std()), 0.0) for k in KEYS if (v := get(z, pre, k)) is not None}


out = {}
B = ["frontend", "none", "rigid", "rigid_cop", "band", "fixed", "regress", "diffusion", "free", "oracle"]
for n in ("test", "soft", "rigid"):
    out[n] = {m: summ(M, "%s|%s" % (n, m)) for m in B + ["bolster"]}; kd = load_scenes(n)["kind"]
    for m in B + ["bolster"]: g = get(M, "%s|%s" % (n, m), "gmpjpe").mean(0); out[n][m]["lying"], out[n][m]["sitting"] = float(g[kd == 0].mean()), float(g[kd == 1].mean())
    out[n + "_tests"] = {k: holm({m: paired(get(M, "%s|%s" % (n, m), k).mean(0), get(M, "%s|bolster" % n, k).mean(0)) for m in B[1:]}) for k in ("gmpjpe", "pelvis_z", "sink_err")}
    out[n + "_fixedfree"] = {k: paired(get(M, n + "|fixed", k).mean(0), get(M, n + "|free", k).mean(0)) for k in ("gmpjpe", "pelvis_z", "lnk")}
AB = ["-balance", "-moments", "-joints2d", "-compliance", "iso metric", "diag metric", "mean sampler", "last only"]
out["ablation"] = {m: summ(A, m) for m in AB}
out["ablation_tests"] = {k: holm({m: paired(get(A, m, k).mean(0), get(M, "test|bolster", k).mean(0)) for m in AB}) for k in ("gmpjpe", "sink_err")}
out["ood"] = {n: {m: summ(O, "%s|%s" % (n, m)) for m in ("-compliance", "-balance")} for n in ("soft", "rigid")}
out["ood_tests"] = {n: {k: holm({m: paired(get(O, "%s|%s" % (n, m), k).mean(0), get(M, n + "|bolster", k).mean(0)) for m in ("-compliance", "-balance")}) for k in ("gmpjpe", "pelvis_z")} for n in ("soft", "rigid")}
R = json.load(open("results_bedpress.json")); pid = np.array(R["pid"]); X = {k: np.array([np.array(R[k])[pid == p].mean(0) for p in np.unique(pid)]) for k in ("rigid", "tissue", "pooled", "permat")}
out["bed"] = {k: dict(r=float(v[:, 0].mean()), r_sd=float(v[:, 0].std(ddof=1)), miss=float(v[:, 1].mean()), miss_sd=float(v[:, 1].std(ddof=1)), area=float(v[:, 2].mean()), meas=float(v[:, 3].mean())) for k, v in X.items()}
out["bed_tests"] = {k: holm({m: paired(X[m][:, i] * s, X["pooled"][:, i] * s) for m in ("rigid", "tissue", "permat")}) for k, i, s in (("miss", 1, 1), ("r", 0, -1))}
json.dump(out, open("stats.json", "w"), indent=1)
if __name__ == "__main__":
    f = lambda d: " ".join("%s %.2f/%.2f" % (k, *v) if isinstance(v, tuple) else "%s %.1f" % (k, v) for k, v in d.items())
    for n in ("test", "soft", "rigid"):
        print("==", n)
        for m in out[n]: print("%-10s" % m, f(out[n][m]))
        print({k: {q: round(w, 6) if q == "p" else round(w, 2) for q, w in v.items()} for k, v in out[n + "_fixedfree"].items()})
    print("== ablation"); [print("%-13s" % m, f(out["ablation"][m]), {q: float("%.3g" % w) for q, w in out["ablation_tests"]["gmpjpe"][m].items()}) for m in AB]
    print("== ood"); [print(n, m, f(out["ood"][n][m]), {q: float("%.3g" % w) for q, w in out["ood_tests"][n]["gmpjpe"][m].items()}, {q: float("%.3g" % w) for q, w in out["ood_tests"][n]["pelvis_z"][m].items()}) for n in ("soft", "rigid") for m in ("-compliance", "-balance")]
    print("== bed", json.dumps(out["bed"])); print(json.dumps(out["bed_tests"]))
    print("max holm p, test G:", max(v["holm"] for v in out["test_tests"]["gmpjpe"].values()), {m: "%.1e" % v["holm"] for m, v in out["test_tests"]["pelvis_z"].items()})
