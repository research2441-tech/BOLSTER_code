"""Run time per test scene, front end excluded. Run it on an otherwise idle machine."""
import json, time
from experiments import *

if __name__ == "__main__":
    T, idx, ob, yt = draw("test", 0); n = len(idx); out = {}
    fit(pb, take(ob, np.arange(20)), Lam, "free")          # compile first
    def t(f, k):
        v = []
        for _ in range(3): a = time.perf_counter(); f(); v.append(time.perf_counter() - a)
        out[k] = 1000 * float(np.median(v)) / n; print(k, "%.2f ms" % out[k], flush=True)
    m, _ = net("full", 0); t(lambda: denoise(m, np.zeros((n, D)), 1.0, evidence(pb, ob, True)), "regress")
    t(lambda: fit(pb, ob, Lam, "free"), "free"); t(lambda: fit(pb, ob, Lam, "rigid"), "rigid")
    for s in (1, 2, 8): t(lambda: bolster(ob, 0, steps=s), "b%d" % s)
    json.dump(dict(ms=out), open("results_timing.json", "w"))
