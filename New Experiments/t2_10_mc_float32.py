import time
import numpy as np
from scipy.stats import qmc
from certcore import (Example1, Example2, coeffs, paper_params, fit_u, build_certificate, integrals,
                      bounds, summarize, features, dfeatures)


def finish(P, x1, x2):
    ch = np.where(P.phi(x1, x2) < 0, 1, 2)
    return x1, x2, np.full(x1.size, np.pi / x1.size), ch


def disc_points_mc(P, n, rng):
    r = np.sqrt(rng.uniform(0, 1, n))
    t = rng.uniform(0, 2 * np.pi, n)
    return finish(P, r * np.cos(t), r * np.sin(t))


def make_sobol(seed):
    try:
        return qmc.Sobol(d=2, scramble=True, rng=np.random.default_rng(seed))
    except TypeError:
        return qmc.Sobol(d=2, scramble=True, seed=seed)


def disc_points_sobol(P, m, seed):
    u = make_sobol(seed).random_base2(m)
    r = np.sqrt(u[:, 0])
    t = 2 * np.pi * u[:, 1]
    return finish(P, r * np.cos(t), r * np.sin(t))


def integrals_float32(P, net, rule, chunk=6000):
    x1, x2, w, ch = rule
    f32 = np.float32
    p = {k: np.asarray(v, dtype=f32) for k, v in net.items()}
    I1 = I2 = I3 = f32(0.0)
    for sl in np.array_split(np.arange(x1.size), max(1, x1.size // chunk)):
        y1, y2 = x1[sl].astype(f32), x2[sl].astype(f32)
        ww, cc = w[sl].astype(f32), ch[sl]
        aa = P.a_of(cc).astype(f32)
        tp1, tp2 = (np.asarray(t, dtype=f32) for t in P.tau_p(x1[sl], x2[sl]))
        G1, G2 = (np.asarray(t, dtype=f32) for t in P.gradG(x1[sl], x2[sl]))
        fv = np.asarray(P.f(x1[sl], x2[sl]), dtype=f32)
        _, B1, B2 = dfeatures(P, p["W"], p["b"], y1, y2, cc)
        gu1, gu2 = G1 + B1 @ p["c"], G2 + B2 @ p["c"]
        _, P1, P2 = features(P, p["V"], p["e"], y1, y2, cc)
        ta1, ta2 = tp1 + P2 @ p["alpha"], tp2 - P1 @ p["alpha"]
        Dv, D1, D2 = dfeatures(P, p["Wp"], p["bp"], y1, y2, cc)
        wb, gw1, gw2 = Dv @ p["beta"], D1 @ p["beta"], D2 @ p["beta"]
        I1 = I1 + np.sum(ww * ((ta1 - aa * gu1) ** 2 + (ta2 - aa * gu2) ** 2) / aa)
        I2 = I2 + np.sum(ww * (fv * wb - aa * (gu1 * gw1 + gu2 * gw2)))
        I3 = I3 + np.sum(ww * aa * (gw1**2 + gw2**2))
    return dict(I1=float(I1), I2=float(I2), I3=float(I3), OSC2=0.0, E2=0.0, U2=0.0)


def main():
    cases = [(Example1, 10.0, 100, 600), (Example2, 10.0, 100, 600), (Example1, 1e-4, 100, 600),
             (Example1, 10.0, 400, 2000)]
    reps = 20
    for cls, ratio, M, K in cases:
        t0 = time.time()
        P = cls(*coeffs(ratio))
        W, b, V, e, Wp, bp = paper_params(M, K, K, seed=0)
        c = fit_u(P, W, b)
        net = build_certificate(P, W, b, c, V, e, Wp, bp)
        fine = P.eval_rule(64, 640)
        ref = summarize(P, integrals(P, net, fine))
        err, up0, lo0 = ref["err"], ref["eta_up"], ref["eta_lo"]
        print(f"{cls.__name__} a1/a2={ratio:g} M={M} K=L={K}: err={err:.10e} "
              f"gap_up={up0 / err - 1:.2e} gap_lo={1 - lo0 / err:.2e}", flush=True)
        rng = np.random.default_rng(12345)
        for n in (1000, 10000, 100000):
            bu = bl = 0
            dev = []
            for _ in range(reps):
                up, lo = bounds(P, integrals(P, net, disc_points_mc(P, n, rng), exact=False))
                bu += int(up < err)
                bl += int(lo > err)
                dev.append(abs(up / up0 - 1))
            print(f"  MC     n={n:7d}: eta+ below err {bu}/{reps}, eta- above err {bl}/{reps}, "
                  f"median |dev eta+|={np.median(dev):.1e}", flush=True)
        for m in (10, 13, 16):
            bu = bl = 0
            dev = []
            for rep in range(reps):
                up, lo = bounds(P, integrals(P, net, disc_points_sobol(P, m, 1000 + rep), exact=False))
                bu += int(up < err)
                bl += int(lo > err)
                dev.append(abs(up / up0 - 1))
            print(f"  Sobol  n={2 ** m:7d}: eta+ below err {bu}/{reps}, eta- above err {bl}/{reps}, "
                  f"median |dev eta+|={np.median(dev):.1e}", flush=True)
        up, lo = bounds(P, integrals_float32(P, net, fine))
        print(f"  float32 evaluation: eta+ rel. dev={up / up0 - 1:.2e} (gap {up0 / err - 1:.2e}), "
              f"eta- rel. dev={lo / lo0 - 1:.2e} (gap {1 - lo0 / err:.2e}), "
              f"wrong side: eta+ {int(up < err)}, eta- {int(lo > err)}", flush=True)
        net32 = {k: np.asarray(v, dtype=np.float32).astype(np.float64) for k, v in net.items()}
        r32 = summarize(P, integrals(P, net32, fine))
        print(f"  float32-stored parameters, float64 evaluation: over={r32['over']:.2e} "
              f"under={r32['under']:.2e} error changes by {r32['err'] / err - 1:.2e}", flush=True)
        print(f"  ({time.time() - t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
