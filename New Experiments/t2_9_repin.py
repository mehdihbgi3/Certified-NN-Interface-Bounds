import sys
import time
import numpy as np
from certcore import (Example1, Example2, CONTRASTS, J01, coeffs, paper_params, fit_u, grad_u, features,
                      build_certificate, integrals, summarize, lstsq)


def repin_fit(P, W, b, c, Vy, ey, iters=5):
    x1, x2, w, ch = P.lsq_rule()
    a = P.a_of(ch)
    gu1, gu2 = grad_u(P, W, b, c, x1, x2, ch)
    T, T1, T2 = features(P, Vy, ey, x1, x2, ch)
    Z = np.zeros_like(T)
    cf = 1.0 / (J01 * np.sqrt(min(P.a1, P.a2)))
    fv = P.f(x1, x2)
    K = Vy.shape[0]
    beta = 1.0
    gam = None
    for _ in range(iters):
        s1 = np.sqrt((1 + beta) * w / a)
        s2 = np.sqrt((1 + 1 / beta) * w) * cf
        A = np.vstack([np.hstack([s1[:, None] * T, Z]),
                       np.hstack([Z, s1[:, None] * T]),
                       np.hstack([s2[:, None] * T1, s2[:, None] * T2])])
        rhs = np.concatenate([s1 * a * gu1, s1 * a * gu2, -s2 * fv])
        gam = lstsq(A, rhs)
        y1, y2 = T @ gam[:K], T @ gam[K:]
        dv = T1 @ gam[:K] + T2 @ gam[K:]
        fl = np.sqrt(np.sum(w * ((y1 - a * gu1) ** 2 + (y2 - a * gu2) ** 2) / a))
        di = np.sqrt(np.sum(w * (dv + fv) ** 2))
        beta = max(cf * di / max(fl, 1e-300), 1e-8)
    return gam


def majorant_eval(P, W, b, c, Vy, ey, gam, rule, chunk=6000):
    x1, x2, w, ch = rule
    K = Vy.shape[0]
    fl2 = di2 = 0.0
    for sl in np.array_split(np.arange(x1.size), max(1, x1.size // chunk)):
        y1, y2, ww, cc = x1[sl], x2[sl], w[sl], ch[sl]
        aa = P.a_of(cc)
        gu1, gu2 = grad_u(P, W, b, c, y1, y2, cc)
        T, T1, T2 = features(P, Vy, ey, y1, y2, cc)
        f1, f2 = T @ gam[:K], T @ gam[K:]
        dv = T1 @ gam[:K] + T2 @ gam[K:]
        fl2 += np.sum(ww * ((f1 - aa * gu1) ** 2 + (f2 - aa * gu2) ** 2) / aa)
        di2 += np.sum(ww * (dv + P.f(y1, y2)) ** 2)
    cf = 1.0 / (J01 * np.sqrt(min(P.a1, P.a2)))
    return np.sqrt(fl2) + cf * np.sqrt(di2), np.sqrt(fl2), cf * np.sqrt(di2)


def main():
    sizes = [int(s) for s in sys.argv[1:]] or [300]
    head = ["problem", "ratio", "err", "curl_over"]
    for k in sizes:
        head += [f"repin{k}_over", f"repin{k}_fluxpart/err", f"repin{k}_divpart/err"]
    print(" ".join(head), flush=True)
    for cls in (Example1, Example2):
        for ratio in CONTRASTS:
            t0 = time.time()
            P = cls(*coeffs(ratio))
            W, b, V, e, Wp, bp = paper_params(100, 600, 600, seed=0)
            c = fit_u(P, W, b)
            net = build_certificate(P, W, b, c, V, e, Wp, bp)
            rule = P.eval_rule()
            res = summarize(P, integrals(P, net, rule))
            row = [cls.__name__, f"{ratio:g}", f"{res['err']:.6e}", f"{res['over']:.2e}"]
            for k in sizes:
                gam = repin_fit(P, W, b, c, V[:k], e[:k])
                tot, fl, di = majorant_eval(P, W, b, c, V[:k], e[:k], gam, rule)
                row += [f"{tot / res['err'] - 1:.2e}", f"{fl / res['err']:.4f}", f"{di / res['err']:.4f}"]
            print(" ".join(row) + f" ({time.time() - t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
