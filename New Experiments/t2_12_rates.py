import time
import numpy as np
from certcore import (Example2, coeffs, paper_params, fit_u, grad_u, fit_flux, flux, fit_test, basis,
                      exact_grad, u_flags)


def delta_psi(P, V, e, rule_fit, rule_eval, chunk=6000):
    x1, x2, w, ch = rule_fit
    ux, uy = exact_grad(P, x1, x2, ch)
    alpha = fit_flux(P, V, e, ux, uy, rule_fit)
    x1, x2, w, ch = rule_eval
    num = den = 0.0
    for sl in np.array_split(np.arange(x1.size), max(1, x1.size // chunk)):
        y1, y2, ww, cc = x1[sl], x2[sl], w[sl], ch[sl]
        aa = P.a_of(cc)
        vx, vy = exact_grad(P, y1, y2, cc)
        ta1, ta2 = flux(P, V, e, alpha, y1, y2, cc)
        tp1, tp2 = P.tau_p(y1, y2)
        num += np.sum(ww * ((ta1 - aa * vx) ** 2 + (ta2 - aa * vy) ** 2) / aa)
        den += np.sum(ww * ((tp1 - aa * vx) ** 2 + (tp2 - aa * vy) ** 2) / aa)
    return float(np.sqrt(num)), float(np.sqrt(num / den))


def delta_w(P, W, b, c, Wp, bp, rule_fit, rule_eval, chunk=6000):
    x1, x2, w, ch = rule_fit
    a = P.a_of(ch)
    gu1, gu2 = grad_u(P, W, b, c, x1, x2, ch)
    ux, uy = exact_grad(P, x1, x2, ch)
    beta = fit_test(P, Wp, bp, gu1, gu2, a * ux, a * uy, rule_fit)
    dw = u_flags(P)[2]
    x1, x2, w, ch = rule_eval
    num = den = 0.0
    for sl in np.array_split(np.arange(x1.size), max(1, x1.size // chunk)):
        y1, y2, ww, cc = x1[sl], x2[sl], w[sl], ch[sl]
        aa = P.a_of(cc)
        g1, g2 = grad_u(P, W, b, c, y1, y2, cc)
        vx, vy = exact_grad(P, y1, y2, cc)
        _, D1, D2 = basis(P, Wp, bp, y1, y2, cc, dw)
        e1, e2 = vx - g1, vy - g2
        num += np.sum(ww * aa * ((D1 @ beta - e1) ** 2 + (D2 @ beta - e2) ** 2))
        den += np.sum(ww * aa * (e1**2 + e2**2))
    return float(np.sqrt(num)), float(np.sqrt(num / den))


def main():
    Ks = [25, 50, 100, 200, 400, 800, 1600]
    ratios = [1e-2, 10.0, 1e2]
    rng = np.random.default_rng(1)
    pool_V, pool_e = rng.uniform(-2, 2, (max(Ks), 3)), rng.uniform(-2, 2, max(Ks))
    for ratio in ratios:
        P = Example2(*coeffs(ratio))
        rule_fit, rule_eval = P.lsq_rule(), P.eval_rule()
        W, b, _, _, _, _ = paper_params(100, 600, 600, seed=0)
        c = fit_u(P, W, b)
        print(f"Example2 a1/a2={ratio:g}")
        print("  K dPsi_feat rel rate dPsi_nofeat rel rate dW_feat rel rate dW_nofeat rel rate", flush=True)
        prev = None
        for K in Ks:
            t0 = time.time()
            V, e = pool_V[:K], pool_e[:K]
            V0 = V.copy()
            V0[:, 2] = 0.0
            vals = [delta_psi(P, V, e, rule_fit, rule_eval), delta_psi(P, V0, e, rule_fit, rule_eval),
                    delta_w(P, W, b, c, V, e, rule_fit, rule_eval), delta_w(P, W, b, c, V0, e, rule_fit, rule_eval)]
            row = [f"{K}"]
            for j, (absval, rel) in enumerate(vals):
                rate = np.log2(prev[j] / absval) if prev is not None else float("nan")
                row += [f"{absval:.3e}", f"{rel:.2e}", f"{rate:.2f}"]
            prev = [v[0] for v in vals]
            print("  " + " ".join(row) + f" ({time.time() - t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
