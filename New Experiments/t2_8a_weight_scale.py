import os
import time
import numpy as np
from certcore import (Example1, Example2, coeffs, paper_params, fit_u, build_certificate, integrals,
                      summarize, strip_gamma, bernstein_rho, save_net)


def main():
    os.makedirs("params", exist_ok=True)
    scales = [1, 2, 4, 8]
    cases = [(Example1, 10.0), (Example2, 10.0), (Example1, 1e-2)]
    print("problem ratio scale max|W| rel_err% over under gamma_proxy rho_proxy N_factor n_factor seconds",
          flush=True)
    for cls, ratio in cases:
        P = cls(*coeffs(ratio))
        W0, b0, V, e, Wp, bp = paper_params(100, 600, 600, seed=0)
        ref = None
        for s in scales:
            t0 = time.time()
            k = max(1, s // 2)
            W, b = s * W0, s * b0
            c = fit_u(P, W, b, rule=P.lsq_rule(k))
            net = build_certificate(P, W, b, c, V, e, Wp, bp)
            res = summarize(P, integrals(P, net, P.eval_rule(48 * k, 480 * k)))
            g = max(min(strip_gamma(P, [W, V, Wp])), 1e-12)
            r = max(min(bernstein_rho(P, [W, V, Wp])), 1.0 + 1e-12)
            if ref is None:
                ref = (g, r)
            save_net(os.path.join("params", f"scale_{cls.__name__}_{ratio:g}_s{s}.npz"), P, net)
            print(f"{cls.__name__} {ratio:g} {s} {np.abs(W).max():.2f} {100 * res['rel']:.3f} "
                  f"{res['over']:.2e} {res['under']:.2e} {g:.4f} {r:.4f} {ref[0] / g:.2f} "
                  f"{np.log(ref[1]) / np.log(r):.2f} {time.time() - t0:.0f}", flush=True)


if __name__ == "__main__":
    main()
