import time
from certcore import Example1, Example2, coeffs, paper_params, fit_u, build_certificate, integrals, summarize


def main():
    expected = {"Example1": (0.03920894458, 0.03920896927, 0.03920892517),
                "Example2": (0.05299543426, 0.05299990252, 0.05299150692)}
    for cls in (Example1, Example2):
        t0 = time.time()
        P = cls(*coeffs(10.0))
        W, b, V, e, Wp, bp = paper_params(100, 600, 600, seed=0)
        c = fit_u(P, W, b)
        net = build_certificate(P, W, b, c, V, e, Wp, bp)
        res = summarize(P, integrals(P, net, P.eval_rule()))
        x = expected[cls.__name__]
        print(f"{cls.__name__} a1/a2=10 obtained: err={res['err']:.11f} eta+={res['eta_up']:.11f} "
              f"eta-={res['eta_lo']:.11f} ({time.time() - t0:.0f}s)")
        print(f"{cls.__name__} a1/a2=10 expected: err={x[0]:.11f} eta+={x[1]:.11f} eta-={x[2]:.11f}",
              flush=True)


if __name__ == "__main__":
    main()
