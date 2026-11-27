import os
import time
import numpy as np
from certcore import (Example2, Example3, Example4, Example5, CONTRASTS, coeffs, paper_params, fit_u,
                      build_certificate, integrals, summarize, save_net, energy_distance)


def run(P, M, K, L, seed, rule=None):
    W, b, V, e, Wp, bp = paper_params(M, K, L, seed=seed)
    c = fit_u(P, W, b)
    net = build_certificate(P, W, b, c, V, e, Wp, bp)
    res = summarize(P, integrals(P, net, P.eval_rule() if rule is None else rule))
    return net, res


def checks():
    rng = np.random.default_rng(7)
    P = Example3(*coeffs(10.0))
    x1, x2 = rng.uniform(-0.6, 0.6, 200), rng.uniform(-0.6, 0.6, 200)
    h = 1e-4

    def v(p, q):
        return P.v_grad(p, q)[0]

    lap = (v(x1 + h, x2) + v(x1 - h, x2) + v(x1, x2 + h) + v(x1, x2 - h) - 4 * v(x1, x2)) / h**2
    fx = P.f(x1, x2)
    print(f"check Example3: max|FD Laplacian of v + f| / max|f| = {np.max(np.abs(lap + fx)) / np.max(np.abs(fx)):.1e}")
    th = np.linspace(0, 2 * np.pi, 361)[:-1]
    for ratio in (10.0, 1e-2):
        Q = Example3(*coeffs(ratio))
        r = Q.rho(th)
        y1, y2 = r * np.cos(th), r * np.sin(th)
        u1, p1, q1 = Q.u_grad(y1, y2, 1)
        u2, p2, q2 = Q.u_grad(y1, y2, 2)
        g1, g2 = Q.grad_phi(y1, y2)
        nn = np.hypot(g1, g2)
        jump = np.max(np.abs(u2 - u1))
        fj = np.max(np.abs(Q.a2 * (p2 * g1 + q2 * g2) / nn - Q.a1 * (p1 * g1 + q1 * g2) / nn))
        ub, _, _ = Q.u_grad(np.cos(th), np.sin(th), 2)
        bcerr = np.max(np.abs(ub - Q.G(np.cos(th), np.sin(th))))
        print(f"check Example3 a1/a2={ratio:g}: [u]={jump:.1e} [a du/dn]={fj:.1e} max|u-G| on boundary={bcerr:.1e}")
    Q = Example5(*coeffs(10.0))
    b1, b2 = np.cos(th), np.sin(th)
    t1, t2 = Q.tau_p(b1, b2)
    _, ux, uy = Q.u_grad(b1, b2, 2)
    mism = np.max(np.abs(t1 * b1 + t2 * b2 - Q.a2 * (ux * b1 + uy * b2)))
    print(f"check Example5: max|tau_p.n - a2 du/dn| on boundary = {mism:.1e}", flush=True)


def part_a():
    print("A: general f through an oscillation term (Example3, exact solution known)")
    print("ratio degree rel_osc osc/err rel_err% over under", flush=True)
    for ratio in (1e-2, 10.0, 1e2):
        for degree in (8, 12, 16, 20, 24):
            P = Example3(*coeffs(ratio), degree=degree)
            rule = P.eval_rule()
            x1, x2, w, ch = rule
            fx = P.f(x1, x2)
            relosc = np.sqrt(np.sum(w * (fx - P.f_h(x1, x2)) ** 2)) / np.sqrt(np.sum(w * fx**2))
            net, res = run(P, 100, 600, 600, 0, rule)
            save_net(os.path.join("params", f"ex3_{ratio:g}_p{degree}.npz"), P, net, src=P.src, src_int=P.src_int)
            print(f"{ratio:g} {degree} {relosc:.1e} {res['osc'] / res['err']:.1e} {100 * res['rel']:.3f} "
                  f"{res['over']:.2e} {res['under']:.2e}", flush=True)


def part_b():
    print("B: non-convex four-lobed interface without exact solution (Example4)")
    for ratio in (1e-2, 10.0):
        P = Example4(*coeffs(ratio))
        rule = P.eval_rule()
        t0 = time.time()
        ref, rres = run(P, 400, 1600, 1600, 1, rule)
        rw = rres["eta_up"] / max(rres["eta_lo"], 1e-300) - 1
        print(f"ratio {ratio:g}: reference M=400 K=L=1600: eta-={rres['eta_lo']:.10e} "
              f"eta+={rres['eta_up']:.10e} width={rw:.2e} ({time.time() - t0:.0f}s)", flush=True)
        save_net(os.path.join("params", f"ex4_{ratio:g}_reference.npz"), P, ref)
        print("  M cert_lo cert_hi ref_lo ref_hi width consistent", flush=True)
        for M in (25, 50, 100, 200):
            K = max(600, 4 * M)
            net, res = run(P, M, K, K, 0, rule)
            D = energy_distance(P, net, ref, rule)
            lo_ref, hi_ref = D - rres["eta_up"], D + rres["eta_up"]
            ok = max(res["eta_lo"], lo_ref) <= min(res["eta_up"], hi_ref)
            wd = res["eta_up"] / max(res["eta_lo"], 1e-300) - 1
            save_net(os.path.join("params", f"ex4_{ratio:g}_M{M}.npz"), P, net)
            print(f"  {M} {res['eta_lo']:.8e} {res['eta_up']:.8e} {lo_ref:.8e} {hi_ref:.8e} {wd:.2e} {ok}",
                  flush=True)


def part_c():
    print("C: Neumann problem (Example5) next to the Dirichlet problem (Example2)")
    print("ratio dirichlet_rel% dirichlet_over dirichlet_under neumann_rel% neumann_over neumann_under",
          flush=True)
    for ratio in CONTRASTS:
        _, rd = run(Example2(*coeffs(ratio)), 100, 600, 600, 0)
        P = Example5(*coeffs(ratio))
        net, rn = run(P, 100, 600, 600, 0)
        save_net(os.path.join("params", f"ex5_{ratio:g}.npz"), P, net)
        print(f"{ratio:g} {100 * rd['rel']:.3f} {rd['over']:.2e} {rd['under']:.2e} "
              f"{100 * rn['rel']:.3f} {rn['over']:.2e} {rn['under']:.2e}", flush=True)


def main():
    os.makedirs("params", exist_ok=True)
    checks()
    part_a()
    part_b()
    part_c()


if __name__ == "__main__":
    main()
