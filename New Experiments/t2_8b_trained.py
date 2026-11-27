import os
import sys
import time
import numpy as np
import torch
from certcore import (Example1, Example2, coeffs, paper_params, fit_u, build_certificate, integrals,
                      summarize, strip_gamma, bernstein_rho, save_net)

torch.set_default_dtype(torch.float64)


def to_tensors(P, x1, x2, ch, side=None):
    s = np.where(ch == 1, -1.0, 1.0) if side is None else np.full(x1.shape, float(side))
    g1, g2 = P.grad_phi(x1, x2)
    G1, G2 = P.gradG(x1, x2)
    tp1, tp2 = P.tau_p(x1, x2)
    arrays = dict(x1=x1, x2=x2, sph=s * P.phi(x1, x2), sg1=s * g1, sg2=s * g2,
                  slap=s * P.lap_phi(x1, x2), d=1 - x1**2 - x2**2, dd1=-2 * x1, dd2=-2 * x2,
                  G1=G1, G2=G2, lapG=P.lapG(x1, x2), tp1=tp1, tp2=tp2, f=P.f(x1, x2), a=P.a_of(ch))
    return {k: torch.tensor(np.broadcast_to(np.asarray(v, dtype=np.float64), x1.shape).copy())
            for k, v in arrays.items()}


def interface_tensors(P, n=400):
    th = 2 * np.pi * np.arange(n) / n
    r = P.rho(th)
    x1, x2 = r * np.cos(th), r * np.sin(th)
    g1, g2 = P.grad_phi(x1, x2)
    nn = np.hypot(g1, g2)
    D1 = to_tensors(P, x1, x2, np.ones(n, dtype=int), side=-1.0)
    D2 = to_tensors(P, x1, x2, np.full(n, 2), side=1.0)
    return D1, D2, torch.tensor(g1 / nn), torch.tensor(g2 / nn)


def net_terms(W, b, c, D):
    t = (D["x1"][:, None] * W[None, :, 0] + D["x2"][:, None] * W[None, :, 1]
         + D["sph"][:, None] * W[None, :, 2] + b[None, :])
    T = torch.tanh(t)
    S2 = 1 - T**2
    dt1 = W[None, :, 0] + D["sg1"][:, None] * W[None, :, 2]
    dt2 = W[None, :, 1] + D["sg2"][:, None] * W[None, :, 2]
    N = T @ c
    N1 = (S2 * dt1) @ c
    N2 = (S2 * dt2) @ c
    g1 = D["G1"] + D["dd1"] * N + D["d"] * N1
    g2 = D["G2"] + D["dd2"] * N + D["d"] * N2
    return T, S2, dt1, dt2, N, N1, N2, g1, g2


def lap_u(W, c, D, terms):
    T, S2, dt1, dt2, N, N1, N2, _, _ = terms
    lapt = D["slap"][:, None] * W[None, :, 2]
    LN = (S2 * (lapt - 2 * T * (dt1**2 + dt2**2))) @ c
    return D["lapG"] - 4 * N + 2 * (D["dd1"] * N1 + D["dd2"] * N2) + D["d"] * LN


def ritz_loss(W, b, c, D, w):
    terms = net_terms(W, b, c, D)
    a = D["a"]
    return torch.sum(w * a * ((terms[7] - D["tp1"] / a) ** 2 + (terms[8] - D["tp2"] / a) ** 2))


def pinn_loss(W, b, c, D, w, D1g, D2g, n1, n2, a1, a2, wg):
    terms = net_terms(W, b, c, D)
    R = D["f"] + D["a"] * lap_u(W, c, D, terms)
    t1 = net_terms(W, b, c, D1g)
    t2 = net_terms(W, b, c, D2g)
    RG = a1 * (t1[7] * n1 + t1[8] * n2) - a2 * (t2[7] * n1 + t2[8] * n2)
    return torch.sum(w * R**2 / D["a"]) + wg * torch.sum(RG**2)


def train(P, loss_name, W0, b0, c0, adam_steps=4000, lbfgs_iters=500, lr=1e-3):
    x1, x2, w, ch = P.lsq_rule()
    D = to_tensors(P, x1, x2, ch)
    wt = torch.tensor(w)
    W = torch.tensor(W0, requires_grad=True)
    b = torch.tensor(b0, requires_grad=True)
    c = torch.tensor(c0, requires_grad=True)
    if loss_name == "ritz":
        def objective():
            return ritz_loss(W, b, c, D, wt)
    else:
        D1g, D2g, n1, n2 = interface_tensors(P)
        wg = 16.0 / max(P.a1, P.a2)

        def objective():
            return pinn_loss(W, b, c, D, wt, D1g, D2g, n1, n2, P.a1, P.a2, wg)
    adam = torch.optim.Adam([W, b, c], lr=lr)
    for k in range(adam_steps):
        adam.zero_grad()
        loss = objective()
        loss.backward()
        adam.step()
        if k % 500 == 0:
            print(f"  adam step {k}: loss={loss.item():.6e} max|W|={W.abs().max().item():.3f}", flush=True)
    lbfgs = torch.optim.LBFGS([W, b, c], lr=1.0, max_iter=lbfgs_iters, history_size=50,
                              line_search_fn="strong_wolfe", tolerance_grad=1e-14, tolerance_change=1e-16)

    def closure():
        lbfgs.zero_grad()
        value = objective()
        value.backward()
        return value

    lbfgs.step(closure)
    with torch.no_grad():
        loss = objective()
    print(f"  after L-BFGS: loss={loss.item():.6e} max|W|={W.abs().max().item():.3f}", flush=True)
    return W.detach().numpy().copy(), b.detach().numpy().copy(), c.detach().numpy().copy()


def main():
    losses = sys.argv[1:] or ["ritz", "pinn"]
    os.makedirs("params", exist_ok=True)
    cases = [(Example1, 10.0), (Example2, 10.0), (Example1, 1e-2)]
    for cls, ratio in cases:
        P = cls(*coeffs(ratio))
        W0, b0, V, e, Wp, bp = paper_params(100, 600, 600, seed=0)
        c0 = fit_u(P, W0, b0)
        variants = [("lsq", W0, b0, c0)]
        for name in losses:
            t0 = time.time()
            print(f"{cls.__name__} a1/a2={ratio:g}: training with the {name} loss", flush=True)
            W, b, c = train(P, name, W0, b0, c0)
            print(f"  training took {time.time() - t0:.0f}s", flush=True)
            variants.append((name, W, b, c))
        for name, W, b, c in variants:
            t0 = time.time()
            net = build_certificate(P, W, b, c, V, e, Wp, bp)
            k = min(6.0, max(1.0, np.abs(W).max() / 2.0))
            res = summarize(P, integrals(P, net, P.eval_rule(int(48 * k), int(480 * k))))
            g = min(strip_gamma(P, [W, V, Wp]))
            r = min(bernstein_rho(P, [W, V, Wp]))
            save_net(os.path.join("params", f"trained_{cls.__name__}_{ratio:g}_{name}.npz"), P, net)
            print(f"Result {cls.__name__} {ratio:g} {name}: rel_err={100 * res['rel']:.3f}% "
                  f"over={res['over']:.2e} under={res['under']:.2e} max|W|={np.abs(W).max():.2f} "
                  f"max|b|={np.abs(b).max():.2f} |c|_1={np.abs(c).sum():.2e} "
                  f"|alpha|_1={np.abs(net['alpha']).sum():.2e} gamma_proxy={g:.4f} rho_proxy={r:.4f} "
                  f"({time.time() - t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
