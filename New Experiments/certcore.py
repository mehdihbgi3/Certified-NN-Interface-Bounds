import numpy as np
import scipy.linalg as sla

J01 = 2.404825557695773
CONTRASTS = [1e-4, 1e-3, 1e-2, 1e-1, 1e1, 1e2, 1e3, 1e4]
PANELS = ((1, 0.0, 1.0), (2, 0.0, 0.5), (2, 0.5, 1.0))


def coeffs(ratio):
    return (1.0, 1.0 / ratio) if ratio < 1 else (float(ratio), 1.0)


def gl_nodes(n, a, b):
    x, w = np.polynomial.legendre.leggauss(n)
    c, h = 0.5 * (a + b), 0.5 * (b - a)
    return c + h * x, h * w


def lstsq(A, rhs):
    return sla.lstsq(A, rhs, cond=1e-12, lapack_driver="gelsd")[0]


def modes():
    cm = [np.exp(-1j * (m - 1) / 2) for m in (1, 2, 3)]
    Am = [2.0 ** (1 - m) for m in (1, 2, 3)]
    return list(enumerate(zip(Am, cm), 1))


class Problem:
    bc = "dirichlet"
    has_exact = True

    def __init__(self, a1, a2):
        self.a1, self.a2 = float(a1), float(a2)

    def a_of(self, ch):
        return np.where(ch == 1, self.a1, self.a2)

    def rho(self, th):
        return self.rho_base(th) ** -0.5

    def lapG(self, x1, x2):
        return 0 * x1

    def chart_points(self, i, s, th):
        r_g = self.rho(th)
        if i == 1:
            r = s * r_g
            J = s * r_g**2
        else:
            r = r_g + s * (1 - r_g)
            J = r * (1 - r_g)
        return r * np.cos(th), r * np.sin(th), J

    def quad(self, panels, n, N):
        X1, X2, Wt, CH = [], [], [], []
        th = 2 * np.pi * np.arange(1, N + 1) / N
        for i, s0, s1 in panels:
            s, ws = gl_nodes(n, s0, s1)
            S, T = np.meshgrid(s, th, indexing="ij")
            WS = np.repeat(ws[:, None], N, axis=1) * (2 * np.pi / N)
            x1, x2, J = self.chart_points(i, S, T)
            X1.append(x1.ravel())
            X2.append(x2.ravel())
            Wt.append((WS * J).ravel())
            CH.append(np.full(S.size, i))
        return np.concatenate(X1), np.concatenate(X2), np.concatenate(Wt), np.concatenate(CH)

    def lsq_rule(self, k=1):
        return self.quad([(1, 0.0, 1.0), (2, 0.0, 1.0)], 36 * k, 144 * k)

    def eval_rule(self, n=48, N=480):
        return self.quad(list(PANELS), n, N)


class Ellipse:
    k1 = 1.0
    k2 = 1.0

    def phi(self, x1, x2):
        return self.k1 * x1**2 + self.k2 * x2**2 - 0.25

    def grad_phi(self, x1, x2):
        return 2 * self.k1 * x1, 2 * self.k2 * x2

    def lap_phi(self, x1, x2):
        return 2 * (self.k1 + self.k2) + 0 * x1

    def rho_base(self, th):
        return 2 * (self.k1 + self.k2) + 2 * (self.k1 - self.k2) * np.cos(2 * th)


class Clover:
    A = 4.0
    B = 1.6

    def phi(self, x1, x2):
        r2 = x1**2 + x2**2
        return self.A * r2**2 + self.B * (x1**4 - 6 * x1**2 * x2**2 + x2**4) - r2

    def grad_phi(self, x1, x2):
        r2 = x1**2 + x2**2
        g1 = 4 * self.A * r2 * x1 + self.B * (4 * x1**3 - 12 * x1 * x2**2) - 2 * x1
        g2 = 4 * self.A * r2 * x2 + self.B * (4 * x2**3 - 12 * x1**2 * x2) - 2 * x2
        return g1, g2

    def lap_phi(self, x1, x2):
        return 16 * self.A * (x1**2 + x2**2) - 4 + 0 * x1

    def rho_base(self, th):
        return self.A + self.B * np.cos(4 * th)


class Example1(Ellipse, Problem):
    def __init__(self, a1, a2):
        super().__init__(a1, a2)
        self.kap = (self.a2 - self.a1) / (self.a1 + self.a2)
        self.terms = modes()

    def f(self, x1, x2):
        return 8 * x1

    def tau_p(self, x1, x2):
        return -4 * x1**2, 0 * x1

    def G(self, x1, x2):
        z = x1 + 1j * x2
        val = -(1 + self.kap / 16) * x1 / self.a2
        for m, (A, c) in self.terms:
            val = val + A * (1 + 4.0**-m * self.kap) * np.real(c * z**m)
        return val

    def gradG(self, x1, x2):
        z = x1 + 1j * x2
        Fp = 0 * z
        for m, (A, c) in self.terms:
            Fp = Fp + A * (1 + 4.0**-m * self.kap) * c * m * z ** (m - 1)
        return -(1 + self.kap / 16) / self.a2 + np.real(Fp), -np.imag(Fp)

    def u_grad(self, x1, x2, ch):
        z = x1 + 1j * x2
        a1, a2, kap = self.a1, self.a2, self.kap
        r2 = x1**2 + x2**2
        g1 = 3 * x1**2 + x2**2
        g2 = 2 * x1 * x2
        if ch == 1:
            F = sum(A * c * z**m for m, (A, c) in self.terms)
            Fp = sum(A * c * m * z ** (m - 1) for m, (A, c) in self.terms)
            u = -x1 * r2 / a1 + kap * x1 / (4 * a1) + (1 + kap) * np.real(F)
            ux = -g1 / a1 + kap / (4 * a1) + (1 + kap) * np.real(Fp)
            uy = -g2 / a1 - (1 + kap) * np.imag(Fp)
        else:
            F = sum(A * (c * z**m + kap * 4.0**-m * np.conj(c) * z ** (-m)) for m, (A, c) in self.terms)
            Fp = sum(A * (c * m * z ** (m - 1) - kap * 4.0**-m * np.conj(c) * m * z ** (-m - 1))
                     for m, (A, c) in self.terms)
            F = F - kap / (16 * a2) / z
            Fp = Fp + kap / (16 * a2) / z**2
            u = -x1 * r2 / a2 + np.real(F)
            ux = -g1 / a2 + np.real(Fp)
            uy = -g2 / a2 - np.imag(Fp)
        return u, ux, uy


class Example2(Ellipse, Problem):
    k1 = 5 / 8
    k2 = 11 / 8

    def __init__(self, a1, a2):
        super().__init__(a1, a2)
        self.p, self.q = np.sqrt(2 / 5), np.sqrt(2 / 11)
        self.cf = np.sqrt(12 / 55)
        self.E = (1.0, 0.5)
        p, q = self.p, self.q
        self.A1 = self.a2 * (p + q) / (self.a1 * q + self.a2 * p)
        self.A2 = self.a2 * (p + q) / (self.a1 * p + self.a2 * q)
        E1, E2 = self.E
        self.lam = (E1 * p * (self.A1 - 1) + 1j * E2 * q * (self.A2 - 1)) / (p - q)

    def f(self, x1, x2):
        return 0 * x1

    def tau_p(self, x1, x2):
        return 0 * x1, 0 * x1

    def ghat(self, zeta):
        c2 = self.cf**2
        return c2 * zeta / (1 + np.sqrt(1 - c2 * zeta**2))

    def ghat_p(self, zeta):
        c2 = self.cf**2
        sq = np.sqrt(1 - c2 * zeta**2)
        return c2 / (1 + sq) + c2 * zeta * (c2 * zeta / sq) / (1 + sq) ** 2

    def G(self, x1, x2):
        z = x1 + 1j * x2
        E1, E2 = self.E
        return E1 * x1 + E2 * x2 + np.real(np.conj(self.lam) * self.ghat(z))

    def gradG(self, x1, x2):
        z = x1 + 1j * x2
        E1, E2 = self.E
        Fp = np.conj(self.lam) * self.ghat_p(z)
        return E1 + np.real(Fp), E2 - np.imag(Fp)

    def outer_potential(self, z):
        c2 = self.cf**2
        return self.lam * (z - z * np.sqrt(1 - c2 / z**2))

    def outer_potential_p(self, z):
        c2 = self.cf**2
        return self.lam * (1 - 1 / np.sqrt(1 - c2 / z**2))

    def u_grad(self, x1, x2, ch):
        E1, E2 = self.E
        if ch == 1:
            u = E1 * self.A1 * x1 + E2 * self.A2 * x2
            return u, E1 * self.A1 + 0 * x1, E2 * self.A2 + 0 * x1
        z = x1 + 1j * x2
        u = E1 * x1 + E2 * x2 + np.real(self.outer_potential(z))
        Wd = self.outer_potential_p(z)
        return u, E1 + np.real(Wd), E2 - np.imag(Wd)


class Example3(Ellipse, Problem):
    def __init__(self, a1, a2, degree=20):
        super().__init__(a1, a2)
        self.kap = (self.a2 - self.a1) / (self.a1 + self.a2)
        self.terms = modes()
        self.degree = degree
        x1, x2, w, ch = self.quad([(1, 0.0, 1.0), (2, 0.0, 1.0)], 40, 160)
        Vm = np.polynomial.legendre.legvander2d(x1, x2, [degree, degree])
        sw = np.sqrt(w)
        coef = sla.lstsq(sw[:, None] * Vm, sw * self.f(x1, x2), lapack_driver="gelsd")[0]
        self.src = coef.reshape(degree + 1, degree + 1)
        self.src_int = np.polynomial.legendre.legint(self.src, m=1, lbnd=0, axis=0)

    def v_grad(self, x1, x2):
        ex = np.exp(-2 * x1**2)
        co = np.cos(3 * x2)
        si = np.sin(3 * x2)
        ph = x1**2 + x2**2 - 0.25
        g = ex * co
        return ph * g, 2 * x1 * g - 4 * x1 * ph * ex * co, 2 * x2 * g - 3 * ph * ex * si

    def f(self, x1, x2):
        ex = np.exp(-2 * x1**2)
        co = np.cos(3 * x2)
        si = np.sin(3 * x2)
        ph = x1**2 + x2**2 - 0.25
        return -ex * (4 * co - 16 * x1**2 * co - 12 * x2 * si + ph * (16 * x1**2 - 13) * co)

    def f_h(self, x1, x2):
        return np.polynomial.legendre.legval2d(x1, x2, self.src)

    def tau_p(self, x1, x2):
        return -np.polynomial.legendre.legval2d(x1, x2, self.src_int), 0 * x1

    def lapG(self, x1, x2):
        return -self.f(x1, x2) / self.a2

    def harmonic(self, x1, x2, ch):
        z = x1 + 1j * x2
        kap = self.kap
        if ch == 1:
            F = sum(A * c * z**m for m, (A, c) in self.terms)
            Fp = sum(A * c * m * z ** (m - 1) for m, (A, c) in self.terms)
            return (1 + kap) * np.real(F), (1 + kap) * np.real(Fp), -(1 + kap) * np.imag(Fp)
        F = sum(A * (c * z**m + kap * 4.0**-m * np.conj(c) * z ** (-m)) for m, (A, c) in self.terms)
        Fp = sum(A * (c * m * z ** (m - 1) - kap * 4.0**-m * np.conj(c) * m * z ** (-m - 1))
                 for m, (A, c) in self.terms)
        return np.real(F), np.real(Fp), -np.imag(Fp)

    def u_grad(self, x1, x2, ch):
        v, v1, v2 = self.v_grad(x1, x2)
        h, h1, h2 = self.harmonic(x1, x2, ch)
        a = self.a1 if ch == 1 else self.a2
        return v / a + h, v1 / a + h1, v2 / a + h2

    def G(self, x1, x2):
        z = x1 + 1j * x2
        val = self.v_grad(x1, x2)[0] / self.a2
        for m, (A, c) in self.terms:
            val = val + A * (1 + 4.0**-m * self.kap) * np.real(c * z**m)
        return val

    def gradG(self, x1, x2):
        z = x1 + 1j * x2
        _, v1, v2 = self.v_grad(x1, x2)
        Fp = 0 * z
        for m, (A, c) in self.terms:
            Fp = Fp + A * (1 + 4.0**-m * self.kap) * c * m * z ** (m - 1)
        return v1 / self.a2 + np.real(Fp), v2 / self.a2 - np.imag(Fp)


class Example4(Clover, Problem):
    has_exact = False

    def __init__(self, a1, a2):
        super().__init__(a1, a2)
        self.terms = modes()

    def f(self, x1, x2):
        return 8 * x1

    def tau_p(self, x1, x2):
        return -4 * x1**2, 0 * x1

    def G(self, x1, x2):
        z = x1 + 1j * x2
        return sum(A * np.real(c * z**m) for m, (A, c) in self.terms)

    def gradG(self, x1, x2):
        z = x1 + 1j * x2
        Fp = sum(A * c * m * z ** (m - 1) for m, (A, c) in self.terms)
        return np.real(Fp), -np.imag(Fp)


class Example5(Example2):
    bc = "neumann"

    def G(self, x1, x2):
        return 0 * x1

    def gradG(self, x1, x2):
        return 0 * x1, 0 * x1

    def tau_p(self, x1, x2):
        z = x1 + 1j * x2
        E1, E2 = self.E
        Fp = np.conj(self.lam) * self.ghat_p(z)
        return self.a2 * (E1 - np.real(Fp)), self.a2 * (E2 + np.imag(Fp))


def features(P, Wm, bv, x1, x2, ch):
    s = np.where(ch == 1, -1.0, 1.0).astype(x1.dtype)
    ph = P.phi(x1, x2)
    gp1, gp2 = P.grad_phi(x1, x2)
    t = np.outer(x1, Wm[:, 0]) + np.outer(x2, Wm[:, 1]) + np.outer(s * ph, Wm[:, 2]) + bv
    T = np.tanh(t)
    with np.errstate(over="ignore"):
        S2 = 1.0 / np.cosh(t) ** 2
    dt1 = Wm[None, :, 0] + np.outer(s * gp1, Wm[:, 2])
    dt2 = Wm[None, :, 1] + np.outer(s * gp2, Wm[:, 2])
    return T, S2 * dt1, S2 * dt2


def dfeatures(P, Wm, bv, x1, x2, ch):
    T, T1, T2 = features(P, Wm, bv, x1, x2, ch)
    d = 1 - x1**2 - x2**2
    return d[:, None] * T, (-2 * x1)[:, None] * T + d[:, None] * T1, (-2 * x2)[:, None] * T + d[:, None] * T2


def basis(P, Wm, bv, x1, x2, ch, with_d):
    if with_d:
        return dfeatures(P, Wm, bv, x1, x2, ch)
    return features(P, Wm, bv, x1, x2, ch)


def u_flags(P):
    if P.bc == "dirichlet":
        return True, False, True
    return False, True, False


def paper_params(M, K, L, seed=0, scale=2.0):
    rng = np.random.default_rng(seed)
    W = rng.uniform(-scale, scale, (M, 3))
    b = rng.uniform(-scale, scale, M)
    V = rng.uniform(-scale, scale, (K, 3))
    e = rng.uniform(-scale, scale, K)
    Wp = rng.uniform(-scale, scale, (L, 3))
    bp = rng.uniform(-scale, scale, L)
    return W, b, V, e, Wp, bp


def fit_u(P, W, b, rule=None):
    x1, x2, w, ch = P.lsq_rule() if rule is None else rule
    a = P.a_of(ch)
    tp1, tp2 = P.tau_p(x1, x2)
    G1, G2 = P.gradG(x1, x2)
    _, B1, B2 = basis(P, W, b, x1, x2, ch, u_flags(P)[0])
    sw = np.sqrt(w * a)
    A = np.vstack([sw[:, None] * B1, sw[:, None] * B2])
    rhs = np.concatenate([sw * (tp1 / a - G1), sw * (tp2 / a - G2)])
    return lstsq(A, rhs)


def grad_u(P, W, b, c, x1, x2, ch):
    G1, G2 = P.gradG(x1, x2)
    _, B1, B2 = basis(P, W, b, x1, x2, ch, u_flags(P)[0])
    return G1 + B1 @ c, G2 + B2 @ c


def fit_flux(P, V, e, gu1, gu2, rule):
    x1, x2, w, ch = rule
    a = P.a_of(ch)
    tp1, tp2 = P.tau_p(x1, x2)
    _, P1, P2 = basis(P, V, e, x1, x2, ch, u_flags(P)[1])
    sw = np.sqrt(w / a)
    A = np.vstack([sw[:, None] * P2, sw[:, None] * (-P1)])
    rhs = np.concatenate([sw * (a * gu1 - tp1), sw * (a * gu2 - tp2)])
    return lstsq(A, rhs)


def flux(P, V, e, alpha, x1, x2, ch):
    tp1, tp2 = P.tau_p(x1, x2)
    _, P1, P2 = basis(P, V, e, x1, x2, ch, u_flags(P)[1])
    return tp1 + P2 @ alpha, tp2 - P1 @ alpha


def fit_test(P, Wp, bp, gu1, gu2, ta1, ta2, rule):
    x1, x2, w, ch = rule
    a = P.a_of(ch)
    _, D1, D2 = basis(P, Wp, bp, x1, x2, ch, u_flags(P)[2])
    sw = np.sqrt(w * a)
    A = np.vstack([sw[:, None] * D1, sw[:, None] * D2])
    rhs = np.concatenate([sw * (ta1 - a * gu1) / a, sw * (ta2 - a * gu2) / a])
    return lstsq(A, rhs)


def build_certificate(P, W, b, c, V, e, Wp, bp):
    rule = P.lsq_rule()
    x1, x2, w, ch = rule
    gu1, gu2 = grad_u(P, W, b, c, x1, x2, ch)
    alpha = fit_flux(P, V, e, gu1, gu2, rule)
    ta1, ta2 = flux(P, V, e, alpha, x1, x2, ch)
    beta = fit_test(P, Wp, bp, gu1, gu2, ta1, ta2, rule)
    return dict(W=W, b=b, c=c, V=V, e=e, alpha=alpha, Wp=Wp, bp=bp, beta=beta)


def exact_grad(P, x1, x2, ch):
    ux = np.empty_like(x1)
    uy = np.empty_like(x1)
    for i in (1, 2):
        m = ch == i
        if np.any(m):
            _, gx, gy = P.u_grad(x1[m], x2[m], i)
            ux[m] = gx
            uy[m] = gy
    return ux, uy


def integrals(P, net, rule, exact=True, chunk=6000):
    x1, x2, w, ch = rule
    dw = u_flags(P)[2]
    out = dict(I1=0.0, I2=0.0, I3=0.0, E2=0.0, U2=0.0, OSC2=0.0)
    for sl in np.array_split(np.arange(x1.size), max(1, x1.size // chunk)):
        y1, y2, ww, cc = x1[sl], x2[sl], w[sl], ch[sl]
        aa = P.a_of(cc)
        gu1, gu2 = grad_u(P, net["W"], net["b"], net["c"], y1, y2, cc)
        ta1, ta2 = flux(P, net["V"], net["e"], net["alpha"], y1, y2, cc)
        Dv, D1, D2 = basis(P, net["Wp"], net["bp"], y1, y2, cc, dw)
        wb, gw1, gw2 = Dv @ net["beta"], D1 @ net["beta"], D2 @ net["beta"]
        out["I1"] += np.sum(ww * ((ta1 - aa * gu1) ** 2 + (ta2 - aa * gu2) ** 2) / aa)
        if P.bc == "dirichlet":
            out["I2"] += np.sum(ww * (P.f(y1, y2) * wb - aa * (gu1 * gw1 + gu2 * gw2)))
        else:
            tp1, tp2 = P.tau_p(y1, y2)
            out["I2"] += np.sum(ww * ((tp1 - aa * gu1) * gw1 + (tp2 - aa * gu2) * gw2))
        out["I3"] += np.sum(ww * aa * (gw1**2 + gw2**2))
        if hasattr(P, "f_h"):
            out["OSC2"] += np.sum(ww * (P.f(y1, y2) - P.f_h(y1, y2)) ** 2)
        if exact and P.has_exact:
            ux, uy = exact_grad(P, y1, y2, cc)
            out["E2"] += np.sum(ww * aa * ((ux - gu1) ** 2 + (uy - gu2) ** 2))
            out["U2"] += np.sum(ww * aa * (ux**2 + uy**2))
    return {k: float(v) for k, v in out.items()}


def bounds(P, out):
    osc = np.sqrt(out["OSC2"]) / (J01 * np.sqrt(min(P.a1, P.a2)))
    up = np.sqrt(out["I1"]) + osc
    lo = out["I2"] / np.sqrt(out["I3"]) if out["I2"] > 0 and out["I3"] > 0 else 0.0
    return float(up), float(lo)


def summarize(P, out):
    up, lo = bounds(P, out)
    res = dict(eta_up=up, eta_lo=lo, osc=float(np.sqrt(out["OSC2"]) / (J01 * np.sqrt(min(P.a1, P.a2)))))
    if P.has_exact and out["E2"] > 0:
        err = float(np.sqrt(out["E2"]))
        res.update(err=err, rel=err / float(np.sqrt(out["U2"])), over=up / err - 1, under=1 - lo / err)
    return res


def save_net(path, P, net, **extra):
    np.savez(path, a1=P.a1, a2=P.a2, problem=type(P).__name__, bc=P.bc, **net, **extra)


def energy_distance(P, netA, netB, rule, chunk=6000):
    x1, x2, w, ch = rule
    tot = 0.0
    for sl in np.array_split(np.arange(x1.size), max(1, x1.size // chunk)):
        y1, y2, ww, cc = x1[sl], x2[sl], w[sl], ch[sl]
        aa = P.a_of(cc)
        g1, g2 = grad_u(P, netA["W"], netA["b"], netA["c"], y1, y2, cc)
        h1, h2 = grad_u(P, netB["W"], netB["b"], netB["c"], y1, y2, cc)
        tot += np.sum(ww * aa * ((g1 - h1) ** 2 + (g2 - h2) ** 2))
    return float(np.sqrt(tot))


def max_load(P, weights, x1, x2, chunk=4096):
    v = np.vstack([np.abs(np.imag(x1)).ravel(), np.abs(np.imag(x2)).ravel(),
                   np.abs(np.imag(P.phi(x1, x2))).ravel()])
    best = 0.0
    for Wm in weights:
        A = np.abs(Wm)
        for j in range(0, v.shape[1], chunk):
            best = max(best, float(np.max(A @ v[:, j:j + chunk])))
    return best


def strip_gamma(P, weights, beta0=1.25, panels=PANELS, ns=60, nt=256):
    th = np.linspace(0.0, 2 * np.pi, nt, endpoint=False)
    out = []
    for i, s0, s1 in panels:
        S, T = np.meshgrid(np.linspace(s0, s1, ns), th, indexing="ij")

        def admissible(g):
            Tc = T + 1j * g
            if np.min(np.real(P.rho_base(Tc))) <= 0:
                return False
            x1, x2, _ = P.chart_points(i, S, Tc)
            return max_load(P, weights, x1, x2) <= beta0

        lo, hi = 0.0, 2.0
        for _ in range(40):
            mid = 0.5 * (lo + hi)
            if admissible(mid):
                lo = mid
            else:
                hi = mid
        out.append(lo)
    return out


def bernstein_rho(P, weights, beta0=1.25, panels=PANELS, nb=128, nt=256):
    th = np.linspace(0.0, 2 * np.pi, nt, endpoint=False)
    t = np.linspace(0.0, 2 * np.pi, nb, endpoint=False)
    out = []
    for i, s0, s1 in panels:
        c, h = 0.5 * (s0 + s1), 0.5 * (s1 - s0)

        def admissible(r):
            sb = c + h * 0.5 * (r * np.exp(1j * t) + np.exp(-1j * t) / r)
            S, T = np.meshgrid(sb, th, indexing="ij")
            x1, x2, _ = P.chart_points(i, S, T)
            return max_load(P, weights, x1, x2) <= beta0

        lo, hi = 1.0, 20.0
        for _ in range(40):
            mid = 0.5 * (lo + hi)
            if admissible(mid):
                lo = mid
            else:
                hi = mid
        out.append(lo)
    return out
