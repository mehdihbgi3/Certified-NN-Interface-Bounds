import numpy as np
try:
    from flint import arb, acb, fmpq
except ImportError as exc:
    raise ImportError("this code needs the package python-flint, not the PyPI package flint; run: python -m pip uninstall -y flint && python -m pip install python-flint") from exc


def is_ball(z):
    return isinstance(z, (arb, acb))


def g_rsqrt(z):
    return z.rsqrt() if is_ball(z) else 1.0 / np.sqrt(z)


def g_cos(z):
    return z.cos() if is_ball(z) else np.cos(z)


def g_sin(z):
    return z.sin() if is_ball(z) else np.sin(z)


class Pt:
    def __init__(self, x, y, r2=None, zp=None, zm=None, aux=None):
        self.x = x
        self.y = y
        self.aux = aux
        self.r2 = x * x + y * y if r2 is None else r2
        if zp is None:
            zp = acb(x, y) if isinstance(x, arb) else x + 1j * y
        self.zp = zp
        self.zm = zm


class Domain:
    k0 = 0.25
    radius = 1.0
    lap_dist = -4.0

    def dist(self, x, y):
        return self.radius * self.radius - x * x - y * y

    def ddist(self, x, y):
        return -2.0 * x, -2.0 * y


class Geometry(Domain):
    def __init__(self, k1=1.0, k2=1.0):
        self.k1 = float(k1)
        self.k2 = float(k2)
        self.circular = self.k1 == self.k2
        self.key = ("conic", self.k1, self.k2)

    def shape(self, c2):
        if self.circular:
            return 4.0 * self.k1
        return 2.0 * (self.k1 + self.k2) + 2.0 * (self.k1 - self.k2) * c2

    def rho(self, c2):
        sh = self.shape(c2)
        if self.circular:
            return 1.0 / np.sqrt(sh)
        return g_rsqrt(sh)

    def angles(self, th):
        return g_cos(th), g_sin(th), g_cos(2 * th)

    def grid(self, n):
        table = []
        for j in range(n):
            sn, cs = arb.sin_cos_pi_fmpq(fmpq(2 * j, n))
            c2 = arb.sin_cos_pi_fmpq(fmpq(4 * j, n))[1]
            table.append((cs, sn, c2))
        return table

    def admissible(self, ang):
        if self.circular:
            return True
        return bool(acb(self.shape(ang[2])).real > 0)

    def chart(self, region, s, ang):
        ct, st, c2 = ang
        sh = self.shape(c2)
        rho = self.rho(c2)
        if region == 0:
            r = s * rho
            jac = s * rho * rho
            ph = self.k0 * (s * s - 1.0)
        else:
            r = rho + s * (self.radius - rho)
            jac = r * (self.radius - rho)
            q = r * sh * rho
            ph = self.k0 * (q * q - 1.0)
        x, y = r * ct, r * st
        px, py = self.dphi(x, y)
        return x, y, jac, r, ph, px, py

    def phi(self, x, y):
        return self.k1 * x * x + self.k2 * y * y - self.k0

    def dphi(self, x, y):
        return 2.0 * self.k1 * x, 2.0 * self.k2 * y

    def lap_phi(self, ang):
        return 2.0 * (self.k1 + self.k2) + 0.0 * ang[0]

    def curve(self, ang):
        ct, st, c2 = ang
        den = self.k1 * ct * ct + self.k2 * st * st
        rho = self.rho(c2) * np.ones_like(ct)
        return rho, -0.5 / np.sqrt(den) * (self.k2 - self.k1) * st * ct / den


class StarGeometry(Domain):
    def __init__(self, r0, eps, m):
        self.r0 = float(r0)
        self.eps = float(eps)
        self.m = int(m)
        self.circular = False
        self.key = ("star", self.r0, self.eps, self.m)

    def angles(self, th):
        return g_cos(th), g_sin(th), g_cos(self.m * th), g_sin(self.m * th)

    def grid(self, n):
        table = []
        for j in range(n):
            sn, cs = arb.sin_cos_pi_fmpq(fmpq(2 * j, n))
            sm, cm = arb.sin_cos_pi_fmpq(fmpq(2 * j * self.m, n))
            table.append((cs, sn, cm, sm))
        return table

    def admissible(self, ang):
        return bool(acb(1.0 + self.eps * ang[2]).real > 0)

    def profile(self, ang):
        core = 1.0 + self.eps * ang[2]
        return self.r0 * core, -(self.eps * self.m) * ang[3] / core

    def chart(self, region, s, ang):
        ct, st = ang[0], ang[1]
        rho, ratio = self.profile(ang)
        if region == 0:
            r = s * rho
            jac = s * rho * rho
            q = s
        else:
            r = rho + s * (self.radius - rho)
            jac = r * (self.radius - rho)
            q = r / rho
        ph = self.k0 * (q * q - 1.0)
        g = 2.0 * self.k0 * q / rho
        return r * ct, r * st, jac, r, ph, g * (ct + ratio * st), g * (st - ratio * ct)

    def phi(self, x, y):
        th = np.arctan2(y, x)
        rho = self.r0 * (1.0 + self.eps * np.cos(self.m * th))
        return self.k0 * ((x * x + y * y) / (rho * rho) - 1.0)

    def lap_phi(self, ang):
        rho, ratio = self.profile(ang)
        d1 = ratio * rho
        d2 = -self.r0 * self.eps * self.m * self.m * ang[2]
        return self.k0 * (4.0 / rho ** 2 + 6.0 * d1 * d1 / rho ** 4 - 2.0 * d2 / rho ** 3)

    def curve(self, ang):
        rho, ratio = self.profile(ang)
        return rho, ratio * rho


class Cloud:
    def __init__(self, geom, region, ns, nt, shift=0.5):
        xi, wi = np.polynomial.legendre.leggauss(ns)
        s = 0.5 * (xi + 1.0)
        ws = 0.5 * wi
        th = 2.0 * np.pi * (np.arange(nt) + shift) / nt
        sg, tg = np.meshgrid(s, th, indexing="ij")
        ang = geom.angles(tg)
        x, y, jac, r, ph, px, py = geom.chart(region, sg, ang)
        one = np.ones_like(x)
        self.region = region
        self.sign = -1.0 if region == 0 else 1.0
        self.x = x.ravel()
        self.y = y.ravel()
        flat = [(v * one).ravel() for v in (ph, px, py)]
        self.pt = Pt(self.x, self.y, aux=(flat[0], flat[1], flat[2], [(v * one).ravel() for v in ang]))
        self.w = (ws[:, None] * jac * (2.0 * np.pi / nt)).ravel()
        self.sphi = self.sign * flat[0]
        self.sphix = self.sign * flat[1]
        self.sphiy = self.sign * flat[2]
        self.slap = self.sign * (geom.lap_phi(ang) * one).ravel()
        self.d = geom.dist(self.x, self.y)
        self.dx, self.dy = geom.ddist(self.x, self.y)


class InterfaceCloud:
    def __init__(self, geom, nt):
        th = 2.0 * np.pi * (np.arange(nt) + 0.5) / nt
        ang = geom.angles(th)
        rho, rp = geom.curve(ang)
        x, y, jac, r, ph, px, py = geom.chart(0, 1.0, ang)
        self.x = x
        self.y = y
        self.pt = Pt(self.x, self.y, aux=(ph * np.ones_like(x), px, py, ang))
        self.w = np.sqrt(rho * rho + rp * rp) * (2.0 * np.pi / nt)
        nrm = np.sqrt(px * px + py * py)
        self.nx = px / nrm
        self.ny = py / nrm
        self.px = px
        self.py = py
        self.d = geom.dist(self.x, self.y)
        self.dx, self.dy = geom.ddist(self.x, self.y)
