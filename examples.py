import numpy as np
try:
    from flint import arb, acb
except ImportError as exc:
    raise ImportError("this code needs the package python-flint, not the PyPI package flint; run: python -m pip uninstall -y flint && python -m pip install python-flint") from exc
from geometry import Geometry, StarGeometry


class Consts:
    pass


class NotAnalytic(Exception):
    pass


def c_sqrt(z):
    if isinstance(z, acb) and not (z.real > 0):
        raise NotAnalytic()
    return z.sqrt() if isinstance(z, acb) else np.sqrt(z)


def off_segment(z, half):
    if isinstance(z, acb) and not (z.imag > 0 or z.imag < 0 or z.real > half or z.real < -half):
        raise NotAnalytic()


def p_sqrt(z):
    return z.sqrt() if isinstance(z, acb) else np.sqrt(z)


def re_part(kre, kim, fun, pt):
    if pt.zm is not None:
        i = acb(0, 1)
        return ((kre + i * kim) * fun(pt.zp) + (kre - i * kim) * fun(pt.zm)) * 0.5
    if isinstance(pt.zp, acb):
        return (acb(kre, kim) * fun(pt.zp)).real
    return ((kre + 1j * kim) * fun(pt.zp)).real


class CircleExample:
    name = "circle"
    has_exact = True

    def __init__(self, a1, a2):
        self.a1, self.a2 = int(a1), int(a2)
        self.geom = Geometry(1.0, 1.0)
        self.amps = (1.0, 0.5, 0.25)
        self.phases = (0.0, 0.5, 1.0)

    def consts(self, ball):
        k = Consts()
        if ball:
            a1, a2 = arb(self.a1), arb(self.a2)
            k.cs = [(arb(p).cos(), arb(p).sin()) for p in self.phases]
        else:
            a1, a2 = float(self.a1), float(self.a2)
            k.cs = [(np.cos(p), np.sin(p)) for p in self.phases]
        k.a = (a1, a2)
        k.beta = (a2 - a1) / (a1 + a2)
        k.c0 = 1 + k.beta
        k.gam = [k.beta * 0.25 ** n for n in (1, 2, 3)]
        k.src_in = 0.25 * k.beta / a1
        k.src_out = -0.0625 * k.beta / a2
        return k

    def _harmonics(self, x, y, k):
        re = [x * 0.0 + 1.0, x]
        im = [x * 0.0, y]
        for m in (2, 3):
            re.append(re[m - 1] * x - im[m - 1] * y)
            im.append(re[m - 1] * y + im[m - 1] * x)
        out = []
        for n in (1, 2, 3):
            cn, sn = k.cs[n - 1]
            p = cn * re[n] + sn * im[n]
            px = n * (cn * re[n - 1] + sn * im[n - 1])
            py = -n * (cn * im[n - 1] - sn * re[n - 1])
            out.append((p, px, py))
        return out

    def source(self, pt, k):
        x, y = pt.x, pt.y
        return 8.0 * x

    def flux_p(self, pt, k):
        x, y = pt.x, pt.y
        return -4.0 * x * x, x * 0.0

    def lift(self, pt, k):
        x, y = pt.x, pt.y
        m = k.src_out - 1 / k.a[1]
        g = m * x
        gx = x * 0.0 + m
        gy = x * 0.0
        for n, (p, px, py) in enumerate(self._harmonics(x, y, k)):
            w = self.amps[n] * (1 + k.gam[n])
            g = g + w * p
            gx = gx + w * px
            gy = gy + w * py
        return g, gx, gy, x * 0.0

    def exact(self, pt, region, k):
        x, y = pt.x, pt.y
        har = self._harmonics(x, y, k)
        r2 = pt.r2
        a = k.a[region]
        if region == 0:
            u = -x * r2 / a + k.src_in * x
            ux = -(3.0 * x * x + y * y) / a + k.src_in
            uy = -2.0 * x * y / a
            for n, (p, px, py) in enumerate(har):
                w = self.amps[n] * k.c0
                u = u + w * p
                ux = ux + w * px
                uy = uy + w * py
            return u, ux, uy
        inv = 1 / r2
        u = -x * r2 / a + k.src_out * x * inv
        ux = -(3.0 * x * x + y * y) / a + k.src_out * (inv - 2.0 * x * x * inv * inv)
        uy = -2.0 * x * y / a - 2.0 * k.src_out * x * y * inv * inv
        pw = inv
        for n, (p, px, py) in enumerate(har):
            q = k.gam[n] * pw
            m = n + 1
            u = u + self.amps[n] * p * (1 + q)
            ux = ux + self.amps[n] * (px * (1 + q) - 2 * m * q * inv * x * p)
            uy = uy + self.amps[n] * (py * (1 + q) - 2 * m * q * inv * y * p)
            pw = pw * inv
        return u, ux, uy


class EllipseExample:
    name = "ellipse"
    has_exact = True

    def __init__(self, a1, a2):
        self.a1, self.a2 = int(a1), int(a2)
        self.geom = Geometry(0.625, 1.375)
        self.field = (1.0, 0.5)

    def consts(self, ball):
        k = Consts()
        if ball:
            a1, a2 = arb(self.a1), arb(self.a2)
            al = (arb(2) / 5).sqrt()
            be = (arb(2) / 11).sqrt()
            k.cf2 = arb(12) / 55
            k.cf = k.cf2.sqrt()
        else:
            a1, a2 = float(self.a1), float(self.a2)
            al = np.sqrt(0.4)
            be = np.sqrt(2.0 / 11.0)
            k.cf2 = 12.0 / 55.0
            k.cf = np.sqrt(k.cf2)
        k.a = (a1, a2)
        k.in_x = a2 * (al + be) / (a1 * be + a2 * al)
        k.in_y = a2 * (al + be) / (a1 * al + a2 * be)
        k.kre = self.field[0] * al * (k.in_x - 1) / (al - be)
        k.kim = self.field[1] * be * (k.in_y - 1) / (al - be)
        return k

    def source(self, pt, k):
        x, y = pt.x, pt.y
        return x * 0.0

    def flux_p(self, pt, k):
        x, y = pt.x, pt.y
        return x * 0.0, x * 0.0

    def lift(self, pt, k):
        x, y = pt.x, pt.y
        cf2 = k.cf2

        def gh(w):
            return cf2 * w / (1 + c_sqrt(1 - cf2 * w * w))

        def dgh(w):
            s = c_sqrt(1 - cf2 * w * w)
            return cf2 / (s * (1 + s))

        g = self.field[0] * x + self.field[1] * y + re_part(k.kre, -k.kim, gh, pt)
        gx = self.field[0] + re_part(k.kre, -k.kim, dgh, pt)
        gy = self.field[1] + re_part(k.kim, k.kre, dgh, pt)
        return g, gx, gy, x * 0.0

    def exact(self, pt, region, k):
        x, y = pt.x, pt.y
        e1, e2 = self.field
        if region == 0:
            return e1 * k.in_x * x + e2 * k.in_y * y, x * 0.0 + e1 * k.in_x, x * 0.0 + e2 * k.in_y
        cf2 = k.cf2

        def gt(z):
            off_segment(z, k.cf)
            return z * (1 - p_sqrt(1 - cf2 / (z * z)))

        def dgt(z):
            off_segment(z, k.cf)
            return 1 - 1 / p_sqrt(1 - cf2 / (z * z))

        u = e1 * x + e2 * y + re_part(k.kre, k.kim, gt, pt)
        ux = e1 + re_part(k.kre, k.kim, dgt, pt)
        uy = e2 + re_part(-k.kim, k.kre, dgt, pt)
        return u, ux, uy


class FlowerExample:
    name = "flower"
    has_exact = False

    def __init__(self, a1, a2):
        self.a1, self.a2 = int(a1), int(a2)
        self.geom = StarGeometry(0.5, 0.25, 3)
        self.field = (1.0, 0.5)

    def consts(self, ball):
        k = Consts()
        k.a = (arb(self.a1), arb(self.a2)) if ball else (float(self.a1), float(self.a2))
        return k

    def source(self, pt, k):
        return pt.x * 0.0 + 1.0

    def flux_p(self, pt, k):
        return -pt.x, pt.x * 0.0

    def lift(self, pt, k):
        x, y = pt.x, pt.y
        e1, e2 = self.field
        return e1 * x + e2 * y, x * 0.0 + e1, x * 0.0 + e2, x * 0.0


class FlowerTest(FlowerExample):
    name = "flowertest"
    has_exact = True

    def _parts(self, pt):
        x, y = pt.x, pt.y
        ph, px, py, ang = pt.aux
        psi = 1.0 + 0.5 * x - 0.25 * y
        lap = self.geom.lap_phi(ang)
        return psi * ph, 0.5 * ph + psi * px, -0.25 * ph + psi * py, 2.0 * (0.5 * px - 0.25 * py) + psi * lap

    def source(self, pt, k):
        return -self._parts(pt)[3]

    def flux_p(self, pt, k):
        x, y = pt.x, pt.y
        _, vx, vy, _ = self._parts(pt)
        return vx + x * x, vy - 2.0 * x * y

    def lift(self, pt, k):
        v, vx, vy, lv = self._parts(pt)
        a = k.a[1]
        return v / a, vx / a, vy / a, lv / a

    def exact(self, pt, region, k):
        v, vx, vy, _ = self._parts(pt)
        a = k.a[region]
        return v / a, vx / a, vy / a
