import numpy as np
from scipy.linalg import lstsq
from scipy.optimize import least_squares
from geometry import Cloud, InterfaceCloud


def draw_features(m, scale, rng, cusp=True):
    w = rng.uniform(-scale, scale, (m, 3))
    b = rng.uniform(-scale, scale, m)
    if not cusp:
        w[:, 2] = 0.0
    return w, b


def tanh_block(x, y, s, sx, sy, w, b, slap=None):
    t = np.outer(x, w[:, 0]) + np.outer(y, w[:, 1]) + np.outer(s, w[:, 2]) + b
    tx = w[:, 0][None, :] + np.outer(sx, w[:, 2])
    ty = w[:, 1][None, :] + np.outer(sy, w[:, 2])
    p = np.tanh(t)
    q = 1.0 - p * p
    if slap is None:
        return p, q * tx, q * ty
    return p, q * tx, q * ty, q * (np.outer(slap, w[:, 2]) - 2.0 * p * (tx * tx + ty * ty))


def weighted_block(d, dx, dy, p, px, py, lp=None, lap_d=-4.0):
    bx = dx[:, None] * p + d[:, None] * px
    by = dy[:, None] * p + d[:, None] * py
    if lp is None:
        return d[:, None] * p, bx, by
    lb = lap_d * p + 2.0 * (dx[:, None] * px + dy[:, None] * py) + d[:, None] * lp
    return d[:, None] * p, bx, by, lb


def primal_block(cl, w, b, lap=False):
    if lap:
        p, px, py, lp = tanh_block(cl.x, cl.y, cl.sphi, cl.sphix, cl.sphiy, w, b, cl.slap)
        return weighted_block(cl.d, cl.dx, cl.dy, p, px, py, lp)
    p, px, py = tanh_block(cl.x, cl.y, cl.sphi, cl.sphix, cl.sphiy, w, b)
    return weighted_block(cl.d, cl.dx, cl.dy, p, px, py)


def solve_primal(ex, w, b, ns=24, nt=96, ng=400, lam=4.0, rcond=1e-12):
    geom = ex.geom
    k = ex.consts(False)
    amax = max(k.a)
    rows, rhs = [], []
    for region in (0, 1):
        cl = Cloud(geom, region, ns, nt)
        a = k.a[region]
        _, _, _, lb = primal_block(cl, w, b, lap=True)
        f = ex.source(cl.pt, k)
        lap_g = ex.lift(cl.pt, k)[3]
        sc = np.sqrt(cl.w * a)
        rows.append(sc[:, None] * lb)
        rhs.append(sc * (-f / a - lap_g))
    gc = InterfaceCloud(geom, ng)
    jump = 0.0
    for sign, a in ((-1.0, k.a[0]), (1.0, k.a[1])):
        p, px, py = tanh_block(gc.x, gc.y, 0.0 * gc.x, sign * gc.px, sign * gc.py, w, b)
        _, bx, by = weighted_block(gc.d, gc.dx, gc.dy, p, px, py)
        jump = jump - sign * a * (bx * gc.nx[:, None] + by * gc.ny[:, None])
    gx, gy = ex.lift(gc.pt, k)[1:3]
    sc = lam * np.sqrt(gc.w / amax)
    rows.append(sc[:, None] * jump)
    rhs.append(-sc * (k.a[0] - k.a[1]) * (gx * gc.nx + gy * gc.ny))
    sol = lstsq(np.vstack(rows), np.concatenate(rhs), cond=rcond, lapack_driver="gelsd")[0]
    return sol


def solve_ritz(ex, w, b, ns=28, nt=112, rcond=1e-12):
    geom = ex.geom
    k = ex.consts(False)
    rows, rhs = [], []
    for region in (0, 1):
        cl = Cloud(geom, region, ns, nt)
        a = k.a[region]
        _, bx, by = primal_block(cl, w, b)
        gx, gy = ex.lift(cl.pt, k)[1:3]
        t1, t2 = ex.flux_p(cl.pt, k)
        sc = np.sqrt(cl.w * a)
        rows.append(sc[:, None] * bx)
        rhs.append(sc * (t1 / a - gx))
        rows.append(sc[:, None] * by)
        rhs.append(sc * (t2 / a - gy))
    return lstsq(np.vstack(rows), np.concatenate(rhs), cond=rcond, lapack_driver="gelsd")[0]


def train_primal(ex, w, b, c, ns=28, nt=112, steps=200, bound=6.0):
    geom = ex.geom
    k = ex.consts(False)
    m = len(c)
    parts = []
    for region in (0, 1):
        cl = Cloud(geom, region, ns, nt)
        a = k.a[region]
        gx, gy = ex.lift(cl.pt, k)[1:3]
        t1, t2 = ex.flux_p(cl.pt, k)
        sc = np.sqrt(cl.w * a)
        parts.append((cl, sc, sc * (t1 / a - gx), sc * (t2 / a - gy)))

    def unpack(z):
        return z[:3 * m].reshape(m, 3), z[3 * m:4 * m], z[4 * m:]

    def blocks(cl, wq, bq):
        p, qtx, qty = tanh_block(cl.x, cl.y, cl.sphi, cl.sphix, cl.sphiy, wq, bq)
        return p, qtx, qty, cl.dx[:, None] * p + cl.d[:, None] * qtx, cl.dy[:, None] * p + cl.d[:, None] * qty

    def residual(z):
        wq, bq, cq = unpack(z)
        out = []
        for cl, sc, rx, ry in parts:
            _, _, _, bx, by = blocks(cl, wq, bq)
            out.append(sc * (bx @ cq) - rx)
            out.append(sc * (by @ cq) - ry)
        return np.concatenate(out)

    def jacobian(z):
        wq, bq, cq = unpack(z)
        rows = []
        for cl, sc, rx, ry in parts:
            p, qtx, qty, bx, by = blocks(cl, wq, bq)
            dq = cl.d[:, None] * (1.0 - p * p)
            ex_x = cl.dx[:, None] * (1.0 - p * p) - 2.0 * cl.d[:, None] * p * qtx
            ex_y = cl.dy[:, None] * (1.0 - p * p) - 2.0 * cl.d[:, None] * p * qty
            jx = np.empty((len(cl.x), 5 * m))
            jy = np.empty((len(cl.x), 5 * m))
            jx[:, 0:3 * m:3] = (cl.x[:, None] * ex_x + dq) * cq
            jy[:, 0:3 * m:3] = (cl.x[:, None] * ex_y) * cq
            jx[:, 1:3 * m:3] = (cl.y[:, None] * ex_x) * cq
            jy[:, 1:3 * m:3] = (cl.y[:, None] * ex_y + dq) * cq
            jx[:, 2:3 * m:3] = (cl.sphi[:, None] * ex_x + cl.sphix[:, None] * dq) * cq
            jy[:, 2:3 * m:3] = (cl.sphi[:, None] * ex_y + cl.sphiy[:, None] * dq) * cq
            jx[:, 3 * m:4 * m] = ex_x * cq
            jy[:, 3 * m:4 * m] = ex_y * cq
            jx[:, 4 * m:] = bx
            jy[:, 4 * m:] = by
            rows.append(sc[:, None] * jx)
            rows.append(sc[:, None] * jy)
        return np.vstack(rows)

    z0 = np.concatenate([w.ravel(), b, c])
    lim = np.concatenate([np.full(4 * m, bound), np.full(m, np.inf)])
    sol = least_squares(residual, z0, jac=jacobian, bounds=(-lim, lim), method="trf", x_scale="jac", max_nfev=steps)
    wq, bq, cq = unpack(sol.x)
    info = dict(steps=int(sol.nfev), start=float(np.sum(residual(z0) ** 2)), final=float(2.0 * sol.cost))
    return wq.copy(), bq.copy(), cq.copy(), info


def primal_gradient(ex, k, cl, w, b, c):
    _, bx, by = primal_block(cl, w, b)
    gx, gy = ex.lift(cl.pt, k)[1:3]
    return gx + bx @ c, gy + by @ c


def flux_gradient(cl, v, e, alpha):
    _, px, py = tanh_block(cl.x, cl.y, cl.sphi, cl.sphix, cl.sphiy, v, e)
    return px @ alpha, py @ alpha


def lower_gradient(cl, wl, bl, beta):
    b0, bx, by = primal_block(cl, wl, bl)
    return b0 @ beta, bx @ beta, by @ beta


def fit_flux(ex, w, b, c, v, e, ns=28, nt=112, rcond=1e-12):
    geom = ex.geom
    k = ex.consts(False)
    rows, rhs = [], []
    for region in (0, 1):
        cl = Cloud(geom, region, ns, nt, shift=0.25)
        a = k.a[region]
        ux, uy = primal_gradient(ex, k, cl, w, b, c)
        t1, t2 = ex.flux_p(cl.pt, k)
        _, px, py = tanh_block(cl.x, cl.y, cl.sphi, cl.sphix, cl.sphiy, v, e)
        sc = np.sqrt(cl.w / a)
        rows.append(sc[:, None] * py)
        rhs.append(sc * (a * ux - t1))
        rows.append(-sc[:, None] * px)
        rhs.append(sc * (a * uy - t2))
    return lstsq(np.vstack(rows), np.concatenate(rhs), cond=rcond, lapack_driver="gelsd")[0]


def fit_lower(ex, w, b, c, v, e, alpha, wl, bl, ns=28, nt=112, rcond=1e-12):
    geom = ex.geom
    k = ex.consts(False)
    rows, rhs = [], []
    for region in (0, 1):
        cl = Cloud(geom, region, ns, nt, shift=0.25)
        a = k.a[region]
        ux, uy = primal_gradient(ex, k, cl, w, b, c)
        t1, t2 = ex.flux_p(cl.pt, k)
        sx, sy = flux_gradient(cl, v, e, alpha)
        _, bx, by = primal_block(cl, wl, bl)
        sc = np.sqrt(cl.w * a)
        rows.append(sc[:, None] * bx)
        rhs.append(sc * ((t1 + sy) / a - ux))
        rows.append(sc[:, None] * by)
        rhs.append(sc * ((t2 - sx) / a - uy))
    return lstsq(np.vstack(rows), np.concatenate(rhs), cond=rcond, lapack_driver="gelsd")[0]


def float_integrals(ex, model, ns=60, nt=240, shift=0.0):
    geom = ex.geom
    k = ex.consts(False)
    out = np.zeros(5)
    for region in (0, 1):
        cl = Cloud(geom, region, ns, nt, shift=shift)
        a = k.a[region]
        ux, uy = primal_gradient(ex, k, cl, model["w"], model["b"], model["c"])
        t1, t2 = ex.flux_p(cl.pt, k)
        f = ex.source(cl.pt, k)
        if ex.has_exact:
            _, ex_x, ex_y = ex.exact(cl.pt, region, k)
            out[3] += np.sum(cl.w * a * ((ux - ex_x) ** 2 + (uy - ex_y) ** 2))
            out[4] += np.sum(cl.w * a * (ex_x ** 2 + ex_y ** 2))
        else:
            out[3] += np.sum(cl.w * a * (ux ** 2 + uy ** 2))
        if "alpha" in model:
            sx, sy = flux_gradient(cl, model["v"], model["e"], model["alpha"])
            out[0] += np.sum(cl.w * ((t1 + sy - a * ux) ** 2 + (t2 - sx - a * uy) ** 2) / a)
        if "beta" in model:
            z, zx, zy = lower_gradient(cl, model["wl"], model["bl"], model["beta"])
            out[1] += np.sum(cl.w * (f * z - a * (ux * zx + uy * zy)))
            out[2] += np.sum(cl.w * a * (zx * zx + zy * zy))
    return out


def residual_bound(ex, model, ns=60, nt=240, ng=2000):
    geom = ex.geom
    k = ex.consts(False)
    w, b, c = model["w"], model["b"], model["c"]
    res2 = 0.0
    for region in (0, 1):
        cl = Cloud(geom, region, ns, nt)
        a = k.a[region]
        _, _, _, lb = primal_block(cl, w, b, lap=True)
        lap_u = ex.lift(cl.pt, k)[3] + lb @ c
        res2 += np.sum(cl.w * (ex.source(cl.pt, k) + a * lap_u) ** 2)
    gc = InterfaceCloud(geom, ng)
    jump = 0.0
    for sign, a in ((-1.0, k.a[0]), (1.0, k.a[1])):
        p, px, py = tanh_block(gc.x, gc.y, 0.0 * gc.x, sign * gc.px, sign * gc.py, w, b)
        _, bx, by = weighted_block(gc.d, gc.dx, gc.dy, p, px, py)
        gx, gy = ex.lift(gc.pt, k)[1:3]
        jump = jump - sign * a * ((gx + bx @ c) * gc.nx + (gy + by @ c) * gc.ny)
    jmp2 = np.sum(gc.w * jump ** 2)
    return np.sqrt(res2), np.sqrt(jmp2)
