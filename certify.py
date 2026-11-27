import math
import time
import multiprocessing as mp
import numpy as np
try:
    from flint import arb, acb, arb_mat, ctx
except ImportError as exc:
    raise ImportError("this code needs the package python-flint, not the PyPI package flint; run: python -m pip uninstall -y flint && python -m pip install python-flint") from exc
from examples import NotAnalytic
from geometry import Pt
import features as F

_STATE = {}
_TRIG = {}


def f_up(x):
    u = x.upper()
    f = float(u)
    while not (arb(f) >= u):
        f = float(np.nextafter(f, np.inf))
    return f


def f_down(x):
    u = x.lower()
    f = float(u)
    while not (arb(f) <= u):
        f = float(np.nextafter(f, -np.inf))
    return f


def ub(z):
    return acb(z).abs_upper()


class Infeasible(Exception):
    pass


class Certifier:
    def __init__(self, ex, model, mode="cert", strip=1.25, n_arc=64, n_sub=4, rtol=1e-8, panels=(1, 2),
                 workers=2, prec=128):
        ctx.prec = prec
        self.prec = prec
        self.recipe = (ex, model, dict(mode=mode, strip=strip, n_arc=n_arc, n_sub=n_sub, rtol=rtol, panels=panels,
                                       prec=prec))
        self.ex = ex
        self.geom = ex.geom
        self.model = model
        self.mode = mode
        self.active = (0, 1, 2) if mode == "cert" else (3, 4)
        self.k = ex.consts(True)
        self.strip = strip
        self.n_arc = n_arc
        self.n_sub = n_sub
        self.rtol = rtol
        self.panels = panels
        self.workers = workers
        self.t_bound = max(arb(1), arb(strip).tan())
        self.s_bound = 1 / (arb(strip).cos() ** 2)
        blocks = [(model["w"], model["b"], model["c"])]
        if mode == "cert":
            blocks.append((model["v"], model["e"], model["alpha"]))
            blocks.append((model["wl"], model["bl"], model["beta"]))
        mtot = sum(len(bk[2]) for bk in blocks)
        self.mtot = mtot
        wall = np.vstack([bk[0] for bk in blocks])
        ball = np.concatenate([bk[1] for bk in blocks])
        self.wabs = np.abs(wall)
        rows = [[arb(float(wall[j, i])) for j in range(mtot)] for i in range(3)]
        rows.append([arb(float(ball[j])) for j in range(mtot)])
        self.wt = arb_mat(4, mtot, [val for row in rows for val in row])
        cp = [[arb(0)] * 2 for _ in range(mtot)]
        cq = [[arb(0)] * 9 for _ in range(mtot)]
        self.norms = [(arb(0),) * 4] * 3
        off = 0
        for bi, (wm, bv, cf) in enumerate(blocks):
            tot = [arb(0)] * 4
            for j in range(len(cf)):
                cj = arb(float(cf[j]))
                prods = [cj * arb(float(wm[j, i])) for i in range(3)]
                if bi == 0:
                    cp[off + j][0] = cj
                if bi == 2:
                    cp[off + j][1] = cj
                tot[0] = tot[0] + abs(cj)
                for i in range(3):
                    cq[off + j][3 * bi + i] = prods[i]
                    tot[i + 1] = tot[i + 1] + abs(prods[i])
            self.norms[bi] = tuple(tot)
            off += len(cf)
        self.cp = arb_mat(mtot, 2, [val for row in cp for val in row])
        self.cq = arb_mat(mtot, 9, [val for row in cq for val in row])

    def box_bounds(self, region, s, th):
        geom, ex, k = self.geom, self.ex, self.k
        ang = geom.angles(th)
        if not geom.admissible(ang):
            raise Infeasible()
        x, y, jac, r, ph, px, py = geom.chart(region, s, ang)
        iu = acb(0, 1)
        pt = Pt(x, y, r2=r * r, zp=r * (iu * th).exp(), zm=r * (-(iu * th)).exp(), aux=(ph, px, py, ang))
        ims = np.array([f_up(acb(x).imag.abs_upper()), f_up(acb(y).imag.abs_upper()),
                        f_up(acb(ph).imag.abs_upper())])
        if not np.all(np.isfinite(ims)):
            raise Infeasible()
        if float(np.max(self.wabs @ ims)) * (1.0 + 1e-12) > self.strip:
            raise Infeasible()
        zero = arb(0)
        try:
            gx, gy = ex.lift(pt, k)[1:3]
            if self.mode == "cert":
                f = ex.source(pt, k)
                t1, t2 = ex.flux_p(pt, k)
                ex_x = ex_y = zero
            else:
                f = t1 = t2 = zero
                ex_x, ex_y = ex.exact(pt, region, k)[1:3] if ex.has_exact else (zero, zero)
        except NotAnalytic:
            raise Infeasible()
        d = geom.dist(x, y)
        dx, dy = geom.ddist(x, y)
        vals = [jac, f, t1, t2, gx, gy, ex_x, ex_y, d, dx, dy, px, py]
        for val in vals:
            if not acb(val).is_finite():
                raise Infeasible()
        bj, bf, bt1, bt2, bgx, bgy, bex, bey, bd, bdx, bdy, bpx, bpy = [ub(val) for val in vals]
        tb, sb = self.t_bound, self.s_bound
        a = k.a[region]
        (c0, c1, c2n, c3), (a0, a1, a2, a3), (b0, b1, b2, b3) = self.norms
        u_n = tb * c0
        u_ux = bgx + bdx * u_n + bd * sb * (c1 + bpx * c3)
        u_uy = bgy + bdy * u_n + bd * sb * (c2n + bpy * c3)
        if self.mode == "cert":
            u_t1 = bt1 + sb * (a2 + bpy * a3)
            u_t2 = bt2 + sb * (a1 + bpx * a3)
            u_nw = tb * b0
            u_w = bd * u_nw
            u_wx = bdx * u_nw + bd * sb * (b1 + bpx * b3)
            u_wy = bdy * u_nw + bd * sb * (b2 + bpy * b3)
            m1 = bj / a * ((u_t1 + a * u_ux) ** 2 + (u_t2 + a * u_uy) ** 2)
            m2 = bj * (bf * u_w + a * (u_ux * u_wx + u_uy * u_wy))
            m3 = bj * a * (u_wx ** 2 + u_wy ** 2)
            return [f_up(m1), f_up(m2), f_up(m3), 0.0, 0.0]
        m4 = bj * a * ((u_ux + bex) ** 2 + (u_uy + bey) ** 2)
        m5 = bj * a * (bex ** 2 + bey ** 2)
        return [0.0, 0.0, 0.0, f_up(m4), f_up(m5)]

    def region_bounds(self, region, s_boxes, th_boxes):
        out = np.zeros(5)
        for s in s_boxes:
            for th in th_boxes:
                out = np.maximum(out, self.box_bounds(region, s, th))
        if not np.all(np.isfinite(out)):
            raise Infeasible()
        return out

    def arcs(self, width, n):
        rad = math.pi / n * (1.0 + 1e-9)
        out = []
        for j in range(n):
            mid = arb(2 * j + 1) * arb.pi() / n
            if width is None:
                out.append(mid + arb(0, rad))
            else:
                out.append(acb(mid + arb(0, rad), arb(0, width)))
        return out

    def s_cover(self, lo, hi, height, n):
        step = (hi - lo) / n
        out = []
        for j in range(n):
            mid = lo + (j + 0.5) * step
            if height is None:
                out.append(arb(mid, 0.5 * step * (1.0 + 1e-9)))
            else:
                out.append(acb(arb(mid, 0.5 * step * (1.0 + 1e-9)), arb(0, height)))
        return out

    def search_strip(self, region, lo, hi, n_arc, n_sub):
        width = 1.0
        while width > 0.02:
            try:
                return width, self.region_bounds(region, self.s_cover(lo, hi, None, n_sub), self.arcs(width, n_arc))
            except Infeasible:
                width *= 0.85
        raise Infeasible()

    def search_ellipse(self, region, lo, hi, n_arc, n_sub):
        half = 0.5 * (hi - lo)
        cen = 0.5 * (hi + lo)
        minor = 0.6
        while minor > 0.01:
            q = minor / half
            rho = q + math.sqrt(q * q + 1.0)
            major = half * 0.5 * (rho + 1.0 / rho)
            try:
                cover = self.s_cover(cen - major, cen + major, minor * (1.0 + 1e-9), n_sub)
                return rho / (1.0 + 1e-9), self.region_bounds(region, cover, self.arcs(None, n_arc))
            except Infeasible:
                minor *= 0.85
        raise Infeasible()

    def analyse_panel(self, region, lo, hi):
        n_arc, n_sub = self.n_arc, self.n_sub
        best = None
        while True:
            try:
                width, m_trap = self.search_strip(region, lo, hi, n_arc, n_sub)
                rho, m_gauss = self.search_ellipse(region, lo, hi, n_arc, n_sub)
                cand = dict(region=region, lo=lo, hi=hi, half=0.5 * (hi - lo), width=width, rho=rho,
                            m_trap=m_trap, m_gauss=m_gauss, n_arc=n_arc, n_sub=n_sub)
                if best is not None and width <= 1.1 * best["width"] and rho <= 1.05 * best["rho"]:
                    return cand
                best = cand
            except Infeasible:
                if n_arc >= 512:
                    raise
            if n_arc >= 512:
                return best
            n_arc, n_sub = 2 * n_arc, min(2 * n_sub, 16)

    def remainders(self, pan, n, big_n):
        half, rho, width = arb(pan["half"]), arb(pan["rho"]), arb(pan["width"])
        pi = arb.pi()
        gauss = 2 * pi * arb(64) / 15 * half / (1 - rho ** (-2)) * rho ** (-2 * n)
        trap = 2 * half * 4 * pi / ((width * big_n).exp() - 1)
        return [f_up(gauss * arb(float(pan["m_gauss"][i])) + trap * arb(float(pan["m_trap"][i]))) for i in range(5)]

    def choose_nodes(self, pan, tol):
        half, rho, width = pan["half"], pan["rho"], pan["width"]
        cg = 2 * math.pi * 64 / 15 * half / (1 - rho ** (-2))
        n = 2
        big_n = 8
        for i in self.active:
            if pan["m_gauss"][i] > 0:
                n = max(n, int(math.ceil(math.log(cg * pan["m_gauss"][i] / tol[i]) / (2 * math.log(rho)))))
            if pan["m_trap"][i] > 0:
                big_n = max(big_n, int(math.ceil(math.log(1 + 8 * math.pi * half * pan["m_trap"][i] / tol[i]) / width)))
        return n, big_n

    def run(self, fixed=None, est=None):
        t0 = time.perf_counter()
        if est is None:
            est = np.abs(F.float_integrals(self.ex, self.model))
            est[1] = max(est[1], 1e-3 * math.sqrt(est[0] * est[2]))
        est = np.maximum(np.asarray(est, dtype=float), 1e-300)
        pans = []
        for region in (0, 1):
            cuts = np.linspace(0.0, 1.0, self.panels[region] + 1)
            for i in range(len(cuts) - 1):
                pans.append(self.analyse_panel(region, float(cuts[i]), float(cuts[i + 1])))
        tol = self.rtol * est / (2 * len(pans))
        tasks = []
        rem = np.zeros(5)
        for pan in pans:
            n, big_n = self.choose_nodes(pan, tol) if fixed is None else fixed
            pan["n"], pan["N"] = n, big_n
            rem += np.array(self.remainders(pan, n, big_n))
            for i in range(n):
                tasks.append((pan["region"], pan["lo"], pan["hi"], n, big_n, i))
        t1 = time.perf_counter()
        _STATE["cert"] = self
        parts = None
        if self.workers > 1 and not _STATE.get("serial"):
            try:
                if "fork" in mp.get_all_start_methods():
                    pool = mp.get_context("fork").Pool(self.workers)
                else:
                    pool = mp.get_context("spawn").Pool(self.workers, initializer=_init_worker,
                                                        initargs=(self.recipe,))
                with pool:
                    parts = pool.map(_node_task, tasks, chunksize=1)
            except Exception as exc:
                _STATE["serial"] = True
                print("parallel evaluation unavailable (%s: %s); continuing in a single process"
                      % (type(exc).__name__, exc), flush=True)
                parts = None
        if parts is None:
            parts = [_node_task(t) for t in tasks]
        sums = [arb(0)] * 5
        for part in parts:
            for i in range(5):
                sums[i] = sums[i] + arb(part[i])
        t2 = time.perf_counter()
        enc = [sums[i] + arb(0, float(rem[i]) * (1.0 + 1e-12)) for i in range(5)]
        out = dict(mode=self.mode, nodes=sum(p["n"] * p["N"] for p in pans), features=self.mtot,
                   panels=[dict(region=p["region"], lo=p["lo"], hi=p["hi"], n=p["n"], N=p["N"], rho=p["rho"],
                                width=p["width"], n_arc=p["n_arc"], n_sub=p["n_sub"],
                                m_gauss=[float(v) for v in p["m_gauss"]],
                                m_trap=[float(v) for v in p["m_trap"]]) for p in pans],
                   remainder=[float(r) for r in rem], radius=[f_up(sums[i].rad()) for i in range(5)],
                   time_analysis=t1 - t0, time_nodes=t2 - t1)
        out["I_lo"] = [f_down(e) for e in enc]
        out["I_hi"] = [f_up(e) for e in enc]
        out["sums"] = [sums[i].mid().str(30, radius=False) for i in range(5)]
        if self.mode == "cert":
            out["eta_up"] = f_up(enc[0].upper().sqrt())
            if enc[1].lower() > 0:
                out["eta_lo"] = max(0.0, f_down(enc[1].lower() / enc[2].upper().sqrt()))
            else:
                out["eta_lo"] = 0.0
        else:
            out["err_hi"] = f_up(enc[3].upper().sqrt())
            out["err_lo"] = f_down(enc[3].lower().sqrt()) if enc[3].lower() > 0 else 0.0
            out["norm_hi"] = f_up(enc[4].upper().sqrt())
            out["norm_lo"] = f_down(enc[4].lower().sqrt()) if enc[4].lower() > 0 else 0.0
        return out


def certify(ex, model, rtol=1e-8, workers=2, **kw):
    est = np.abs(F.float_integrals(ex, model))
    est[1] = max(est[1], 1e-3 * math.sqrt(est[0] * est[2]))
    cert = Certifier(ex, model, mode="cert", rtol=rtol, workers=workers, **kw).run(est=est)
    err = Certifier(ex, model, mode="err", rtol=rtol, workers=workers, **kw).run(est=est)
    out = dict(eta_up=cert["eta_up"], eta_lo=cert["eta_lo"], cert=cert, err=err)
    if ex.has_exact:
        out.update(err_lo=err["err_lo"], err_hi=err["err_hi"], norm_lo=err["norm_lo"], norm_hi=err["norm_hi"])
    else:
        out.update(app_lo=err["err_lo"], app_hi=err["err_hi"])
    return out


def _trig(geom, big_n):
    key = (geom.key, big_n)
    if key not in _TRIG:
        _TRIG[key] = geom.grid(big_n)
    return _TRIG[key]


def _init_worker(recipe):
    ex, model, kw = recipe
    _STATE["cert"] = Certifier(ex, model, workers=1, **kw)


def _node_task(task):
    region, lo, hi, n, big_n, i = task
    cert = _STATE["cert"]
    ctx.prec = cert.prec
    geom, ex, k = cert.geom, cert.ex, cert.k
    full = cert.mode == "cert"
    xi, wi = arb.legendre_p_root(n, i, weight=True)
    half = arb(0.5 * (hi - lo))
    s = arb(0.5 * (hi + lo)) + half * xi
    weight = half * wi * 2 * arb.pi() / big_n
    sign = -1.0 if region == 0 else 1.0
    a = k.a[region]
    rows = []
    data = []
    for ang in _trig(geom, big_n):
        x, y, jac, r, ph, px, py = geom.chart(region, s, ang)
        rows.extend([x, y, sign * ph, arb(1)])
        data.append((Pt(x, y, r2=r * r, aux=(ph, px, py, ang)), jac, sign * px, sign * py))
    tmat = arb_mat(big_n, 4, rows) * cert.wt
    pvals = [t.tanh() for t in tmat.entries()]
    qvals = [1 - p * p for p in pvals]
    rp = arb_mat(big_n, cert.mtot, pvals) * cert.cp
    rq = arb_mat(big_n, cert.mtot, qvals) * cert.cq
    acc = [arb(0)] * 5
    for j, (pt, jac, spx, spy) in enumerate(data):
        d = geom.dist(pt.x, pt.y)
        dx, dy = geom.ddist(pt.x, pt.y)
        gx, gy = ex.lift(pt, k)[1:3]
        nu = rp[j, 0]
        ux = gx + dx * nu + d * (rq[j, 0] + spx * rq[j, 2])
        uy = gy + dy * nu + d * (rq[j, 1] + spy * rq[j, 2])
        if full:
            f = ex.source(pt, k)
            t1, t2 = ex.flux_p(pt, k)
            psx = rq[j, 3] + spx * rq[j, 5]
            psy = rq[j, 4] + spy * rq[j, 5]
            nw = rp[j, 1]
            wv = d * nw
            wx = dx * nw + d * (rq[j, 6] + spx * rq[j, 8])
            wy = dy * nw + d * (rq[j, 7] + spy * rq[j, 8])
            r1 = t1 + psy - a * ux
            r2 = t2 - psx - a * uy
            acc[0] = acc[0] + jac * (r1 * r1 + r2 * r2) / a
            acc[1] = acc[1] + jac * (f * wv - a * (ux * wx + uy * wy))
            acc[2] = acc[2] + jac * a * (wx * wx + wy * wy)
        elif ex.has_exact:
            ex_x, ex_y = ex.exact(pt, region, k)[1:3]
            acc[3] = acc[3] + jac * a * ((ux - ex_x) ** 2 + (uy - ex_y) ** 2)
            acc[4] = acc[4] + jac * a * (ex_x ** 2 + ex_y ** 2)
        else:
            acc[3] = acc[3] + jac * a * (ux * ux + uy * uy)
    return [(weight * v).str(60, more=True) for v in acc]
