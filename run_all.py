import sys
import math
import os
import json
import time
import hashlib
import platform
import numpy as np
import scipy
import features as F
from geometry import Cloud, InterfaceCloud
from examples import CircleExample, EllipseExample, FlowerExample, FlowerTest
from certify import Certifier, certify
import flint

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE) if os.path.basename(HERE).lower() == "code" else HERE
OUT = os.path.join(ROOT, "results")
EXAMPLES = {"circle": CircleExample, "ellipse": EllipseExample, "flower": FlowerExample, "flowertest": FlowerTest}
J01 = 2.404825557695773
WORKERS = max(1, min(16, (os.cpu_count() or 2) // 2))
MACHINE = dict(platform=platform.platform(), processor=platform.processor(), cpus=os.cpu_count(), workers=WORKERS,
               python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__,
               flint=flint.__version__)
ALL_TAGS = ["contrast", "seeds1", "seeds2", "density", "flowertest", "flower", "flowerfield", "size", "flowersize",
            "spaces", "strong", "trained", "rounding", "roundoff", "quadrature", "identity"]
FIT = dict(ns=36, nt=144)


def build(cfg):
    ex = EXAMPLES[cfg["example"]](cfg["a1"], cfg["a2"])
    rng = np.random.default_rng(cfg.get("seed", 0))
    scale = cfg.get("scale", 2.0)
    draw = cfg.get("draw", None)
    times = {}
    w, b = F.draw_features(cfg["M"], scale, rng)
    solver = cfg.get("solver", "ritz")
    t0 = time.perf_counter()
    if solver == "strong":
        c = F.solve_primal(ex, w, b)
    else:
        c = F.solve_ritz(ex, w, b, **FIT)
    times["solve"] = time.perf_counter() - t0
    if solver == "trained":
        t0 = time.perf_counter()
        w, b, c, info = F.train_primal(ex, w, b, c, steps=cfg.get("steps", 100))
        times["train"] = time.perf_counter() - t0
        times.update(train_steps=info["steps"], train_start=info["start"], train_final=info["final"])
    v, e = F.draw_features(draw or cfg["K"], scale, rng, cusp=cfg.get("cusp", True))
    v, e = v[:cfg["K"]], e[:cfg["K"]]
    t0 = time.perf_counter()
    alpha = F.fit_flux(ex, w, b, c, v, e, **FIT)
    times["flux"] = time.perf_counter() - t0
    wl, bl = F.draw_features(draw or cfg["KL"], scale, rng)
    wl, bl = wl[:cfg["KL"]], bl[:cfg["KL"]]
    t0 = time.perf_counter()
    beta = F.fit_lower(ex, w, b, c, v, e, alpha, wl, bl, **FIT)
    times["lower"] = time.perf_counter() - t0
    model = dict(w=w, b=b, c=c, v=v, e=e, alpha=alpha, wl=wl, bl=bl, beta=beta)
    return ex, model, times


def trace_constant(ex):
    geom = ex.geom
    th = np.linspace(0.0, 2.0 * np.pi, 20001)
    rho, rp = geom.curve(geom.angles(th))
    return float(np.max(np.sqrt(rho * rho + rp * rp) * np.log(geom.radius / rho)))


def float_summary(ex, model):
    vals = F.float_integrals(ex, model)
    res, jmp = F.residual_bound(ex, model)
    k = ex.consts(False)
    eta_res = res / (J01 * np.sqrt(min(k.a))) + np.sqrt(trace_constant(ex) / k.a[1]) * jmp
    fit = F.float_integrals(ex, model, ns=FIT["ns"], nt=FIT["nt"], shift=0.25)
    out = dict(I=[float(x) for x in vals], eta_up=float(np.sqrt(vals[0])),
               eta_lo=float(vals[1] / np.sqrt(vals[2])), err=float(np.sqrt(vals[3])),
               norm=float(np.sqrt(vals[4])), res=float(res), jump=float(jmp), eta_res=float(eta_res),
               eta_up_insample=float(np.sqrt(fit[0])), eta_lo_insample=float(fit[1] / np.sqrt(fit[2])),
               coef=[float(np.abs(model[key]).sum()) for key in ("c", "alpha", "beta")])
    if not ex.has_exact:
        out["app"] = out.pop("err")
        out.pop("norm")
    return out


def run_case(cfg, force=False):
    os.makedirs(os.path.join(OUT, "cases"), exist_ok=True)
    key = hashlib.md5(json.dumps(cfg, sort_keys=True).encode()).hexdigest()[:16]
    path = os.path.join(OUT, "cases", key + ".json")
    if os.path.exists(path) and not force:
        with open(path) as fh:
            return json.load(fh)
    print("  computing", cfg, flush=True)
    t0 = time.perf_counter()
    ex, model, times = build(cfg)
    rec = dict(cfg=cfg, times=times, float=float_summary(ex, model), machine=MACHINE)
    rtol = cfg.get("rtol", 1e-10)
    if cfg.get("certify", "full") == "full":
        rec["cert"] = certify(ex, model, rtol=rtol, workers=WORKERS)
    elif cfg.get("certify") == "cert":
        est = np.abs(F.float_integrals(ex, model))
        est[1] = max(est[1], 1e-3 * np.sqrt(est[0] * est[2]))
        only = Certifier(ex, model, mode="cert", rtol=rtol, workers=WORKERS).run(est=est)
        rec["cert"] = dict(eta_up=only["eta_up"], eta_lo=only["eta_lo"], cert=only)
    rec["wall"] = time.perf_counter() - t0
    with open(path, "w") as fh:
        json.dump(rec, fh)
    return rec


def base(example, a1, a2, m, k, kl, **kw):
    cfg = dict(example=example, a1=a1, a2=a2, M=m, K=k, KL=kl)
    cfg.update(kw)
    return cfg


CONTRASTS = [(1, 10000), (1, 1000), (1, 100), (1, 10), (10, 1), (100, 1), (1000, 1), (10000, 1)]
SIZES = [25, 50, 100, 200, 400]
SPACES = [25, 50, 100, 200, 400, 800, 1600]
SEEDS = [1, 2, 3, 4, 5, 6, 7, 8, 9]


def plan(tag):
    cases = []
    if tag == "contrast":
        for name in ("circle", "ellipse"):
            for a1, a2 in CONTRASTS:
                cases.append(base(name, a1, a2, 100, 600, 600))
                cases.append(base(name, a1, a2, 100, 600, 600, cusp=False, certify="cert"))
    if tag == "size":
        for name, a1, a2 in (("circle", 10, 1), ("circle", 1000, 1), ("ellipse", 10, 1)):
            for m in SIZES:
                cases.append(base(name, a1, a2, m, max(600, 4 * m), max(600, 4 * m)))
    if tag == "spaces":
        for name, m in (("circle", 200), ("ellipse", 100)):
            for k in SPACES:
                cases.append(base(name, 10, 1, m, k, k, draw=1600))
    if tag == "strong":
        for a1, a2 in CONTRASTS:
            cases.append(base("circle", a1, a2, 100, 600, 600, solver="strong"))
    if tag == "rounding":
        cases.append(base("circle", 10, 1, 400, 2000, 2000))
    if tag == "flowertest":
        for a1, a2 in ((10, 1), (1, 10)):
            cases.append(base("flowertest", a1, a2, 100, 600, 600))
    if tag == "flower":
        for a1, a2 in CONTRASTS:
            cases.append(base("flower", a1, a2, 100, 600, 600))
    if tag == "flowersize":
        for m in (25, 50, 200):
            cases.append(base("flower", 10, 1, m, max(600, 4 * m), max(600, 4 * m)))
    if tag == "trained":
        for name in ("circle", "ellipse", "flower"):
            cases.append(base(name, 10, 1, 50, 600, 600, solver="trained", steps=100))
    if tag in ("seeds1", "seeds2"):
        name = "circle" if tag == "seeds1" else "ellipse"
        for seed in SEEDS:
            cases.append(base(name, 10, 1, 100, 600, 600, seed=seed))
    return cases


def quadrature_study():
    cfg = base("circle", 10, 1, 200, 800, 800)
    ex, model, _ = build(cfg)
    est = np.abs(F.float_integrals(ex, model))
    est[1] = max(est[1], 1e-3 * np.sqrt(est[0] * est[2]))
    rows = []
    for n, big_n in ((6, 16), (8, 24), (12, 36), (16, 48), (20, 64), (24, 80), (28, 96), (32, 112), (36, 128),
                     (40, 144), (44, 160), (48, 176)):
        out = Certifier(ex, model, mode="cert", rtol=1e-10, workers=WORKERS).run(fixed=(n, big_n), est=est)
        rows.append(dict(n=n, N=big_n, nodes=out["nodes"], I_lo=out["I_lo"], I_hi=out["I_hi"],
                         remainder=out["remainder"], radius=out["radius"], sums=out["sums"]))
        print("quad", n, big_n, out["remainder"][0], flush=True)
        with open(os.path.join(OUT, "quadrature.json"), "w") as fh:
            json.dump(dict(cfg=cfg, rows=rows, est=[float(x) for x in est]), fh)


def density_maps():
    cfg = base("ellipse", 10, 1, 100, 600, 600)
    ex, model, _ = build(cfg)
    k = ex.consts(False)
    out = {}
    for region in (0, 1):
        cl = Cloud(ex.geom, region, 90, 360, shift=0.0)
        a = k.a[region]
        ux, uy = F.primal_gradient(ex, k, cl, model["w"], model["b"], model["c"])
        t1, t2 = ex.flux_p(cl.pt, k)
        sx, sy = F.flux_gradient(cl, model["v"], model["e"], model["alpha"])
        u, ex_x, ex_y = ex.exact(cl.pt, region, k)
        b0, _, _ = F.primal_block(cl, model["w"], model["b"])
        uh = ex.lift(cl.pt, k)[0] + b0 @ model["c"]
        out[str(region)] = dict(x=cl.x.tolist(), y=cl.y.tolist(), u=np.asarray(u).tolist(), uh=uh.tolist(),
                                err=(a * ((ux - ex_x) ** 2 + (uy - ex_y) ** 2)).tolist(),
                                ind=(((t1 + sy - a * ux) ** 2 + (t2 - sx - a * uy) ** 2) / a).tolist(),
                                fx=(a * ex_x * np.ones_like(cl.x)).tolist(), fy=(a * ex_y * np.ones_like(cl.x)).tolist(),
                                shape=[90, 360])
    with open(os.path.join(OUT, "density.json"), "w") as fh:
        json.dump(dict(cfg=cfg, maps=out), fh)


def flower_field():
    cfg = base("flower", 10, 1, 100, 600, 600)
    ex, model, _ = build(cfg)
    k = ex.consts(False)
    out = {}
    share = np.zeros(4)
    for region in (0, 1):
        cl = Cloud(ex.geom, region, 90, 360, shift=0.0)
        a = k.a[region]
        ux, uy = F.primal_gradient(ex, k, cl, model["w"], model["b"], model["c"])
        t1, t2 = ex.flux_p(cl.pt, k)
        sx, sy = F.flux_gradient(cl, model["v"], model["e"], model["alpha"])
        b0, _, _ = F.primal_block(cl, model["w"], model["b"])
        uh = ex.lift(cl.pt, k)[0] + b0 @ model["c"]
        ind = ((t1 + sy - a * ux) ** 2 + (t2 - sx - a * uy) ** 2) / a
        near = np.abs(cl.sphi) < 0.03
        share += [np.sum(cl.w[near] * ind[near]), np.sum(cl.w * ind), np.sum(cl.w[near]), np.sum(cl.w)]
        out[str(region)] = dict(x=cl.x.tolist(), y=cl.y.tolist(), uh=uh.tolist(), ind=ind.tolist(), shape=[90, 360])
    with open(os.path.join(OUT, "flower_field.json"), "w") as fh:
        json.dump(dict(cfg=cfg, maps=out, band=0.03, band_share=float(share[0] / share[1]),
                       band_area=float(share[2] / share[3])), fh)


def identity_check():
    out = {}
    for name in ("circle", "ellipse"):
        cfg = base(name, 10, 1, 100, 600, 600)
        ex, model, _ = build(cfg)
        k = ex.consts(False)
        tot = np.zeros(3)
        for region in (0, 1):
            cl = Cloud(ex.geom, region, 80, 320, shift=0.0)
            a = k.a[region]
            ux, uy = F.primal_gradient(ex, k, cl, model["w"], model["b"], model["c"])
            t1, t2 = ex.flux_p(cl.pt, k)
            sx, sy = F.flux_gradient(cl, model["v"], model["e"], model["alpha"])
            _, ex_x, ex_y = ex.exact(cl.pt, region, k)
            tau1, tau2 = t1 + sy, t2 - sx
            tot[0] += np.sum(cl.w * ((tau1 - a * ux) ** 2 + (tau2 - a * uy) ** 2) / a)
            tot[1] += np.sum(cl.w * a * ((ux - ex_x) ** 2 + (uy - ex_y) ** 2))
            tot[2] += np.sum(cl.w * ((tau1 - a * ex_x) ** 2 + (tau2 - a * ex_y) ** 2) / a)
        out[name] = dict(upper=float(tot[0]), error=float(tot[1]), gap=float(tot[2]),
                         defect=float((tot[0] - tot[1] - tot[2]) / tot[0]))
        print("identity", name, out[name], flush=True)
    with open(os.path.join(OUT, "identity.json"), "w") as fh:
        json.dump(out, fh)


def rounding_study():
    cfg = base("circle", 10, 1, 400, 2000, 2000)
    rec = run_case(cfg)
    ex, model, _ = build(cfg)
    run = rec["cert"]["cert"]
    mid = [0.5 * (lo + hi) for lo, hi in zip(run["I_lo"], run["I_hi"])]
    rows = []
    for ns, nt, shift in ((60, 240, 0.0), (60, 240, 0.37), (90, 360, 0.0)):
        val = F.float_integrals(ex, model, ns=ns, nt=nt, shift=shift)
        rows.append(dict(ns=ns, nt=nt, shift=shift, dev=[float(val[i] / mid[i] - 1.0) for i in range(3)],
                         dev_lo=float(val[1] / math.sqrt(val[2]) / rec["cert"]["eta_lo"] - 1.0)))
        print("rounding", rows[-1], flush=True)
    with open(os.path.join(OUT, "rounding.json"), "w") as fh:
        json.dump(dict(cfg=cfg, rows=rows), fh)


if __name__ == "__main__":
    os.makedirs(os.path.join(OUT, "cases"), exist_ok=True)
    tags = sys.argv[1:] or ALL_TAGS
    print("results folder:", os.path.abspath(OUT), flush=True)
    print("machine:", MACHINE, flush=True)
    if not sys.argv[1:]:
        print(" running all experiments",
              flush=True)
    for tag in tags:
        print("== " + tag, flush=True)
        if tag == "quadrature":
            quadrature_study()
            continue
        if tag == "density":
            density_maps()
            continue
        if tag == "identity":
            identity_check()
            continue
        if tag == "roundoff":
            rounding_study()
            continue
        if tag == "flowerfield":
            flower_field()
            continue
        for cfg in plan(tag):
            t0 = time.perf_counter()
            rec = run_case(cfg)
            line = dict(cfg)
            fl = rec["float"]
            if "err" in fl:
                msg = "err=%.3e up=%.6f lo=%.6f res=%.1f" % (fl["err"], fl["eta_up"] / fl["err"], fl["eta_lo"] / fl["err"], fl["eta_res"] / fl["err"])
            else:
                msg = "app=%.6f up=%.3e lo=%.3e res=%.3e" % (fl["app"], fl["eta_up"], fl["eta_lo"], fl["eta_res"])
            if "cert" in rec:
                msg += " | cert up=%.9e lo=%.9e" % (rec["cert"]["eta_up"], rec["cert"]["eta_lo"])
                if "err_hi" in rec["cert"]:
                    msg += " err=[%.9e, %.9e]" % (rec["cert"]["err_lo"], rec["cert"]["err_hi"])
            print(tag, line, msg, "(%.0fs)" % (time.perf_counter() - t0), flush=True)
