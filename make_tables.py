import os
import json
import glob
import math
from decimal import Decimal, ROUND_FLOOR, ROUND_CEILING, ROUND_HALF_EVEN

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE) if os.path.basename(HERE).lower() == "code" else HERE
RES = os.path.join(ROOT, "results")
CONTRASTS = [(1, 10000), (1, 1000), (1, 100), (1, 10), (10, 1), (100, 1), (1000, 1), (10000, 1)]
SIZES = [25, 50, 100, 200, 400]
SPACES = [25, 50, 100, 200, 400, 800, 1600]
EXTRA = {"example", "a1", "a2", "M", "K", "KL"}


def load_cases():
    out = []
    for path in sorted(glob.glob(os.path.join(RES, "cases", "*.json"))):
        with open(path) as fh:
            out.append(json.load(fh))
    return out


def pick(cases, **want):
    hits = [rec for rec in cases if rec["cfg"] == want]
    if len(hits) != 1:
        raise KeyError(str(want) + " matched %d records" % len(hits))
    return hits[0]


def digits(x, n, mode):
    d = Decimal(x)
    if d == 0:
        return "0"
    q = Decimal(1).scaleb(d.adjusted() - n + 1)
    return format(d.quantize(q, rounding=mode), "f")


def sci(x, n=2):
    d = Decimal(x)
    if d == 0:
        return "$0$"
    e = d.adjusted()
    m = (d.scaleb(-e)).quantize(Decimal(1).scaleb(1 - n), rounding=ROUND_HALF_EVEN)
    if m >= 10:
        m = (m / 10).quantize(Decimal(1).scaleb(1 - n))
        e += 1
    return "$%s\\times10^{%d}$" % (format(m, "f"), e)


def sci_up(x, n=2):
    d = Decimal(x)
    e = d.adjusted()
    m = (d.scaleb(-e)).quantize(Decimal(1).scaleb(1 - n), rounding=ROUND_CEILING)
    if m >= 10:
        m = (m / 10).quantize(Decimal(1).scaleb(1 - n), rounding=ROUND_CEILING)
        e += 1
    return "$%s\\times10^{%d}$" % (format(m, "f"), e)


def power(a1, a2):
    r = Decimal(a1) / Decimal(a2)
    return "$10^{%d}$" % r.adjusted()


def table_contrast(cases):
    lines = []
    for name in ("circle", "ellipse"):
        for a1, a2 in CONTRASTS:
            rec = pick(cases, example=name, a1=a1, a2=a2, M=100, K=600, KL=600)
            c = rec["cert"]
            run = c["cert"]
            rel = 100.0 * c["err_hi"] / c["norm_lo"]
            row = [power(a1, a2), "%.2f" % rel, digits(c["eta_lo"], 10, ROUND_FLOOR),
                   digits(0.5 * (c["err_lo"] + c["err_hi"]), 10, ROUND_HALF_EVEN),
                   digits(c["eta_up"], 10, ROUND_CEILING), sci_up(c["eta_up"] / c["err_lo"] - 1.0),
                   sci_up(1.0 - c["eta_lo"] / c["err_hi"]), "%d" % run["nodes"],
                   "%.0f" % (run["time_analysis"] + run["time_nodes"])]
            lines.append(" & ".join(row) + "\\\\")
        lines.append("\\hline")
    return "\n".join(lines)


def table_training(cases):
    lines = []
    for a1, a2 in CONTRASTS:
        rec = pick(cases, example="circle", a1=a1, a2=a2, M=100, K=600, KL=600, solver="strong")
        ref = pick(cases, example="circle", a1=a1, a2=a2, M=100, K=600, KL=600)
        c = rec["cert"]
        row = [power(a1, a2), "%.2f" % (100.0 * ref["cert"]["err_hi"] / ref["cert"]["norm_lo"]),
               "%.2f" % (100.0 * c["err_hi"] / c["norm_lo"]), sci_up(c["eta_up"] / c["err_lo"] - 1.0),
               sci_up(1.0 - c["eta_lo"] / c["err_hi"]), "%.0f" % (rec["float"]["eta_res"] / c["err_lo"])]
        lines.append(" & ".join(row) + "\\\\")
    return "\n".join(lines)


FLOWER_CONTRASTS = CONTRASTS
FLOWER_SIZES = [25, 50, 100, 200]
COST_SETS = (("circle", "1", (25, 100, 400)), ("ellipse", "2", (25, 100, 400)), ("flower", "3", (25, 100, 200)))


def rel_bound(c):
    return c["eta_up"] / (c["app_lo"] - c["eta_up"])


def table_flower(cases):
    lines = []
    for a1, a2 in FLOWER_CONTRASTS:
        rec = pick(cases, example="flower", a1=a1, a2=a2, M=100, K=600, KL=600)
        c = rec["cert"]
        run = c["cert"]
        row = [power(a1, a2), format(Decimal(100.0 * rel_bound(c)).quantize(Decimal("0.01"), rounding=ROUND_CEILING), "f"),
               digits(c["eta_lo"], 6, ROUND_FLOOR),
               digits(c["eta_up"], 6, ROUND_CEILING), sci_up(c["eta_up"] / c["eta_lo"] - 1.0),
               "%.0f" % (rec["float"]["eta_res"] / c["eta_up"]), "%d" % run["nodes"],
               "%.0f" % (run["time_analysis"] + run["time_nodes"])]
        lines.append(" & ".join(row) + "\\\\")
    return "\n".join(lines)


def signed(x, n=2):
    d = Decimal(x)
    if d == 0:
        return "$0$"
    neg = d < 0
    d = abs(d)
    e = d.adjusted()
    m = d.scaleb(-e).quantize(Decimal(1).scaleb(1 - n), rounding=ROUND_HALF_EVEN)
    if m >= 10:
        m = (m / 10).quantize(Decimal(1).scaleb(1 - n))
        e += 1
    return "$%s%s\\times10^{%d}$" % ("-" if neg else "", format(m, "f"), e)


def quadrature_rows(cases):
    with open(os.path.join(RES, "quadrature.json")) as fh:
        data = json.load(fh)
    rec = pick(cases, **data["cfg"])
    c = rec["cert"]
    lo, hi = Decimal(c["err_lo"]), Decimal(c["err_hi"])
    mid = (lo + hi) / 2
    rows = []
    for r in data["rows"]:
        s = [Decimal(v) for v in r["sums"][:3]]
        up = s[0].sqrt()
        low = s[1] / s[2].sqrt()
        if up >= hi and low <= lo:
            ok = True
        elif up < lo or low > hi:
            ok = False
        else:
            raise ValueError("undecided row")
        rows.append(dict(n=r["n"], N=r["N"], nodes=r["nodes"], up=up / mid - 1, lo=1 - low / mid, ok=ok))
    return rows, rec


def table_quadrature(cases):
    rows, rec = quadrature_rows(cases)
    lines = []
    for r in rows[:6]:
        lines.append(" & ".join(["$%d\\times%d$" % (r["n"], r["N"]), "%d" % r["nodes"], signed(r["up"]), signed(r["lo"]),
                                 "yes" if r["ok"] else "no"]) + "\\\\")
    c = rec["cert"]
    run = c["cert"]
    per = ", ".join("$%d\\times%d$" % (p["n"], p["N"]) for p in run["panels"])
    lines.append("\\hline")
    lines.append(" & ".join([per, "%d" % run["nodes"], sci_up(c["eta_up"] / c["err_lo"] - 1.0),
                             sci_up(1.0 - c["eta_lo"] / c["err_hi"]), "proved"]) + "\\\\")
    return "\n".join(lines)


def lsq_time(rec):
    t = rec["times"]
    return t["solve"] + t["flux"] + t["lower"] + t.get("train", 0.0)


def table_cost(cases):
    lines = []
    for name, tag, sizes in COST_SETS:
        for m in sizes:
            kk = max(600, 4 * m)
            rec = pick(cases, example=name, a1=10, a2=1, M=m, K=kk, KL=kk)
            run = rec["cert"]["cert"]
            unit = 1e6 * run["time_nodes"] / (run["nodes"] * (m + 2 * kk))
            lines.append(" & ".join([tag, "%d" % m, "%d" % kk, "%d" % run["nodes"], "%.1f" % lsq_time(rec),
                                     "%.1f" % run["time_analysis"], "%.0f" % run["time_nodes"], "%.2f" % unit]) + "\\\\")
        lines.append("\\hline")
    return "\n".join(lines[:-1])


def spread(vals):
    vals = sorted(vals)
    return [vals[0], vals[len(vals) // 2] if len(vals) % 2 else 0.5 * (vals[len(vals) // 2 - 1] + vals[len(vals) // 2]), vals[-1]]


def summary_new(cases):
    out = {}
    exact = [r for r in cases if "err_lo" in r.get("cert", {})]
    out["exact_cases"] = len(exact)
    out["consistent"] = all(r["cert"]["eta_lo"] <= r["cert"]["err_hi"] and r["cert"]["err_lo"] <= r["cert"]["eta_up"] for r in exact)
    strict = [r for r in exact if not (r["cert"]["eta_lo"] <= r["cert"]["err_lo"] and r["cert"]["err_hi"] <= r["cert"]["eta_up"])]
    out["not_strict"] = [(r["cfg"], r["cert"]["eta_up"] / r["cert"]["err_hi"] - 1, r["cert"]["eta_lo"] / r["cert"]["err_lo"] - 1) for r in strict]
    dev_up = [abs(r["float"]["eta_up"] / r["cert"]["eta_up"] - 1.0) for r in exact]
    dev_lo = [abs(r["float"]["eta_lo"] / r["cert"]["eta_lo"] - 1.0) for r in exact]
    out["dev_up_max"] = max(dev_up)
    out["dev_lo_max"] = max(dev_lo)
    share = [abs(r["float"]["eta_lo"] / r["cert"]["eta_lo"] - 1.0) / max(1.0 - r["cert"]["eta_lo"] / r["cert"]["err_hi"], 1e-300) for r in exact]
    out["lo_share_max"] = sorted(share)[-3:]
    out["wrong_side"] = [r["cfg"] for r in exact if r["float"]["eta_up"] < r["cert"]["err_lo"] or r["float"]["eta_lo"] > r["cert"]["err_hi"]]
    for name in ("circle", "ellipse"):
        sel = [r for r in exact if r["cfg"]["example"] == name and r["cfg"]["a1"] == 10 and r["cfg"]["M"] == 100
               and r["cfg"]["K"] == 600 and set(r["cfg"]) <= EXTRA | {"seed"}]
        out[name + "_seeds"] = len(sel)
        out[name + "_seed_rel"] = spread([100.0 * r["cert"]["err_hi"] / r["cert"]["norm_lo"] for r in sel])
        out[name + "_seed_up"] = spread([r["cert"]["eta_up"] / r["cert"]["err_lo"] - 1.0 for r in sel])
        out[name + "_seed_lo"] = spread([1.0 - r["cert"]["eta_lo"] / r["cert"]["err_hi"] for r in sel])
        out[name + "_seed_res"] = spread([r["float"]["eta_res"] / r["cert"]["err_lo"] for r in sel])
        out[name + "_seed_time"] = spread([r["cert"]["cert"]["time_analysis"] + r["cert"]["cert"]["time_nodes"] for r in sel])
    for name in ("circle", "ellipse", "flower"):
        try:
            rec = pick(cases, example=name, a1=10, a2=1, M=50, K=600, KL=600, solver="trained", steps=100)
            ref = pick(cases, example=name, a1=10, a2=1, M=50, K=600, KL=600)
        except KeyError:
            continue
        c, c0 = rec["cert"], ref["cert"]
        run = c["cert"]
        item = dict(steps=rec["times"].get("train_steps"), train=rec["times"].get("train"), nodes=run["nodes"],
                    time=run["time_analysis"] + run["time_nodes"], width=c["eta_up"] / c["eta_lo"] - 1.0,
                    strip=[p["width"] for p in run["panels"]], rho=[p["rho"] for p in run["panels"]])
        if "err_lo" in c:
            item.update(rel0=100.0 * c0["err_hi"] / c0["norm_lo"], rel=100.0 * c["err_hi"] / c["norm_lo"],
                        up=c["eta_up"] / c["err_lo"] - 1.0, lo=1.0 - c["eta_lo"] / c["err_hi"])
        else:
            item.update(rel0=100.0 * rel_bound(c0), rel=100.0 * rel_bound(c))
        out["trained_" + name] = item
    fl = []
    for a1, a2 in FLOWER_CONTRASTS:
        try:
            rec = pick(cases, example="flower", a1=a1, a2=a2, M=100, K=600, KL=600)
        except KeyError:
            continue
        c = rec["cert"]
        fl.append((a1, a2, 100.0 * rel_bound(c), c["eta_up"] / c["eta_lo"] - 1.0, rec["float"]["eta_res"] / c["eta_up"],
                   c["cert"]["nodes"], [(p["n"], p["N"], round(p["rho"], 2), round(p["width"], 3)) for p in c["cert"]["panels"]]))
    out["flower"] = fl
    fs = []
    for m in FLOWER_SIZES:
        kk = max(600, 4 * m)
        try:
            rec = pick(cases, example="flower", a1=10, a2=1, M=m, K=kk, KL=kk)
        except KeyError:
            continue
        c = rec["cert"]
        fs.append((m, 100.0 * rel_bound(c), c["eta_up"] / c["eta_lo"] - 1.0))
    out["flower_sizes"] = fs
    tests = [r for r in exact if r["cfg"]["example"] == "flowertest"]
    out["flowertest"] = [(r["cfg"]["a1"], r["cfg"]["a2"], 100.0 * r["cert"]["err_hi"] / r["cert"]["norm_lo"],
                          r["cert"]["eta_up"] / r["cert"]["err_lo"] - 1.0, 1.0 - r["cert"]["eta_lo"] / r["cert"]["err_hi"],
                          r["cert"]["err_hi"] / r["cert"]["err_lo"] - 1.0) for r in tests]
    rows, _ = quadrature_rows(cases)
    out["quadrature_rows"] = [(r["nodes"], float(r["up"]), float(r["lo"]), r["ok"]) for r in rows[:6]]
    return out


def sig(x, n, mode):
    d = Decimal(x)
    e = d.adjusted()
    m = d.scaleb(-e).quantize(Decimal(1).scaleb(1 - n), rounding=mode)
    if m >= 10:
        m = (m / 10).quantize(Decimal(1).scaleb(1 - n), rounding=mode)
        e += 1
    return m, e


def num(x, n=2, mode=ROUND_HALF_EVEN, delim="$"):
    m, e = sig(x, n, mode)
    if -2 <= e <= 0:
        body = format(m.scaleb(e).normalize(), "f")
        if len(body.replace("0.", "").lstrip("0")) < n:
            body = format(m.scaleb(e), "f")
    elif 0 < e < 4:
        body = format(m.scaleb(e).quantize(Decimal(1)) if e >= n - 1 else m.scaleb(e), "f")
    else:
        body = "%s\\times10^{%d}" % (format(m, "f"), e)
    return delim + body + delim if delim == "$" else "\\(" + body + "\\)"


def factor(x, delim="$"):
    if x < 1000:
        body = "%d" % int(Decimal(x).quantize(Decimal(1), rounding=ROUND_HALF_EVEN))
        return delim + body + delim if delim == "$" else "\\(" + body + "\\)"
    return num(x, 2, ROUND_HALF_EVEN, delim)


def pct(x, mode=ROUND_HALF_EVEN, places=2, delim="$"):
    d = Decimal(x).quantize(Decimal(1).scaleb(-places), rounding=mode)
    body = format(d, "f") + "\\%"
    return delim + body + delim if delim == "$" else "\\(" + body + "\\)"


def between(lo, hi, fmt):
    return fmt(lo, ROUND_FLOOR) + " and " + fmt(hi, ROUND_CEILING)


def default_runs(cases, name):
    return [pick(cases, example=name, a1=a1, a2=a2, M=100, K=600, KL=600) for a1, a2 in CONTRASTS]


def numbers(cases):
    out = {}
    width = []
    res = []
    tmax = 0.0
    for name in ("circle", "ellipse", "flower"):
        for rec in default_runs(cases, name):
            c = rec["cert"]
            width.append(c["eta_up"] / c["eta_lo"] - 1.0)
            res.append(rec["float"]["eta_res"] / (c["err_lo"] if "err_lo" in c else c["eta_up"]))
            tmax = max(tmax, c["cert"]["time_analysis"] + c["cert"]["time_nodes"])
    out["ABSWIDTH"] = pct(100.0 * max(width), ROUND_CEILING, 2, "(")
    out["CONC_WIDTH"] = pct(100.0 * max(width), ROUND_CEILING, 2)
    out["ABSRES"] = factor(min(res), "(") + " and " + factor(max(res), "(")
    out["CONC_RES"] = factor(min(res)) + " and " + factor(max(res))
    out["CONC_TMAX"] = "$%d$" % int(math.ceil(tmax))
    out["INTRO_COEF"] = num(max(r["float"]["coef"][1] for r in cases), 2, ROUND_CEILING)
    for name, tag in (("circle", "1"), ("ellipse", "2")):
        sel = [r for r in cases if r["cfg"]["example"] == name and r["cfg"]["a1"] == 10 and r["cfg"]["M"] == 100
               and r["cfg"]["K"] == 600 and set(r["cfg"]) <= EXTRA | {"seed"} and "err_lo" in r["cert"]]
        assert len(sel) == 10, (name, len(sel))
        rel = [100.0 * r["cert"]["err_hi"] / r["cert"]["norm_lo"] for r in sel]
        up = [r["cert"]["eta_up"] / r["cert"]["err_lo"] - 1.0 for r in sel]
        lo = [1.0 - r["cert"]["eta_lo"] / r["cert"]["err_hi"] for r in sel]
        assert all(r["cert"]["eta_lo"] <= r["cert"]["err_lo"] and r["cert"]["err_hi"] <= r["cert"]["eta_up"] for r in sel)
        out["SEED_REL" + tag] = between(min(rel), max(rel), lambda x, m: pct(x, m))
        out["SEED_UP" + tag] = between(min(up), max(up), lambda x, m: num(x, 2, m))
        out["SEED_LO" + tag] = between(min(lo), max(lo), lambda x, m: num(x, 2, m))
    tests = sorted([r for r in cases if r["cfg"]["example"] == "flowertest"], key=lambda r: -r["cfg"]["a1"])
    out["FT_REL"] = " and ".join(pct(100.0 * r["cert"]["err_hi"] / r["cert"]["norm_lo"]) for r in tests)
    out["FT_LO"] = num(max(1.0 - r["cert"]["eta_lo"] / r["cert"]["err_hi"] for r in tests), 2, ROUND_CEILING)
    fl = default_runs(cases, "flower")
    w = [r["cert"]["eta_up"] / r["cert"]["eta_lo"] - 1.0 for r in fl]
    rb = [100.0 * rel_bound(r["cert"]) for r in fl]
    rr = [r["float"]["eta_res"] / r["cert"]["eta_up"] for r in fl]
    nodes = [r["cert"]["cert"]["nodes"] for r in fl]
    out["FL_WIDTH"] = between(min(w), max(w), lambda x, m: num(x, 2, m))
    out["FL_REL"] = between(min(rb), max(rb), lambda x, m: pct(x, m))
    out["FL_RES"] = factor(min(rr)) + " and " + factor(max(rr))
    out["FL_NODES"] = "$%s$--$%s\\times10^{4}$" % (format(Decimal(min(nodes)).scaleb(-4).quantize(Decimal("0.1"), rounding=ROUND_FLOOR), "f"),
                                                    format(Decimal(max(nodes)).scaleb(-4).quantize(Decimal("0.1"), rounding=ROUND_CEILING), "f"))
    gam_f = [p["width"] for r in fl for p in r["cert"]["cert"]["panels"]]
    rho_f = [p["rho"] for r in fl for p in r["cert"]["cert"]["panels"]]
    gam_e = [p["width"] for r in default_runs(cases, "ellipse") for p in r["cert"]["cert"]["panels"]]
    out["FL_GAMMA"] = format(Decimal(min(gam_f)).quantize(Decimal("0.001"), rounding=ROUND_FLOOR), "f")
    out["ELL_GAMMA"] = "$%s$" % format(Decimal(min(gam_e)).quantize(Decimal("0.01"), rounding=ROUND_FLOOR), "f")
    out["CR_FLOWER"] = "$\\rho\\in[%s,%s]$ and $\\gamma\\in[%s,%s]$" % (
        format(Decimal(min(rho_f)).quantize(Decimal("0.1"), rounding=ROUND_FLOOR), "f"),
        format(Decimal(max(rho_f)).quantize(Decimal("0.1"), rounding=ROUND_CEILING), "f"),
        format(Decimal(min(gam_f)).quantize(Decimal("0.001"), rounding=ROUND_FLOOR), "f"),
        format(Decimal(max(gam_f)).quantize(Decimal("0.01"), rounding=ROUND_CEILING), "f"))
    out["CR_FLN"] = "$%d$" % max(p["N"] for r in fl for p in r["cert"]["cert"]["panels"])
    with open(os.path.join(RES, "flower_field.json")) as fh:
        field = json.load(fh)
    out["FL_BAND"] = "$%s$" % format(Decimal(field["band"]), "f")
    out["FL_SHARE"] = "$%d\\%%$" % int(round(100.0 * field["band_share"]))
    out["FL_AREA"] = "$%d\\%%$" % int(round(100.0 * field["band_area"]))
    fs = []
    for m in FLOWER_SIZES:
        kk = max(600, 4 * m)
        c = pick(cases, example="flower", a1=10, a2=1, M=m, K=kk, KL=kk)["cert"]
        fs.append((100.0 * rel_bound(c), c["eta_up"] / c["eta_lo"] - 1.0))
    out["FS_REL"] = pct(fs[0][0], ROUND_CEILING) + " to " + pct(fs[-1][0], ROUND_CEILING)
    out["FS_WIDTH"] = num(fs[0][1]) + " to " + num(fs[-1][1])
    an, unit, lsq, n1 = [], [], [], []
    for name, tag, sizes in COST_SETS:
        for m in sizes:
            kk = max(600, 4 * m)
            rec = pick(cases, example=name, a1=10, a2=1, M=m, K=kk, KL=kk)
            run = rec["cert"]["cert"]
            an.append(run["time_analysis"])
            unit.append(1e6 * run["time_nodes"] / (run["nodes"] * (m + 2 * kk)))
            lsq.append(lsq_time(rec))
            if name == "circle":
                n1.append(run["nodes"])
    out["CO_AN"] = "$%d$" % int(math.ceil(max(an)))
    out["CO_UNIT"] = "$%s$ and $%s$" % (format(Decimal(min(unit)).quantize(Decimal("0.01"), rounding=ROUND_FLOOR), "f"),
                                         format(Decimal(max(unit)).quantize(Decimal("0.01"), rounding=ROUND_CEILING), "f"))
    out["CO_N1"] = "$%d$ to $%d$" % (n1[0], n1[-1])
    out["CO_LSQ"] = "$%d$" % int(math.ceil(max(lsq)))
    rows, _ = quadrature_rows(cases)
    bad = ["$%d$" % r["nodes"] for r in rows if not r["ok"]]
    out["QU_BAD"] = ", ".join(bad[:-1]) + " and " + bad[-1]
    exact = [r for r in cases if r["cfg"].get("certify", "full") == "full" and "err_lo" in r["cert"]]
    out["RO_RUNS"] = "$%d$" % len(exact)
    out["RO_UP"] = num(max(abs(r["float"]["eta_up"] / r["cert"]["eta_up"] - 1.0) for r in exact), 2, ROUND_CEILING)
    out["RO_LO"] = num(max(abs(r["float"]["eta_lo"] / r["cert"]["eta_lo"] - 1.0) for r in exact))
    tr = {}
    for name in ("circle", "ellipse", "flower"):
        rec = pick(cases, example=name, a1=10, a2=1, M=50, K=600, KL=600, solver="trained", steps=100)
        ref = pick(cases, example=name, a1=10, a2=1, M=50, K=600, KL=600)
        tr[name] = (rec, ref)
    rel = {}
    for name, (rec, ref) in tr.items():
        c, c0 = rec["cert"], ref["cert"]
        if "err_lo" in c:
            rel[name] = (100.0 * c0["err_hi"] / c0["norm_lo"], 100.0 * c["err_hi"] / c["norm_lo"])
        else:
            rel[name] = (100.0 * rel_bound(c0), 100.0 * rel_bound(c))
    out["TR_REL1"] = pct(rel["circle"][0]) + " to " + pct(rel["circle"][1])
    out["TR_REL2"] = pct(rel["ellipse"][0]) + " to " + pct(rel["ellipse"][1])
    out["TR_REL3"] = pct(rel["flower"][0], ROUND_CEILING) + " to " + pct(rel["flower"][1], ROUND_CEILING)
    steps = [rec["times"]["train_steps"] for rec, _ in tr.values()]
    out["TR_STEPS"] = "$%d$" % max(steps)
    tt = [rec["times"]["train"] for rec, _ in tr.values()]
    out["TR_TIME"] = "$%d$ to $%d$" % (int(math.floor(min(tt))), int(math.ceil(max(tt))))
    out["TR_NODES"] = "$%d$, $%d$ and $%d$ instead of $%d$, $%d$ and $%d$ for the random-feature networks with $M=50$" % tuple(
        [tr[n][0]["cert"]["cert"]["nodes"] for n in ("circle", "ellipse", "flower")] +
        [tr[n][1]["cert"]["cert"]["nodes"] for n in ("circle", "ellipse", "flower")])
    cc, ce, cf = tr["circle"][0]["cert"], tr["ellipse"][0]["cert"], tr["flower"][0]["cert"]
    cf0 = tr["flower"][1]["cert"]
    out["TR_UP"] = num(cc["eta_up"] / cc["err_lo"] - 1.0, 2, ROUND_CEILING) + " and " + num(ce["eta_up"] / ce["err_lo"] - 1.0, 2, ROUND_CEILING)
    out["TR_LO"] = num(1.0 - cc["eta_lo"] / cc["err_hi"], 2, ROUND_CEILING) + " and " + num(1.0 - ce["eta_lo"] / ce["err_hi"], 2, ROUND_CEILING)
    out["TR_W3"] = num(cf["eta_up"] / cf["eta_lo"] - 1.0, 2, ROUND_CEILING)
    out["TR_W3REF"] = num(cf0["eta_up"] / cf0["eta_lo"] - 1.0, 2, ROUND_CEILING)
    for name, (rec, _) in tr.items():
        c = rec["cert"]
        if "err_lo" in c:
            assert c["eta_lo"] <= c["err_lo"] and c["err_hi"] <= c["eta_up"]
    return out


def summary(cases):
    full = [r for r in cases if r["cfg"].get("certify", "full") == "full" and "err_lo" in r["cert"]]
    out = {}
    out["cases_full"] = len(full)
    out["max_err_width"] = max(r["cert"]["err_hi"] / r["cert"]["err_lo"] - 1.0 for r in full)
    out["max_coef"] = [max(r["float"]["coef"][i] for r in cases) for i in range(3)]
    base = [r for r in full if set(r["cfg"]) == EXTRA and r["cfg"]["M"] == 100 and r["cfg"]["K"] == 600
            and r["cfg"]["example"] in ("circle", "ellipse")]
    for name in ("circle", "ellipse"):
        sel = [r for r in base if r["cfg"]["example"] == name]
        out[name + "_up"] = [min(r["cert"]["eta_up"] / r["cert"]["err_lo"] - 1.0 for r in sel),
                             max(r["cert"]["eta_up"] / r["cert"]["err_lo"] - 1.0 for r in sel)]
        out[name + "_lo"] = [min(1.0 - r["cert"]["eta_lo"] / r["cert"]["err_hi"] for r in sel),
                             max(1.0 - r["cert"]["eta_lo"] / r["cert"]["err_hi"] for r in sel)]
        out[name + "_res"] = [min(r["float"]["eta_res"] / r["cert"]["err_lo"] for r in sel),
                              max(r["float"]["eta_res"] / r["cert"]["err_lo"] for r in sel)]
        out[name + "_time"] = [min(r["cert"]["cert"]["time_analysis"] + r["cert"]["cert"]["time_nodes"] for r in sel),
                               max(r["cert"]["cert"]["time_analysis"] + r["cert"]["cert"]["time_nodes"] for r in sel)]
        out[name + "_nodes"] = [min(r["cert"]["cert"]["nodes"] for r in sel), max(r["cert"]["cert"]["nodes"] for r in sel)]
        out[name + "_lsq"] = max(sum(r["times"].values()) for r in sel)
        plain = [r for r in cases if r["cfg"].get("cusp") is False and r["cfg"]["example"] == name]
        sel = [r for r in sel if "seed" not in r["cfg"]]
        ratios = []
        for r in plain:
            twin = pick(cases, **{k: v for k, v in r["cfg"].items() if k in EXTRA})
            ratios.append(r["cert"]["eta_up"] / twin["cert"]["err_lo"])
        out[name + "_plain"] = [min(ratios), max(ratios)] if ratios else None
        crude = []
        for r in sel:
            run = r["cert"]["cert"]
            for pan in run["panels"]:
                for i in range(3):
                    crude.append(max(pan["m_gauss"][i], pan["m_trap"][i]) / max(abs(run["I_hi"][i]), 1e-300))
        out[name + "_crude"] = [min(crude), max(crude)]
        out[name + "_radius"] = max(max(r["cert"]["cert"]["radius"][i] / abs(r["cert"]["cert"]["I_hi"][i]) for i in range(3))
                                    for r in sel)
    return out


if __name__ == "__main__":
    cases = load_cases()
    os.makedirs(RES, exist_ok=True)
    lines = []

    def emit(*items):
        text = " ".join(str(item) for item in items)
        print(text)
        lines.append(text)

    emit("cases found:", len(cases), "in", os.path.abspath(RES))
    parts = {}
    for key in ("contrast", "training", "flower", "quadrature", "cost"):
        try:
            parts[key] = globals()["table_" + key](cases)
        except (KeyError, ValueError, FileNotFoundError) as exc:
            parts[key] = "missing " + str(exc)
    with open(os.path.join(RES, "tables.txt"), "w") as fh:
        for key, val in parts.items():
            fh.write("%% " + key + "\n" + val + "\n\n")
    for func in (summary, summary_new):
        try:
            for key, val in func(cases).items():
                emit(key, val)
        except (KeyError, ValueError, FileNotFoundError, IndexError, ZeroDivisionError) as exc:
            emit(func.__name__, "incomplete:", exc)
    try:
        vals = numbers(cases)
    except (KeyError, AssertionError, ValueError, FileNotFoundError, IndexError, ZeroDivisionError) as exc:
        emit("numbers incomplete:", exc)
    else:
        with open(os.path.join(RES, "numbers.json"), "w") as fh:
            json.dump(vals, fh, indent=1)
        for key, val in vals.items():
            emit(key, "=", val)
    machines = sorted({json.dumps(rec.get("machine", {}), sort_keys=True) for rec in cases})
    for item in machines:
        emit("machine:", item)
    with open(os.path.join(RES, "summary.txt"), "w") as fh:
        fh.write("\n".join(lines) + "\n")
