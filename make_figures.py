import os
import sys
import json
import glob
import numpy as np
from decimal import Decimal
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, LogNorm, BoundaryNorm, Normalize
from matplotlib.lines import Line2D
from matplotlib.ticker import NullFormatter, NullLocator
from matplotlib import patheffects
from geometry import Pt
from examples import CircleExample, EllipseExample, FlowerExample

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE) if os.path.basename(HERE).lower() == "code" else HERE
RES = os.path.join(ROOT, "results")
FIG = os.path.join(ROOT, "figs")

BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
INK, INK2, MUTED = "#0b0b0b", "#52514e", "#898781"
GRID, AXIS, SURFACE = "#e1e0d9", "#c3c2b7", "#ffffff"
SEQ = ["#f4f8fe", "#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"]
DIV = ["#0d366b", "#104281", "#1c5cab", "#2a78d6", "#6da7ec", "#9ec5f4", "#cde2fb", "#f0efec",
       "#fed4d0", "#f8aaa3", "#ee7e77", "#d2383a", "#a72528", "#7e1519", "#681014"]
CMAP_SEQ = LinearSegmentedColormap.from_list("seq_blue", SEQ)
CMAP_DIV = LinearSegmentedColormap.from_list("div_blue_red", DIV)
WIDTH = 6.6

plt.rcParams.update({
    "font.family": "STIXGeneral", "mathtext.fontset": "stix", "font.size": 8.5,
    "axes.labelsize": 9, "axes.titlesize": 9, "xtick.labelsize": 8, "ytick.labelsize": 8,
    "legend.fontsize": 8, "axes.edgecolor": AXIS, "axes.linewidth": 0.7, "axes.labelcolor": INK,
    "text.color": INK, "xtick.color": AXIS, "ytick.color": AXIS, "xtick.labelcolor": INK2,
    "ytick.labelcolor": INK2, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.5, "grid.linestyle": "-",
    "axes.axisbelow": True, "lines.linewidth": 1.5, "lines.markersize": 5.5,
    "lines.markeredgecolor": SURFACE, "lines.markeredgewidth": 0.8, "legend.frameon": False,
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "pdf.fonttype": 42, "xtick.minor.visible": False, "ytick.minor.visible": False,
    "xtick.major.size": 3, "ytick.major.size": 3, "xtick.major.width": 0.7, "ytick.major.width": 0.7,
})


def load_cases():
    out = []
    for path in sorted(glob.glob(os.path.join(RES, "cases", "*.json"))):
        with open(path) as fh:
            out.append(json.load(fh))
    return out


def pick(cases, **want):
    hits = []
    for rec in cases:
        cfg = rec["cfg"]
        keys = set(cfg) - {"example", "a1", "a2", "M", "K", "KL"}
        if all(cfg.get(k) == v for k, v in want.items()) and keys == set(want) - {"example", "a1", "a2", "M", "K", "KL"}:
            hits.append(rec)
    if len(hits) != 1:
        raise KeyError(str(want) + " matched %d records" % len(hits))
    return hits[0]


def panel_label(ax, text, x=0.0, y=1.04):
    ax.text(x, y, text, transform=ax.transAxes, ha="left", va="bottom", fontsize=9, color=INK)


def strip_minor(ax):
    for axis in (ax.xaxis, ax.yaxis):
        axis.set_minor_locator(NullLocator())
        axis.set_minor_formatter(NullFormatter())


def save(fig, name):
    os.makedirs(FIG, exist_ok=True)
    fig.savefig(os.path.join(FIG, name + ".pdf"), dpi=400)
    fig.savefig(os.path.join(FIG, name + ".png"), dpi=200)
    plt.close(fig)


def exact_field(ex, x, y):
    k = ex.consts(False)
    pt = Pt(x, y)
    inside = ex.geom.phi(x, y) < 0.0
    with np.errstate(all="ignore"):
        u_in = ex.exact(pt, 0, k)[0] * np.ones_like(x)
        u_out = ex.exact(pt, 1, k)[0] * np.ones_like(x)
    u = np.where(inside, u_in, u_out)
    u[x * x + y * y > 1.0] = np.nan
    return u, k


def stream_function(ex, k, x, y):
    e1, e2 = ex.field
    z = x + 1j * y
    inside = ex.geom.phi(x, y) < 0.0
    with np.errstate(all="ignore"):
        gt = z * (1.0 - np.sqrt(1.0 - k.cf2 / (z * z)))
    psi_in = k.a[0] * (e1 * k.in_x * y - e2 * k.in_y * x)
    psi_out = k.a[1] * (e1 * y - e2 * x + ((k.kre + 1j * k.kim) * gt).imag)
    psi = np.where(inside, psi_in, psi_out)
    psi[x * x + y * y > 1.0] = np.nan
    return psi


def interface_curve(ex, n=721):
    th = np.linspace(0.0, 2.0 * np.pi, n)
    rho = ex.geom.curve(ex.geom.angles(th))[0]
    return rho * np.cos(th), rho * np.sin(th)


def draw_domain(ax, ex):
    th = np.linspace(0.0, 2.0 * np.pi, 721)
    ax.plot(np.cos(th), np.sin(th), color=INK, lw=0.9)
    gx, gy = interface_curve(ex)
    ax.plot(gx, gy, color=INK, lw=1.3)
    ax.set_aspect("equal")
    ax.set_xlim(-1.03, 1.03)
    ax.set_ylim(-1.03, 1.03)
    ax.set_axis_off()


def halo_text(ax, x, y, text, **kw):
    obj = ax.text(x, y, text, ha="center", va="center", fontsize=9, **kw)
    obj.set_path_effects([patheffects.withStroke(linewidth=2.2, foreground=SURFACE)])
    return obj


def fig_problem():
    g = np.linspace(-1.0, 1.0, 801)
    x, y = np.meshgrid(g, g)
    height = 2.5
    fig = plt.figure(figsize=(WIDTH, height))
    side = 0.285
    tall = side * WIDTH / height
    ax1 = fig.add_axes([0.005, 0.17, side, tall])
    ax2 = fig.add_axes([0.325, 0.17, side, tall])
    ax3 = fig.add_axes([0.725, 0.585, 0.26, 0.315])
    ax4 = fig.add_axes([0.725, 0.19, 0.26, 0.315], sharex=ax3)
    for ax, ex, tag in ((ax1, CircleExample(10, 1), "(a) Example 1"), (ax2, EllipseExample(10, 1), "(b) Example 2")):
        u, k = exact_field(ex, x, y)
        top = np.nanmax(np.abs(u))
        levels = np.linspace(-top, top, 22)
        cf = ax.contourf(x, y, u, levels=levels, cmap=CMAP_DIV, norm=BoundaryNorm(levels, CMAP_DIV.N))
        if ex.name == "ellipse":
            psi = stream_function(ex, k, x, y)
            lv = np.linspace(np.nanmin(psi), np.nanmax(psi), 17)[1:-1]
            ax.contour(x, y, psi, levels=lv, colors=INK2, linewidths=0.55, linestyles="-")
        draw_domain(ax, ex)
        ax.text(0.02, 1.0, tag, transform=ax.transAxes, ha="left", va="bottom", fontsize=9)
        pos = ax.get_position()
        cax = fig.add_axes([pos.x0 + 0.04, 0.115, pos.width - 0.08, 0.028])
        tick = np.floor(top * 10) / 10
        cb = fig.colorbar(cf, cax=cax, orientation="horizontal", ticks=[-tick, 0.0, tick])
        cb.outline.set_visible(False)
        cb.ax.tick_params(length=0, labelsize=7.5)
        cax.text(1.04, 0.5, "$u$", transform=cax.transAxes, ha="left", va="center", fontsize=8.5)
        gx, gy = interface_curve(ex)
        halo_text(ax, gx[75] + 0.07, gy[75] + 0.07, "$\\Gamma$")
        halo_text(ax, 0.0, 0.0, "$\\Omega_1$")
        halo_text(ax, -0.6, 0.6, "$\\Omega_2$")
    ex = EllipseExample(10, 1)
    k = ex.consts(False)
    ang = np.pi / 3.0
    r = np.linspace(0.0, 1.0, 1201)[1:]
    xr, yr = r * np.cos(ang), r * np.sin(ang)
    u, _ = exact_field(ex, xr, yr)
    psi = stream_function(ex, k, xr, yr)
    r_gamma = float(ex.geom.curve(ex.geom.angles(np.array([ang])))[0][0])
    for ax, val, lab, col in ((ax3, u, "$u$", BLUE), (ax4, psi, "$\\psi^{\\star}$", ORANGE)):
        ax.axvline(r_gamma, color=MUTED, lw=0.8, ls=(0, (3, 2)))
        ax.plot(r, val, color=col)
        ax.set_ylabel(lab, rotation=0, labelpad=7, va="center")
        ax.set_xlim(0.0, 1.0)
        ax.set_xticks([0.0, 0.25, 0.5, 0.75, 1.0])
        ax.set_xticklabels(["0", "0.25", "0.5", "0.75", "1"])
        ax.margins(y=0.14)
    ax3.tick_params(labelbottom=False)
    ax4.set_xlabel("radius $r$ along the ray $\\vartheta=\\pi/3$")
    ax3.annotate("$\\Gamma$", (r_gamma, 1.0), xycoords=("data", "axes fraction"), xytext=(-4, -2),
                 textcoords="offset points", ha="right", va="top", fontsize=9)
    ax3.text(0.0, 1.07, "(c) Example 2: kinks across $\\Gamma$", transform=ax3.transAxes, ha="left", va="bottom",
             fontsize=9)
    save(fig, "fig_problem")


def chart_fields(data, keys):
    fields = {}
    for key in keys:
        fields[key] = []
        for region in ("0", "1"):
            m = data["maps"][region]
            shp = tuple(m["shape"])
            arr = [np.array(m[name]).reshape(shp) for name in ("x", "y", key)]
            fields[key].append([np.concatenate([a, a[:, :1]], axis=1) for a in arr])
    return fields


def fig_flower():
    with open(os.path.join(RES, "flower_field.json")) as fh:
        data = json.load(fh)
    ex = FlowerExample(data["cfg"]["a1"], data["cfg"]["a2"])
    fields = chart_fields(data, ("uh", "ind"))
    height = 2.3
    fig = plt.figure(figsize=(WIDTH, height))
    side = 0.33
    tall = side * WIDTH / height
    ax1 = fig.add_axes([0.0, 0.015, side, tall * 0.88])
    ax2 = fig.add_axes([0.5, 0.015, side, tall * 0.88])
    top = max(np.max(np.abs(f[2])) for f in fields["uh"])
    tick = np.floor(top * 10) / 10
    norm = Normalize(vmin=-top, vmax=top)
    for xx, yy, val in fields["uh"]:
        mesh1 = ax1.pcolormesh(xx, yy, val, cmap=CMAP_DIV, norm=norm, shading="gouraud", rasterized=True)
    xs = np.concatenate([f[0].ravel() for f in fields["uh"]])
    ys = np.concatenate([f[1].ravel() for f in fields["uh"]])
    vs = np.concatenate([f[2].ravel() for f in fields["uh"]])
    ax1.tricontour(xs, ys, vs, levels=np.linspace(-tick, tick, 11), colors=INK2, linewidths=0.45, linestyles="-")
    draw_domain(ax1, ex)
    ax1.text(0.02, 1.0, "(a) approximation $u_\\theta$", transform=ax1.transAxes, ha="left", va="bottom", fontsize=9)
    gx, gy = interface_curve(ex)
    halo_text(ax1, -0.05, -0.02, "$\\Omega_1$")
    halo_text(ax1, -0.66, 0.6, "$\\Omega_2$")
    halo_text(ax1, gx[40] + 0.09, gy[40] + 0.07, "$\\Gamma$")
    pos = ax1.get_position()
    cax = fig.add_axes([pos.x1 + 0.015, pos.y0 + 0.14, 0.011, pos.height - 0.28])
    cb = fig.colorbar(mesh1, cax=cax, ticks=[-tick, 0.0, tick])
    cb.outline.set_visible(False)
    cb.ax.tick_params(length=2, labelsize=7.5)
    top = max(np.max(f[2]) for f in fields["ind"])
    top = 10.0 ** np.ceil(np.log10(top))
    low = top * 1e-5
    lnorm = LogNorm(vmin=low, vmax=top)
    for xx, yy, val in fields["ind"]:
        mesh2 = ax2.pcolormesh(xx, yy, np.maximum(val, low), cmap=CMAP_SEQ, norm=lnorm, shading="gouraud",
                               rasterized=True)
    draw_domain(ax2, ex)
    ax2.text(0.02, 1.0, "(b) certificate density", transform=ax2.transAxes, ha="left", va="bottom", fontsize=9)
    pos = ax2.get_position()
    cax = fig.add_axes([pos.x1 + 0.015, pos.y0 + 0.14, 0.011, pos.height - 0.28])
    cb = fig.colorbar(mesh2, cax=cax)
    cb.outline.set_visible(False)
    cb.ax.minorticks_off()
    cb.ax.tick_params(length=2, labelsize=7.5)
    save(fig, "fig_flower")


def fig_density():
    with open(os.path.join(RES, "density.json")) as fh:
        data = json.load(fh)
    ex = EllipseExample(data["cfg"]["a1"], data["cfg"]["a2"])
    fields = {}
    for key in ("err", "ind"):
        fields[key] = []
        for region in ("0", "1"):
            m = data["maps"][region]
            shp = tuple(m["shape"])
            arr = [np.array(m[name]).reshape(shp) for name in ("x", "y", key)]
            fields[key].append([np.concatenate([a, a[:, :1]], axis=1) for a in arr])
    top = max(np.max(f[2]) for f in fields["err"] + fields["ind"])
    top = 10.0 ** np.ceil(np.log10(top))
    low = top * 1e-5
    norm = LogNorm(vmin=low, vmax=top)
    height = 2.35
    fig = plt.figure(figsize=(WIDTH, height))
    side = 0.285
    tall = side * WIDTH / height
    axes = [fig.add_axes([0.005, 0.07, side, tall]), fig.add_axes([0.3, 0.07, side, tall])]
    cax = fig.add_axes([0.6, 0.2, 0.011, 0.54])
    ax3 = fig.add_axes([0.745, 0.2, 0.24, 0.24 * WIDTH / height])
    tags = ("(a) error density", "(b) certificate density")
    for ax, key, tag in zip(axes, ("err", "ind"), tags):
        for xx, yy, val in fields[key]:
            mesh = ax.pcolormesh(xx, yy, np.maximum(val, low), cmap=CMAP_SEQ, norm=norm, shading="gouraud",
                                 rasterized=True)
        draw_domain(ax, ex)
        ax.text(0.02, 1.0, tag, transform=ax.transAxes, ha="left", va="bottom", fontsize=9)
    cb = fig.colorbar(mesh, cax=cax)
    cb.outline.set_visible(False)
    cb.ax.minorticks_off()
    cb.ax.tick_params(length=2, labelsize=7.5)
    e = np.concatenate([f[2][:, :-1].ravel() for f in fields["err"]])
    i = np.concatenate([f[2][:, :-1].ravel() for f in fields["ind"]])
    lo, hi = low * 0.1, top
    keep = (e > lo) & (i > lo)
    ax3.hexbin(e[keep], i[keep], gridsize=44, xscale="log", yscale="log", cmap=CMAP_SEQ, bins="log", mincnt=1,
               linewidths=0.0, extent=(np.log10(lo), np.log10(hi), np.log10(lo), np.log10(hi)))
    ax3.plot([lo, hi], [lo, hi], color=INK, lw=0.8, ls=(0, (4, 2)))
    ax3.set_xlim(lo, hi)
    ax3.set_ylim(lo, hi)
    ticks = [10.0 ** p for p in range(int(np.log10(top)) - 5, int(np.log10(top)) + 1, 2)]
    strip_minor(ax3)
    ax3.set_xticks(ticks)
    ax3.set_yticks(ticks)
    ax3.set_xlabel("error density")
    ax3.set_ylabel("certificate density", labelpad=2)
    ax3.text(0.0, 1.03, "(c) pointwise comparison", transform=ax3.transAxes, ha="left", va="bottom", fontsize=9)
    ax3.annotate("identity", (lo * 40, lo * 40), xytext=(7, -10), textcoords="offset points", fontsize=8, color=INK2)
    save(fig, "fig_density")


CONTRASTS = [(1, 10000), (1, 1000), (1, 100), (1, 10), (10, 1), (100, 1), (1000, 1), (10000, 1)]


def fig_contrast(cases):
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 2.75), sharey=True)
    fig.subplots_adjust(left=0.09, right=0.985, bottom=0.16, top=0.82, wspace=0.08)
    series = (("flux potential with interface feature (proposed)", BLUE, "o"),
              ("flux potential without interface feature", ORANGE, "s"),
              ("strong-residual bound $\\eta_{\\mathrm{res}}$", AQUA, "^"))
    for ax, name, tag in zip(axes, ("circle", "ellipse"), ("(a) Example 1", "(b) Example 2")):
        xs, rows = [], [[], [], []]
        for a1, a2 in CONTRASTS:
            full = pick(cases, example=name, a1=a1, a2=a2, M=100, K=600, KL=600)
            plain = pick(cases, example=name, a1=a1, a2=a2, M=100, K=600, KL=600, cusp=False, certify="cert")
            err = full["cert"]["err_lo"]
            xs.append(a1 / a2)
            rows[0].append(full["cert"]["eta_up"] / err - 1.0)
            rows[1].append(plain["cert"]["eta_up"] / err - 1.0)
            rows[2].append(full["float"]["eta_res"] / err - 1.0)
        for (lab, col, mk), val in zip(series, rows):
            ax.plot(xs, val, color=col, marker=mk, label=lab)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xticks([1e-4, 1e-2, 1e0, 1e2, 1e4])
        strip_minor(ax)
        ax.set_xlabel("contrast $a_1/a_2$")
        panel_label(ax, tag, y=1.02)
    axes[0].set_ylabel("overestimation $\\eta/|||u-u_\\theta|||-1$")
    axes[0].set_ylim(2e-8, 1e4)
    axes[0].set_yticks([1e-6, 1e-4, 1e-2, 1e0, 1e2, 1e4])
    handles = [Line2D([], [], color=c, marker=m, label=l) for l, c, m in series]
    fig.legend(handles=handles, loc="upper center", ncol=3, bbox_to_anchor=(0.535, 1.0), columnspacing=1.6,
               handlelength=1.8)
    save(fig, "fig_contrast")


SIZES = [25, 50, 100, 200, 400]
VIOLET = "#7b5cc4"
SIZE_SETS = (("circle", 10, 1, "Example 1, $a_1/a_2=10$", BLUE, "o", SIZES),
             ("circle", 1000, 1, "Example 1, $a_1/a_2=10^3$", ORANGE, "s", SIZES),
             ("ellipse", 10, 1, "Example 2, $a_1/a_2=10$", AQUA, "^", SIZES),
             ("flower", 10, 1, "Example 3, $a_1/a_2=10$", VIOLET, "D", SIZES[:4]))


def fig_size(cases):
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 2.9))
    fig.subplots_adjust(left=0.09, right=0.985, bottom=0.15, top=0.78, wspace=0.27)
    for name, a1, a2, lab, col, mk, sizes in SIZE_SETS:
        rel_up, gap = [], []
        for m in sizes:
            kk = max(600, 4 * m)
            rec = pick(cases, example=name, a1=a1, a2=a2, M=m, K=kk, KL=kk)["cert"]
            if "norm_lo" in rec:
                rel_up.append(rec["eta_up"] / rec["norm_lo"])
            else:
                rel_up.append(rec["eta_up"] / (rec["app_lo"] - rec["eta_up"]))
            gap.append(rec["eta_up"] / rec["eta_lo"] - 1.0)
        axes[0].plot(sizes, rel_up, color=col, marker=mk, label=lab)
        axes[1].plot(sizes, gap, color=col, marker=mk, label=lab)
    for ax in axes:
        ax.set_xscale("log")
        ax.set_yscale("log")
        strip_minor(ax)
        ax.set_xticks(SIZES)
        ax.set_xticklabels([str(m) for m in SIZES])
        ax.set_xlabel("number of neurons $M$")
    axes[0].set_ylabel("certified bound for $|||u-u_\\theta|||/|||u|||$")
    axes[1].set_ylabel("certified gap $\\bar\\eta^{+}/\\bar\\eta^{-}-1$")
    panel_label(axes[0], "(a) relative energy error", y=1.02)
    panel_label(axes[1], "(b) width of the certified enclosure", y=1.02)
    handles = [Line2D([], [], color=c, marker=m, label=l) for _, _, _, l, c, m, _ in SIZE_SETS]
    fig.legend(handles=handles, loc="upper center", ncol=2, bbox_to_anchor=(0.535, 1.0), columnspacing=2.4,
               handlelength=1.8)
    save(fig, "fig_size")


SPACES = [25, 50, 100, 200, 400, 800, 1600]


def fig_spaces(cases):
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 2.75), sharey=True)
    fig.subplots_adjust(left=0.09, right=0.985, bottom=0.16, top=0.82, wspace=0.08)
    series = (("upper bound: $\\bar\\eta^{+}/|||u-u_\\theta|||-1$", BLUE, "o"),
              ("lower bound: $1-\\bar\\eta^{-}/|||u-u_\\theta|||$", ORANGE, "s"))
    for ax, name, m, tag in zip(axes, ("circle", "ellipse"), (200, 100),
                                ("(a) Example 1, $M=200$", "(b) Example 2, $M=100$")):
        up, lo = [], []
        for kk in SPACES:
            rec = pick(cases, example=name, a1=10, a2=1, M=m, K=kk, KL=kk, draw=1600)["cert"]
            up.append(rec["eta_up"] / rec["err_lo"] - 1.0)
            lo.append(1.0 - rec["eta_lo"] / rec["err_hi"])
        ax.plot(SPACES, up, color=BLUE, marker="o")
        ax.plot(SPACES, lo, color=ORANGE, marker="s")
        ax.set_xscale("log")
        ax.set_yscale("log")
        strip_minor(ax)
        ax.set_xticks(SPACES)
        ax.set_xticklabels([str(v) for v in SPACES])
        ax.set_xlabel("dimension $K=L$ of the certificate spaces")
        panel_label(ax, tag, y=1.02)
    axes[0].set_ylabel("relative gap to the error")
    handles = [Line2D([], [], color=c, marker=m, label=l) for l, c, m in series]
    fig.legend(handles=handles, loc="upper center", ncol=2, bbox_to_anchor=(0.535, 1.0), columnspacing=2.0,
               handlelength=1.8)
    save(fig, "fig_spaces")


def fig_quadrature(cases):
    with open(os.path.join(RES, "quadrature.json")) as fh:
        data = json.load(fh)
    rows = data["rows"]
    nodes = np.array([r["nodes"] for r in rows])
    sums = [[Decimal(v) for v in r["sums"][:3]] for r in rows]
    ref = sums[-1]
    rem = np.array([r["remainder"][:3] for r in rows])
    obs = np.array([[float(abs(q - t) / abs(t)) for q, t in zip(row, ref)] for row in sums])
    keep = obs[:, 0] > 1e-25
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 2.75))
    fig.subplots_adjust(left=0.09, right=0.985, bottom=0.16, top=0.9, wspace=0.27)
    ax = axes[0]
    ax.plot(nodes, rem[:, 0] / float(ref[0]), color=BLUE, marker="o", label="certified remainder bound")
    ax.plot(nodes[keep], obs[keep, 0], color=ORANGE, marker="s", label="observed quadrature error")
    ax.axhline(1e-10, color=MUTED, lw=0.8, ls=(0, (3, 2)))
    ax.annotate("tolerance $\\varepsilon=10^{-10}$", (nodes[-1], 1e-10), xytext=(0, -4), textcoords="offset points",
                fontsize=8, color=INK2, ha="right", va="top")
    ax.set_yscale("log")
    strip_minor(ax)
    ax.set_yticks([10.0 ** k for k in range(-20, 21, 10)])
    ax.set_ylim(1e-26, 1e21)
    ax.set_xlabel("number of quadrature nodes")
    ax.set_ylabel("error of $I_1$ relative to $I_1$")
    ax.legend(loc="upper right")
    panel_label(ax, "(a) certified quadrature", y=1.02)
    ax = axes[1]
    pts = {"up": ([], []), "lo": ([], [])}
    for rec in cases:
        if rec["cfg"].get("certify", "full") != "full" or "err_lo" not in rec["cert"]:
            continue
        fl, ce = rec["float"], rec["cert"]
        pts["up"][0].append(ce["eta_up"] / ce["err_lo"] - 1.0)
        pts["up"][1].append(abs(fl["eta_up"] / ce["eta_up"] - 1.0))
        pts["lo"][0].append(1.0 - ce["eta_lo"] / ce["err_hi"])
        pts["lo"][1].append(abs(fl["eta_lo"] / ce["eta_lo"] - 1.0))
    lim = (1e-10, 1e2)
    ax.plot(lim, lim, color=INK, lw=0.8, ls=(0, (4, 2)))
    ax.plot(pts["up"][0], pts["up"][1], ls="none", color=BLUE, marker="o", label="upper bound")
    ax.plot(pts["lo"][0], pts["lo"][1], ls="none", color=ORANGE, marker="s", label="lower bound")
    ax.set_xscale("log")
    ax.set_yscale("log")
    strip_minor(ax)
    ax.set_xlim(*lim)
    ax.set_ylim(1e-13, 1e-4)
    ax.set_xticks([1e-10, 1e-8, 1e-6, 1e-4, 1e-2, 1e0, 1e2])
    ax.set_yticks([1e-12, 1e-10, 1e-8, 1e-6, 1e-4])
    ax.set_xlabel("relative gap between certified bound and error")
    ax.set_ylabel("deviation of the double-precision value")
    ax.legend(loc="upper right")
    ax.annotate("deviation = gap", (1e-5, 1e-5), xytext=(-8, 1), textcoords="offset points", fontsize=8, color=INK2,
                ha="right", va="bottom")
    panel_label(ax, "(b) uncertified evaluation", y=1.02)
    save(fig, "fig_quadrature")


if __name__ == "__main__":
    todo = sys.argv[1:] or ["problem", "density", "flower", "contrast", "size", "spaces", "quadrature"]
    cases = load_cases()
    for name in todo:
        try:
            if name == "problem":
                fig_problem()
            elif name == "density":
                fig_density()
            elif name == "flower":
                fig_flower()
            else:
                globals()["fig_" + name](cases)
        except (KeyError, FileNotFoundError):
            continue
