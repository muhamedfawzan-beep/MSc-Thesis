"""Recreate the Chapter 5 results of the thesis and dump every number to results.json.

Models follow the thesis text (Section 4.6): 1/7 power law, Hagen-Poiseuille, eccentric displaced
profile, superposed Lamb-Oseen vortex pair, Womersley, and a streaming profile from the harmonic
correlation S = 2 Re[conj(u1) . grad w1]. Where the thesis leaves a parameter unstated, the value
used here is named in the comment beside it.

Run:  python make_figures.py      (numpy, scipy, matplotlib; a few minutes on CPU)
"""
import json, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle
from numpy.polynomial.legendre import leggauss
from scipy.interpolate import BarycentricInterpolator
from scipy.integrate import cumulative_trapezoid
from scipy.special import jv
from ufm_core import (gauss_chebyshev2, chord_average, Q_meter, Q_true, Q_axisym,
                      power_law, eccentric_power_law, womersley, U)

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fig")
os.makedirs(OUT, exist_ok=True)
RES = {}

INK, SLATE, GRID = "#1c2833", "#6d7d8c", "#dfe5ea"
AMBER, INDIGO, TEAL, ROSE = "#c46d12", "#4650b0", "#0d7f86", "#b03a5b"
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 10.5, "axes.edgecolor": SLATE,
    "axes.labelcolor": INK, "xtick.color": SLATE, "ytick.color": SLATE, "text.color": INK,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.7, "axes.spines.top": False,
    "axes.spines.right": False, "axes.titlesize": 11.5, "axes.titleweight": "bold",
    "axes.titlelocation": "left", "legend.frameon": False, "figure.dpi": 100,
    "savefig.dpi": 170, "savefig.bbox": "tight", "savefig.facecolor": "white",
})

def save(fig, name):
    fig.savefig(os.path.join(OUT, name + ".png"))
    plt.close(fig)

def disc(ax, paths=4, label=True, heights=None, color=AMBER):
    ax.add_patch(Circle((0, 0), 1, fill=False, ec=INK, lw=1.4))
    yh = gauss_chebyshev2(paths)[0] if heights is None else heights
    for y in yh:
        L = np.sqrt(1 - y * y)
        ax.plot([-L, L], [y, y], color=color, lw=1.6)
        if label:
            ax.text(L + 0.04, y, f"{y:+.3f}", va="center", fontsize=8.5, color=color)
    ax.set_aspect("equal"); ax.set_xlim(-1.08, 1.32); ax.set_ylim(-1.08, 1.08)
    ax.axis("off")

def grid_field(f, N=301):
    x = np.linspace(-1, 1, N); X, Y = np.meshgrid(x, x)
    Z = f(X, Y).astype(float)
    Z[X ** 2 + Y ** 2 > 1] = np.nan
    return X, Y, Z

def avg(fn, heights, n=300, p=7):
    return np.array([chord_average(fn, y, n, p) for y in heights])

Q17 = 2 * np.pi * 49 / 120          # exact Q of (1 - r)^(1/7)
f17 = power_law(7)
yh4, w4 = gauss_chebyshev2(4); yh8, w8 = gauss_chebyshev2(8)

# ============================================================ 1. geometry and the rule (Ch. 2)
fig, (a, b) = plt.subplots(1, 2, figsize=(10, 4.2), gridspec_kw={"width_ratios": [1, 1.35]})
X, Y, Z = grid_field(f17)
a.contourf(X, Y, Z, levels=20, cmap="Blues", alpha=0.85)
disc(a)
a.set_title("Four chords at the roots of U₄")
yy = np.linspace(-1, 1, 400)
b.fill_between(yy, np.sqrt(1 - yy ** 2), color=GRID, alpha=0.8, lw=0)
b.plot(yy, np.sqrt(1 - yy ** 2), color=INK, lw=1.3, label="chord-length weight √(1−ŷ²)")
for n, c in ((4, AMBER), (8, INDIGO)):
    yh, wq = gauss_chebyshev2(n)
    b.vlines(yh, 0, wq, color=c, lw=3 if n == 4 else 1.6, alpha=0.9, label=f"{n}-path weights wᵢ")
for y, w in zip(yh4[:2], w4[:2]):
    b.text(y, w + 0.03, f"w = {w:.3f}", ha="center", fontsize=8.5, color=AMBER)
b.set_xlabel("normalised path height  ŷ = y/R"); b.set_ylim(0, 1.08)
b.set_title("The weight is the chord length; Gauss fixes the nodes")
b.legend(loc="upper right", fontsize=8.5)
save(fig, "01_geometry")
RES["nodes4"] = yh4.tolist(); RES["weights4"] = w4.tolist()

# ============================================================ 2. Section 5.1: convergence
ns = np.arange(2, 33)
conv = {}
fig, (ax, bx) = plt.subplots(1, 2, figsize=(12, 4.3), gridspec_kw={"width_ratios": [1.25, 1]})
for m, c in ((5, ROSE), (7, AMBER), (10, INDIGO)):
    f = power_law(m); qt = 2 * np.pi * m * m / ((m + 1) * (2 * m + 1))
    e = np.array([abs(Q_meter(f, n)[0] / qt - 1) for n in ns]); conv[m] = e
    ax.loglog(ns, 100 * e, "o-", ms=3.2, color=c, lw=1.3, label=f"power law 1/{m}")
g = lambda x, y: np.exp(-3 * (x * x + y * y)) - np.exp(-3.0)
qg = Q_true(g)
eg = np.array([abs(Q_meter(g, n)[0] / qg - 1) for n in ns]); eg[eg < 1e-12] = np.nan
ax.loglog(ns, 100 * eg, "s-", ms=3, color=TEAL, lw=1.2, label="smooth (Gaussian) profile")
ax.loglog(ns, 100 * conv[7][2] * (ns / 4.0) ** -(3 + 2 / 7), ":", color=SLATE, lw=1, label="slope −(3 + 2/m), m = 7")
ax.axhline(0.5, color=TEAL, lw=0.8, ls="--"); ax.text(20, 0.62, "±0.5% band", color=TEAL, fontsize=8.5)
for n in (4, 8):
    ax.annotate(f"{100*conv[7][n-2]:.3f}%", (n, 100 * conv[7][n - 2]), xytext=(6, 8),
                textcoords="offset points", fontsize=9, color=AMBER, weight="bold")
ax.set_ylim(1e-11, 30); ax.set_xlabel("number of paths n"); ax.set_ylabel("|flow-rate error|  (%)")
ax.set_title("Path count: algebraic at the wall"); ax.legend(fontsize=8.3, loc="lower left")
RES["table_5_1"] = {n: 100 * (Q_meter(f17, n)[0] / Q17 - 1) for n in (4, 6, 8, 10)}
e_m = [100 * (Q_meter(power_law(m), 4)[0] / (2 * np.pi * m * m / ((m + 1) * (2 * m + 1))) - 1) for m in range(6, 11)]
RES["m6_10_spread_pts"] = max(e_m) - min(e_m)
RES["path_conv_slope_17"] = float(np.polyfit(np.log(ns[6:]), np.log(conv[7][6:]), 1)[0])
# chord integration with plain Gauss-Legendre (the thesis' training rule), 4 paths
def Qm_plain(f, n, N):
    yh, wq = gauss_chebyshev2(n); s, w = leggauss(N); out = 0
    for y, wi in zip(yh, wq):
        L = np.sqrt(1 - y * y); out += wi * 0.5 * np.sum(w * f(L * s, np.full_like(s, y)))
    return 2 * out
ref = Q_meter(f17, 4, n=2000)[0]
Ns = np.array([8, 12, 16, 24, 32, 48, 64, 96, 128, 256, 512])
ce = np.array([abs(Qm_plain(f17, 4, N) - ref) / ref for N in Ns])
sl = np.polyfit(np.log(Ns[3:]), np.log(ce[3:]), 1)[0]
RES["chord_rate"] = float(sl); RES["chord_err_64"] = float(ce[list(Ns).index(64)]); RES["chord_err_48"] = float(ce[list(Ns).index(48)])
bx.loglog(Ns, ce, "o-", color=INDIGO, ms=3.5, lw=1.6, label="plain Gauss–Legendre per chord")
bx.loglog(Ns, ce[6] * (Ns / 64.0) ** -2.28, ":", color=SLATE, label="thesis rate n^−2.28")
bx.axvline(48, color=TEAL, lw=0.8, ls="--"); bx.text(50, ce[0] * 0.6, "48 (training)", color=TEAL, fontsize=8.5)
bx.annotate(f"{ce[6]:.1e} at 64", (64, ce[6]), xytext=(8, 8), textcoords="offset points", fontsize=9, color=INDIGO, weight="bold")
bx.set_xlabel("Gauss–Legendre nodes per chord"); bx.set_ylabel("relative integration error")
bx.set_title(f"Chord nodes: measured slope {sl:.2f}"); bx.legend(fontsize=8.3, loc="lower left")
save(fig, "02_convergence")

# ============================================================ 3. Section 5.2: laminar prior collapses
Qm, vb = Q_meter(f17, 4)
p = (2 / 3) * (1 - yh4 ** 2)
c = vb @ p / (p @ p); Qfit = c * np.pi / 2
r = np.linspace(0, 1, 400)
truth = (1 - r) ** (1 / 7); par = c * (1 - r ** 2)
rl2_area = np.sqrt(np.trapezoid((par - truth) ** 2 * r, r) / np.trapezoid(truth ** 2 * r, r))
rl2_line = np.sqrt(np.trapezoid((par - truth) ** 2, r) / np.trapezoid(truth ** 2, r))
cb = np.trapezoid(truth * (1 - r ** 2) * r, r) / np.trapezoid((1 - r ** 2) ** 2 * r, r)
coll = {}
for n in (4, 6, 8, 10):
    yh, wq = gauss_chebyshev2(n); qm, v = Q_meter(f17, n); pp = (2 / 3) * (1 - yh ** 2)
    coll[n] = float(abs((v @ pp / (pp @ pp)) * np.pi / 2 - qm))
RES["laminar"] = {"collapse_by_paths": coll, "centreline": float(c), "relL2_area": float(rl2_area),
                  "relL2_line": float(rl2_line), "weights_over_parabola": (w4 / p).tolist()}
fig, (a, b) = plt.subplots(1, 2, figsize=(10, 4.0), gridspec_kw={"width_ratios": [1.4, 1]})
a.plot(r, truth, color=INK, lw=2, label="truth: (1 − r)^(1/7)")
a.plot(r, par, color=TEAL, lw=2, label=f"laminar-prior fit, centreline {c:.2f}")
a.plot(r, cb * (1 - r ** 2), color=TEAL, lw=1, ls="--", label="best possible parabola")
a.set_xlabel("r / R"); a.set_ylabel("w / w_centre"); a.set_ylim(0, 1.75)
a.set_title("The fit matches Q, not the shape"); a.legend(fontsize=8.5, loc="lower left")
b.semilogy(list(coll.keys()), [max(v, 1e-17) for v in coll.values()], "o", color=TEAL, ms=9)
b.axhline(2.2e-16, color=SLATE, lw=0.8, ls=":"); b.text(4, 3e-16, "double-precision ε", color=SLATE, fontsize=8.5)
b.set_ylim(1e-17, 1e-13); b.set_xticks([4, 6, 8, 10]); b.set_xlabel("paths"); b.set_ylabel("|Q_fit − Q_meter|")
b.set_title("Same estimator at every path count")
save(fig, "03_laminar_prior")

# ============================================================ 4. Section 5.4: null-space family
gU = lambda x, y: f17(x, y) * U(4, y)                 # wall-vanishing radial factor times U4
_, vnull = Q_meter(gU, 4)
qU = Q_true(gU)
eps = np.linspace(-0.2, 0.8, 101)                     # keeps w = f17 (1 + eps U4) non-negative
fam = 100 * (Qm / (Q17 + eps * qU) - 1)
RES["null"] = {"path_averages_max": float(np.abs(vnull).max()), "Q_ratio": float(qU / Q17),
               "eps_for_0p56": float(np.interp(0.56, fam, eps)), "err_range": [float(fam.min()), float(fam.max())]}
fig, axs = plt.subplots(1, 3, figsize=(13.2, 4.0), gridspec_kw={"width_ratios": [1, 1.2, 1.2]})
X, Y, Z = grid_field(gU)
lim = np.nanmax(np.abs(Z))
axs[0].contourf(X, Y, Z, levels=np.linspace(-lim, lim, 25), cmap="PuOr_r"); disc(axs[0], label=False)
axs[0].set_title("(1 − r)^(1/7) · U₄(ŷ)")
yy = np.linspace(-0.999, 0.999, 500)
cav = np.array([chord_average(gU, y, 300) for y in yy])
axs[1].plot(yy, cav, color=INDIGO, lw=1.8, label="chord average")
axs[1].plot(yh4, vnull, "o", color=AMBER, ms=8, label="what the 4 paths see")
axs[1].axhline(0, color=SLATE, lw=0.7)
axs[1].set_xlabel("ŷ"); axs[1].set_title(f"Every path reads |v̄| < {max(np.abs(vnull).max(),1e-16):.0e}"); axs[1].legend(fontsize=8.5)
axs[2].plot(eps, fam, color=AMBER, lw=2)
axs[2].axhspan(-0.5, 0.5, color=TEAL, alpha=0.07); axs[2].axhline(0.5, color=TEAL, lw=0.8, ls="--")
axs[2].axhline(0.56, color=ROSE, lw=0.8, ls=":"); axs[2].text(-0.18, 0.61, "thesis: up to 0.56%", color=ROSE, fontsize=8.5)
axs[2].set_xlabel("family amplitude ε  (w = w₁/₇ + ε·field)"); axs[2].set_ylabel("meter flow-rate error (%)")
axs[2].set_title("Same readings, different Q")
fig.subplots_adjust(wspace=0.38)
save(fig, "04_blind_spot")

# ============================================================ 5. Section 5.3: asymmetry
ds = np.linspace(0, 0.6, 25)
disp = {k: [] for k in ("par4", "par8", "perp4", "perp8")}
for d in ds:
    for lab, dx, dy in (("par", d, 0), ("perp", 0, d)):
        g = eccentric_power_law(7, dx, dy); qt = Q_true(g)
        disp[lab + "4"].append(100 * (Q_meter(g, 4)[0] / qt - 1))
        disp[lab + "8"].append(100 * (Q_meter(g, 8)[0] / qt - 1))
i3 = int(np.argmin(abs(ds - 0.3)))
RES["displaced"] = {k: v[i3] for k, v in disp.items()}
RES["displaced"]["peak_perp4_delta"] = float(ds[int(np.argmax(disp["perp4"]))])
RES["displaced"]["parallel_reading_change_max"] = float(max(abs(Q_meter(eccentric_power_law(7, d, 0), 4)[0] - Qm) for d in (0.1, 0.3, 0.5)))
RES["dipole"] = {f"{ax_}_{e}": 100 * (Q_meter(lambda x, y, e=e, ax_=ax_: f17(x, y) * (1 + e * (x if ax_ == "x" else y)), 4)[0] / Q17 - 1)
                 for ax_ in ("x", "y") for e in (0.1, 0.5, 0.9)}
fig, (a, b) = plt.subplots(1, 2, figsize=(10, 4.2), gridspec_kw={"width_ratios": [1, 1.35]})
X, Y, Z = grid_field(eccentric_power_law(7, 0, 0.3))
a.contourf(X, Y, Z, levels=20, cmap="Blues"); disc(a, label=False)
a.plot(0, 0.3, "x", color=ROSE, ms=9, mew=2)
a.set_title("Peak moved 0.3R across the paths")
b.plot(ds, disp["perp4"], "-", color=AMBER, lw=2, label="perpendicular, 4 paths")
b.plot(ds, disp["perp8"], "-", color=INDIGO, lw=2, label="perpendicular, 8 paths")
b.plot(ds, disp["par4"], "--", color=AMBER, lw=1.3, label="parallel, 4 paths")
b.plot(ds, disp["par8"], "--", color=INDIGO, lw=1.3, label="parallel, 8 paths")
b.axvline(0.3, color=SLATE, lw=0.8, ls=":")
b.annotate(f"+{disp['perp4'][i3]:.3f}%", (0.3, disp["perp4"][i3]), xytext=(8, 4), textcoords="offset points",
           color=AMBER, weight="bold", fontsize=9)
b.set_xlabel("displacement δ / R"); b.set_ylabel("flow-rate error (%)")
b.set_title("Parallel moves are invisible; perpendicular peaks, then falls")
b.legend(fontsize=8.5)
save(fig, "05_displaced")

# ============================================================ 6. Section 5.5: swirl, Lamb-Oseen Dean pair
Y0, RC = 0.45, 0.30          # not stated in the thesis; this round pair reproduces 8.77% and 17.3 deg together
def lamb_oseen_pair(x, y, y0=Y0, rc=RC):
    ux = 0; uy = 0
    for yv, s in ((y0, 1), (-y0, -1)):
        dy = y - yv; r2 = x * x + dy * dy
        k = s * (1 - np.exp(-r2 / rc ** 2)) / np.where(r2 > 0, r2, 1) / (2 * np.pi)
        ux = ux - k * dy; uy = uy + k * x
    return ux, uy
ux_unit = lambda x, y: lamb_oseen_pair(x, y)[0]
b4 = avg(f17, yh4); b8 = avg(f17, yh8)
u4 = avg(ux_unit, yh4, p=1); u8 = avg(ux_unit, yh8, p=1)
s4 = 2 * w4 @ u4; s8 = 2 * w8 @ u8
base4 = 100 * (Qm / Q17 - 1)
Ng = 501; xg = np.linspace(-1, 1, Ng); Xg, Yg = np.meshgrid(xg, xg); Mg = Xg ** 2 + Yg ** 2 < 1
spd = np.hypot(*lamb_oseen_pair(Xg[Mg], Yg[Mg])); wloc = f17(Xg[Mg], Yg[Mg])
q99 = np.percentile(spd / wloc, 99)                    # tan(swirl angle) = Gamma * q99
def gamma_for_angle(deg): return np.tan(np.radians(deg)) / q99
def err(G, tanphi=1.0, n=4):
    if n == 4: return 100 * ((2 * w4 @ (b4 + tanphi * G * u4)) / Q17 - 1)
    return 100 * ((2 * w8 @ (b8 + tanphi * G * u8)) / Q17 - 1)
def crossed(G, h2=None):
    h2 = yh4 if h2 is None else h2
    dn = avg(lambda x, y: f17(x, y) - G * ux_unit(x, y), h2, p=1)
    return 100 * ((w4 @ (b4 + G * u4 + dn)) / Q17 - 1)
thesis_52 = [(3.6, 1.97), (7.1, 3.83), (10.6, 5.68), (17.3, 9.39), (26.5, 15.14)]
G17 = gamma_for_angle(17.3)
Xs, Ys = np.meshgrid(np.linspace(-1, 1, 201), np.linspace(-1, 1, 201)); Ms = Xs ** 2 + Ys ** 2 <= 1
Us, Vs = lamb_oseen_pair(Xs, Ys); Ws = f17(Xs, Ys)
uth = (-Ys * Us + Xs * Vs) / np.where(np.hypot(Xs, Ys) > 0, np.hypot(Xs, Ys), 1)
swirl_number = float(np.sum((Ws * uth * np.hypot(Xs, Ys))[Ms]) / np.sum((Ws ** 2)[Ms]))
RES["swirl"] = {
    "pair_y0": Y0, "pair_rc": RC,
    "table_5_2": [{"angle": a_, "thesis": t_, "rerun": err(gamma_for_angle(a_))} for a_, t_ in thesis_52],
    "err8_at_17_3": err(G17, n=8), "reduction_8_pct": 100 * (1 - (err(G17, n=8)) / err(G17)),
    "crossed_at_17_3": crossed(G17), "base": base4,
    "offset_2pct": {"heights x0.98": crossed(G17, yh4 * 0.98) - base4, "heights x1.02": crossed(G17, yh4 * 1.02) - base4,
                    "heights +0.02R": crossed(G17, yh4 + 0.02) - base4},
    "slope_30_45_60": [(err(G17, np.tan(np.radians(ph))) - base4) / np.tan(np.radians(ph)) for ph in (30, 45, 60)],
    "net_crossflow_over_Q": float(Q_true(ux_unit, 400, 512, 1) * G17 / Q17),
    "swirl_number_17_3": swirl_number * G17,
    "angle_p99_grid1001_check": None,
    "centred": {}}
xg2 = np.linspace(-1, 1, 1001); X2, Y2 = np.meshgrid(xg2, xg2); M2 = X2 ** 2 + Y2 ** 2 < 1
RES["swirl"]["angle_p99_grid1001_check"] = float(np.degrees(np.arctan(G17 * np.percentile(np.hypot(*lamb_oseen_pair(X2[M2], Y2[M2])) / f17(X2[M2], Y2[M2]), 99))))
def centred(rc):
    if rc is None: return lambda x, y: -y
    return lambda x, y: -y * (1 - np.exp(-(x * x + y * y) / rc ** 2)) / np.where(x * x + y * y > 0, x * x + y * y, 1)
for name, rc in (("solid_body", None), ("lamb_oseen_narrow_rc0.1", 0.1), ("lamb_oseen_wide_rc0.6", 0.6)):
    uf = centred(rc)
    RES["swirl"]["centred"][name] = 100 * ((2 * w4 @ avg(lambda x, y: f17(x, y) + 0.3 * uf(x, y), yh4, p=1)) / Q17 - 1)
# Same pair plus circle-theorem image vortices at R^2/d, so the wall is (nearly) impermeable
def imaged_pair(x, y):
    ux, uy = lamb_oseen_pair(x, y)
    ix, iy = lamb_oseen_pair(x, y, y0=1 / Y0)          # images: opposite sign at 1/y0
    return ux - ix, uy - iy
uxi_unit = lambda x, y: imaged_pair(x, y)[0]
ui4 = avg(uxi_unit, yh4, p=1); ui8 = avg(uxi_unit, yh8, p=1)
q99i = np.percentile(np.hypot(*imaged_pair(X2[M2], Y2[M2])) / f17(X2[M2], Y2[M2]), 99)
def err_img(deg, n=4):
    G = np.tan(np.radians(deg)) / q99i
    if n == 4: return 100 * ((2 * w4 @ (b4 + G * ui4)) / Q17 - 1)
    return 100 * ((2 * w8 @ (b8 + G * ui8)) / Q17 - 1)
thw = np.linspace(0, 2 * np.pi, 721)
def wall_un(fn, G):
    u_, v_ = fn(np.cos(thw), np.sin(thw)); return float(G * np.abs(u_ * np.cos(thw) + v_ * np.sin(thw)).max())
RES["swirl"]["wall_images"] = {"err4_at_17_3": err_img(17.3), "err8_at_17_3": err_img(17.3, 8),
                               "net_crossflow_over_Q": float(Q_true(uxi_unit, 400, 512, 1) * np.tan(np.radians(17.3)) / q99i / Q17),
                               "wall_normal_max": wall_un(imaged_pair, np.tan(np.radians(17.3)) / q99i),
                               "thesis_pair_wall_normal_max": wall_un(lamb_oseen_pair, G17)}
angs = np.linspace(0, 28, 15)
fig, (a, b) = plt.subplots(1, 2, figsize=(10.5, 4.4), gridspec_kw={"width_ratios": [1, 1.4]})
xs = np.linspace(-1, 1, 41); XS, YS = np.meshgrid(xs, xs)
Ux, Uy = lamb_oseen_pair(XS, YS); M = XS ** 2 + YS ** 2 > 0.995; Ux[M] = np.nan; Uy[M] = np.nan
a.streamplot(XS, YS, Ux, Uy, color=np.hypot(Ux, Uy), cmap="Greens", density=1.3, linewidth=0.9, arrowsize=0.8)
disc(a, label=False); a.plot([0, 0], [Y0, -Y0], "o", color=ROSE, ms=4)
a.set_title(f"Lamb–Oseen pair at ±{Y0}R, core {RC}R")
b.plot(angs, [err(gamma_for_angle(t)) for t in angs], "-", color=AMBER, lw=2, label="4 paths, one beam direction")
b.plot(angs, [err(gamma_for_angle(t), n=8) for t in angs], "-", color=INDIGO, lw=1.6, label="8 paths, one beam direction")
b.plot(angs, [crossed(gamma_for_angle(t)) for t in angs], "-", color=TEAL, lw=2.4, label="4 crossed paths")
b.plot(angs, [crossed(gamma_for_angle(t), yh4 * 0.98) for t in angs], ":", color=TEAL, lw=1.6, label="crossed, 2% chord offset")
b.plot(angs, [err_img(t) for t in angs], "--", color=ROSE, lw=1.8, label="4 paths, pair with wall images")
b.plot(angs, [err_img(t, 8) for t in angs], ":", color=ROSE, lw=1.8, label="8 paths, pair with wall images")
b.plot([t for t, _ in thesis_52], [e_ for _, e_ in thesis_52], "D", color=INK, ms=5.5, mfc="white", mew=1.4, label="thesis Table 5.2")
b.axhspan(-0.5, 0.5, color=TEAL, alpha=0.06)
b.set_xlabel("swirl angle, 99th percentile of arctan(|u⊥|/w)  (°)"); b.set_ylabel("flow-rate error (%)")
b.set_title("Thesis pair vs the same pair with wall images")
b.legend(fontsize=8.2, loc="upper left")
save(fig, "06_swirl")

# ============================================================ 7. Section 5.6: Womersley
fig, axs = plt.subplots(1, 3, figsize=(13.5, 4.0))
r = np.linspace(0, 1, 500)
for al, c in ((2, SLATE), (5, INDIGO), (10, TEAL), (16, AMBER)):
    P = womersley(al)(r)
    axs[0].plot(r, np.abs(P) / np.abs(P).max(), color=c, lw=1.8, label=f"α = {al}")
axs[0].set_xlabel("r / R"); axs[0].set_ylabel("|Φ(r)| / max"); axs[0].set_title("Womersley mode amplitude")
axs[0].legend(fontsize=8.5, loc="center left")
alphas = np.arange(1, 31)
werr = {4: [], 8: []}; wph = []; wspread = []
for al in alphas:
    P = womersley(al); gfun = lambda x, y, P=P: P(np.hypot(x, y)); qt = Q_axisym(P, 1200, 3)
    q4, v4 = Q_meter(gfun, 4, n=1200); q8 = Q_meter(gfun, 8, n=1200)[0]
    werr[4].append(100 * abs(q4 - qt) / abs(qt)); werr[8].append(100 * abs(q8 - qt) / abs(qt))
    wph.append(float(np.degrees(np.angle(q4 / qt))))
    rat = np.abs(w4 / v4); wspread.append(100 * (rat.max() / rat.min() - 1))
axs[1].semilogy(alphas, werr[4], "-o", ms=3, color=AMBER, lw=2, label="4 paths")
axs[1].semilogy(alphas, werr[8], "-o", ms=3, color=INDIGO, lw=2, label="8 paths")
axs[1].axhline(0.5, color=TEAL, lw=0.8, ls="--")
axs[1].annotate(f"{werr[4][15]:.2f}%", (16, werr[4][15]), xytext=(-34, 8), textcoords="offset points", color=AMBER, weight="bold")
axs[1].set_xlabel("Womersley number α"); axs[1].set_ylabel("error on oscillating amplitude (%)")
axs[1].set_title("Amplitude error"); axs[1].legend(fontsize=8.5, loc="lower right"); axs[1].set_ylim(1e-5, 10)
axs[2].plot(alphas, wph, "-o", ms=3, color=AMBER, lw=2)
imax = int(np.argmax(np.abs(wph)))
axs[2].annotate(f"{wph[imax]:.2f}° at α = {alphas[imax]}", (alphas[imax], wph[imax]), xytext=(10, 4), textcoords="offset points", color=AMBER, weight="bold")
axs[2].axhline(0, color=SLATE, lw=0.7)
axs[2].set_xlabel("Womersley number α"); axs[2].set_ylabel("phase error, 4 paths (°)"); axs[2].set_title("Phase error")
save(fig, "07_womersley")
# 8 paths with the coarse training rule, to explain the thesis' 0.09%
P16 = womersley(16); g16 = lambda x, y: P16(np.hypot(x, y)); qt16 = Q_axisym(P16, 1200, 3)
RES["womersley"] = {"a16_4": werr[4][15], "a16_8": werr[8][15], "max_phase_deg": wph[imax], "alpha_at_max_phase": int(alphas[imax]),
                    "a16_8_plainGL48": 100 * abs(Qm_plain(g16, 8, 48) - qt16) / abs(qt16),
                    "a16_8_plainGL64": 100 * abs(Qm_plain(g16, 8, 64) - qt16) / abs(qt16),
                    "spread_a2": wspread[1], "spread_a24": wspread[23]}

# ============================================================ 8. Section 5.6: pulsation
al = 16; P = womersley(al); gP = lambda x, y: P(np.hypot(x, y))
qosc = Q_axisym(P, 1200, 3)
qosc_m, v_osc = Q_meter(gP, 4, n=1200)
amp = 0.4 * Q17 / abs(qosc)
t = np.linspace(0, 2, 400, endpoint=False)
Qt_t = Q17 + amp * np.real(qosc * np.exp(2j * np.pi * t))
Qm_t = Qm + amp * np.real(qosc_m * np.exp(2j * np.pi * t))
RES["pulsation"] = {"mean_meter_bias_vs_steady": float(Qm_t.mean() - Qm)}
rng = np.random.default_rng(7)
N = 4000; e_m = []; e_f = []
for _ in range(N):
    noise = 0.01 * np.abs(v_osc) * (rng.standard_normal(4) + 1j * rng.standard_normal(4)) / np.sqrt(2)
    vn = v_osc + noise
    qm = 2 * np.sum(w4 * vn)
    cfit = np.vdot(v_osc, vn) / np.vdot(v_osc, v_osc)
    e_m.append(abs(qm - qosc) / abs(qosc)); e_f.append(abs(cfit * qosc - qosc) / abs(qosc))
e_m = 100 * np.array(e_m); e_f = 100 * np.array(e_f)
RES["pulsation"].update({"rms_meter": float(np.sqrt(np.mean(e_m ** 2))), "rms_fit": float(np.sqrt(np.mean(e_f ** 2))),
                         "ratio": float(np.sqrt(np.mean(e_m ** 2)) / np.sqrt(np.mean(e_f ** 2)))})
fig, (a, b) = plt.subplots(1, 2, figsize=(10, 4.0))
a.plot(t, Qt_t / Q17, color=INK, lw=2, label="true Q(t)")
a.plot(t, Qm_t / Q17, color=AMBER, lw=1.4, ls="--", label="4-path meter Q(t)")
a.axhline(Qt_t.mean() / Q17, color=INK, lw=0.8, ls=":")
a.set_xlabel("time / period"); a.set_ylabel("Q / Q̄"); a.set_title("α = 16: amplitude off, mean untouched")
a.legend(fontsize=8.5, loc="lower left")
bins = np.linspace(0, 4, 60)
b.hist(e_m, bins=bins, color=AMBER, alpha=0.75, label=f"meter quadrature, rms {RES['pulsation']['rms_meter']:.2f}%")
b.hist(e_f, bins=bins, color=TEAL, alpha=0.75, label=f"one-scalar physics fit, rms {RES['pulsation']['rms_fit']:.2f}%")
b.set_xlabel("error on oscillating amplitude (%)"); b.set_ylabel("trials (of 4000)")
b.set_title(f"1% path noise: physics fit {RES['pulsation']['ratio']:.1f}× better"); b.legend(fontsize=8.5)
save(fig, "08_pulsation")

# ============================================================ 9. Section 5.7: streaming
# Source built from the thesis' own ingredients: u1 = the Lamb-Oseen pair above (in phase),
# w1 = the alpha = 16 Womersley mode carried on the eccentric level set, displaced 0.3R along
# the paths. The thesis does not state the shapes it used, so magnitudes are not expected to match.
def ecc_t(x, y, dx, dy):
    d2 = dx * dx + dy * dy; px, py = x - dx, y - dy; b_ = dx * px + dy * py; c_ = px * px + py * py; a_ = 1 - d2
    return (b_ + np.sqrt(b_ * b_ + a_ * c_)) / a_
def streaming(alpha, dx, dy, phase=0.0, nr=1500, nth=720):
    beta = alpha * np.exp(3j * np.pi / 4); J0b = jv(0, beta)
    Phi = lambda tt: 1 - jv(0, beta * tt) / J0b
    rr = np.linspace(1e-4, 1 - 1e-6, nr); th = np.linspace(0, 2 * np.pi, nth, endpoint=False)
    R_, T_ = np.meshgrid(rr, th, indexing="ij"); Xp = R_ * np.cos(T_); Yp = R_ * np.sin(T_)
    h = 1e-6
    gx = (Phi(ecc_t(Xp + h, Yp, dx, dy)) - Phi(ecc_t(Xp - h, Yp, dx, dy))) / (2 * h)
    gy = (Phi(ecc_t(Xp, Yp + h, dx, dy)) - Phi(ecc_t(Xp, Yp - h, dx, dy))) / (2 * h)
    ux, uy = lamb_oseen_pair(Xp, Yp)
    S = 2 * np.real(np.exp(-1j * phase) * (ux * gx + uy * gy))
    Sb = S.mean(axis=1)
    I = cumulative_trapezoid(rr * Sb, rr, initial=0); Wp = I / rr          # (1/r)(r W')' = S_bar
    W = -(cumulative_trapezoid(Wp[::-1], rr[::-1], initial=0))[::-1]       # W(1) = 0
    return rr, W, Sb, S, Xp, Yp
rr, Ws_, Sb, S, Xp, Yp = streaming(16, 0.3, 0)
_, _, Sb0, S0, _, _ = streaming(16, 0, 0)
Wfun = lambda x, y: np.interp(np.hypot(x, y), rr, Ws_, right=0.0)
Qs = 2 * np.pi * np.trapezoid(Ws_ * rr, rr)
es4 = 100 * (Q_meter(Wfun, 4, n=800)[0] / Qs - 1); es8 = 100 * (Q_meter(Wfun, 8, n=800)[0] / Qs - 1)
_, W90, _, _, _, _ = streaming(16, 0.3, 0, np.pi / 2)
Q90 = 2 * np.pi * np.trapezoid(W90 * rr, rr)
pb_ = avg(lambda x, y: 2 * (1 - x * x - y * y), yh4); ps_ = avg(Wfun, yh4, 800)
RES["streaming"] = {"axisym_Sbar_over_S": float(np.abs(Sb0).max() / np.abs(S0).max()),
                    "distorted_Sbar_over_S": float(np.abs(Sb).max() / np.abs(S).max()),
                    "shape_err4": es4, "shape_err8": es8, "phase90_ratio": float(abs(Q90 / Qs)),
                    "design_cond": float(np.linalg.cond(np.stack([pb_, ps_], 1)))}
# Table 5.3 consistency: total error should equal share x shape error
t53 = [(0.3, -2.37, 0.13), (1.0, -8.35, 0.48), (2.0, -18.23, 1.05), (3.0, -30.07, 1.58)]
RES["table_5_3"] = [{"P": P_, "share": s_, "thesis_err": e_, "implied_shape_err": e_ / abs(s_) * 100,
                     "err_if_5p25": abs(s_) * 5.25 / 100} for P_, s_, e_ in t53]
# share law: Q_s = -a P Q_p  ->  share = -aP/(1 - aP); fit a, then crossing P for 5.25 %
a_fit = np.mean([(-s_ / 100) / (P_ * (1 - s_ / 100)) for P_, s_, _ in t53])
share_at = lambda P_: -a_fit * P_ / (1 - a_fit * P_)
Pc = 0.005 / 0.0525; Pc = (Pc / (1 + Pc)) / a_fit   # |share| = 0.5/5.25 -> P
RES["streaming_law"] = {"a": float(a_fit), "crossing_P_at_5p25": float(Pc), "share_at_crossing_pct": float(100 * share_at(Pc)),
                        "share_at_P1p1_pct": float(100 * share_at(1.1))}
# Table 5.4 consistency: meter RMS^2 - bias^2 should be the meter noise
t54 = [(0.5, 1.597, 0.243), (1.0, 1.655, 0.487), (2.0, 1.816, 0.975)]
RES["table_5_4"] = [{"noise": n_, "meter_noise_implied": float(np.sqrt(max(m_ ** 2 - 1.58 ** 2, 0))), "physics": p_,
                     "physics_per_noise": p_ / n_} for n_, m_, p_ in t54]
fig, axs = plt.subplots(1, 3, figsize=(13.8, 4.1), gridspec_kw={"width_ratios": [1, 1.1, 1.15]})
lim = np.abs(S).max() * 0.6
axs[0].pcolormesh(Xp, Yp, S, cmap="RdBu_r", vmin=-lim, vmax=lim, shading="auto", rasterized=True)
disc(axs[0], label=False); axs[0].set_title("Source S(x, y), α = 16")
axs[1].plot(rr, Ws_ / np.abs(Ws_).max(), color=ROSE, lw=2, label="streaming shape (thesis ingredients)")
axs[1].plot(rr, 1 - rr ** 2, color=INK, lw=1.2, ls="--", label="parabola")
axs[1].axhline(0, color=SLATE, lw=0.7)
axs[1].set_xlabel("r / R"); axs[1].set_ylabel("normalised velocity"); axs[1].set_title(f"Not parabolic: 4-path error {es4:+.2f}%")
axs[1].legend(fontsize=8.3, loc="lower left")
sh = np.array([abs(s_) for _, s_, _ in t53]); te = np.array([e_ for _, _, e_ in t53])
ss = np.linspace(0, 32, 50)
axs[2].plot(ss, ss * 0.0525, color=TEAL, lw=1.8, label="share × 5.25% (thesis shape error)")
axs[2].plot(ss, ss * 0.0575, color=SLATE, lw=1.2, ls="--", label="share × 5.75%")
axs[2].plot(sh, te, "D", color=AMBER, ms=7, label="thesis Table 5.3")
for P_, s_, e_ in t53:
    axs[2].annotate(f"P = {P_}", (abs(s_), e_), xytext=(6, -12), textcoords="offset points", fontsize=8.3, color=AMBER)
axs[2].set_xlabel("|streaming share of Q| (%)"); axs[2].set_ylabel("total 4-path error (%)")
axs[2].set_title("Table 5.3 consistency check"); axs[2].legend(fontsize=8.2, loc="upper left")
save(fig, "09_streaming")

# ============================================================ 10. why Chebyshev
fig, axs = plt.subplots(1, 3, figsize=(13, 3.9))
runge = lambda x: 1 / (1 + 25 * x * x)
xd = np.linspace(-1, 1, 4001)
n = 14
xe = np.linspace(-1, 1, n + 1); xc = np.cos(np.pi * np.arange(n + 1) / n)
a = axs[0]
a.plot(xd, runge(xd), color=INK, lw=2, label="1/(1+25x²)")
a.plot(xd, BarycentricInterpolator(xe, runge(xe))(xd), color=ROSE, lw=1.3, label=f"equispaced, n = {n}")
a.plot(xd, BarycentricInterpolator(xc, runge(xc))(xd), color=TEAL, lw=1.3, label=f"Chebyshev, n = {n}")
a.set_ylim(-1.2, 1.6); a.set_title("Runge function"); a.legend(fontsize=8.2, loc="upper left")
def lebesgue(x):
    lam = np.zeros_like(xd)
    for j in range(len(x)):
        others = np.delete(x, j)
        lam += np.abs(np.prod((xd[:, None] - others) / (x[j] - others), axis=1))
    return lam.max()
nn = np.arange(2, 31, 2)
le = [lebesgue(np.linspace(-1, 1, n + 1)) for n in nn]; lc = [lebesgue(np.cos(np.pi * np.arange(n + 1) / n)) for n in nn]
RES["lebesgue_n30"] = {"equi": float(le[-1]), "cheb": float(lc[-1])}
axs[1].semilogy(nn, le, "-o", ms=3.5, color=ROSE, label="equispaced"); axs[1].semilogy(nn, lc, "-o", ms=3.5, color=TEAL, label="Chebyshev")
axs[1].set_xlabel("degree n"); axs[1].set_title("Lebesgue constant"); axs[1].legend(fontsize=8.5)
nk = np.arange(5, 81, 5); cm, cc = [], []
for n in nk:
    x = np.cos(np.pi * (np.arange(n + 1) + 0.5) / (n + 1))
    cm.append(np.linalg.cond(np.vander(x, increasing=True)))
    cc.append(np.linalg.cond(np.polynomial.chebyshev.chebvander(x, n)))
axs[2].semilogy(nk, cm, "-o", ms=3.5, color=ROSE, label="monomial basis"); axs[2].semilogy(nk, cc, "-o", ms=3.5, color=TEAL, label="Chebyshev basis")
axs[2].set_xlabel("degree n"); axs[2].set_title("Basis condition number"); axs[2].legend(fontsize=8.5)
save(fig, "10_chebyshev")

# ============================================================ 11. hard boundary condition (Section 4.4)
fig, ax = plt.subplots(figsize=(6.4, 3.6))
r = np.linspace(0, 1, 400)
for gm, c in ((2, SLATE), (5, AMBER), (10, INDIGO), (20, TEAL)):
    ax.plot(r, np.tanh(gm * (1 - r)), color=c, lw=2.2 if gm == 5 else 1.4, label=f"γ = {gm}")
ax.axvline(0.9, color=SLATE, lw=0.8, ls=":")
ax.annotate(f"tanh(0.5) = {np.tanh(0.5):.3f}", (0.9, np.tanh(0.5)), xytext=(-110, -18), textcoords="offset points",
            color=AMBER, fontsize=9, arrowprops=dict(arrowstyle="-", color=AMBER, lw=0.8))
ax.set_xlabel("r / R"); ax.set_ylabel("f_BC = tanh[γ(1 − r/R)]")
ax.set_title("Hard no-slip multiplier"); ax.legend(fontsize=8.5, loc="lower left")
save(fig, "11_hard_bc")

with open(os.path.join(os.path.dirname(OUT), "results.json"), "w") as fh:
    json.dump(RES, fh, indent=2, default=float)
print(json.dumps(RES, indent=2, default=float))
