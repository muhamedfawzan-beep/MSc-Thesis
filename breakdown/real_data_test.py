"""Test the thesis model against real data.

Part A. Measured velocity profiles 0.67 D downstream of a 90-degree bend (KTH, Kalpakli, Orlu and
Alfredsson 2012; Kalpakli and Orlu 2013; files in real_data/, downloaded from
https://www.mech.kth.se/~ramis/DATA/BendPipe/). Horizontal (bend-plane) and vertical diameters at
Re = 34 000 let the m = 0, m = 1 and m = 2 (cos) parts of the cross-section be rebuilt exactly, up to
m = 2. Meters are then run on that field and compared with what the prior predicts at 0.67 D.

Part B. Published flow-lab tests of real ultrasonic meters behind bends (Vulovic et al. 1995, NSFMW
paper 18; Grimley 1997, NSFMW paper D3). The measured shifts are compared with the spread the model
predicts for the same distances, then the prior size and recovery rate that best explain them are fitted.

Writes real_data_test.json and fig/b6_real_data.png.
"""
import json, os, sys, warnings
import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy.special import erf
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bayes_ufm import Basis, Station, Design, plane, base_fn, base_reading, swirl_angle, NU_HAT
warnings.filterwarnings("ignore", category=RuntimeWarning)

HERE = os.path.dirname(os.path.abspath(__file__)); OUT = os.path.join(HERE, "fig"); DATA = os.path.join(HERE, "real_data")
INK, SLATE, GRID = "#1c2833", "#6d7d8c", "#dfe5ea"
AMBER, INDIGO, TEAL, ROSE = "#c46d12", "#4650b0", "#0d7f86", "#b03a5b"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10.5, "axes.edgecolor": SLATE,
    "axes.labelcolor": INK, "xtick.color": SLATE, "ytick.color": SLATE, "text.color": INK,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.7, "axes.spines.top": False,
    "axes.spines.right": False, "axes.titlesize": 11, "axes.titleweight": "bold",
    "axes.titlelocation": "left", "legend.frameon": False, "savefig.dpi": 170,
    "savefig.bbox": "tight", "savefig.facecolor": "white"})
RES = {}
B = Basis(8, 6)
S, WS = leggauss(96)


# ---------------------------------------------------------------- helpers: meters on any field
def chord_avg(f, p, a):
    L = np.sqrt(1 - p * p); s = L * S
    x = s * np.cos(a) - p * np.sin(a); y = s * np.sin(a) + p * np.cos(a)
    return 0.5 * WS @ f(x, y)


def layout(name):
    if name == "1 path (diameter)":
        return [0.0], [1.0]
    o, a, w = plane(int(name.split()[0]))
    return list(o), list(w / np.pi)


def meter_error(f, bulk, name, angle):
    """Conventional meter (weights calibrated so that the developed profile reads exactly). Returns % error."""
    o, g = layout(name)
    dev = base_fn(7)
    read = np.array([chord_avg(f, p, angle) for p in o])
    read_dev = np.array([chord_avg(dev, p, angle) for p in o])
    return 100 * ((np.dot(g, read) / np.dot(g, read_dev)) / bulk - 1)


def predicted_sd(name, zD, rms=0.25, decay=1.0, p=1.5):
    """Spread (1 sd, %) of the conventional meter's installation error that the prior predicts at zD."""
    o, g = layout(name)
    F = B.chord_rows(o, [0.0] * len(o)) @ B.evolve(2 * zD, 0.0, NU_HAT * decay)
    G = B.prior_cov(rms, p); b = base_reading(o, 7)
    v = np.dot(g, F @ G @ F.T @ g) / np.dot(g, b) ** 2
    return 100 * np.sqrt(v)


# ================================================================ Part A: KTH measured profiles
def load_cols(fn, skip_pct=True):
    rows = []
    for line in open(os.path.join(DATA, fn), encoding="utf-8", errors="ignore"):
        line = line.strip()
        if not line or line.startswith("%"):
            continue
        try:
            rows.append([float(t) for t in line.split()])
        except ValueError:
            continue
    return np.array([r for r in rows if len(r) == len(rows[-1])])


J = load_cols("Kalpakli_JVis2012.txt")             # x, W_x, y, W_y   (Re = 34 000)
xl, wx, yl, wy = J[:, 0], J[:, 1], J[:, 2], J[:, 3]


def line_fn(r, w):
    """Measured line profile; beyond the last point it falls to zero at the wall as a 1/7 power law."""
    o = np.argsort(r); r, w = r[o], w[o]
    k = np.abs(r) < 1; r, w = r[k], w[k]
    def f(q):
        q = np.atleast_1d(np.asarray(q, float)); out = np.interp(q, r, w)
        lo, hi = q < r[0], q > r[-1]
        out[lo] = w[0] * (np.clip(1 + q[lo], 0, None) / (1 + r[0])) ** (1 / 7)
        out[hi] = w[-1] * (np.clip(1 - q[hi], 0, None) / (1 - r[-1])) ** (1 / 7)
        return out
    return f


Fx, Fy = line_fn(xl, wx), line_fn(yl, wy)
xp, xm = (lambda r: Fx(r)), (lambda r: Fx(-r))   # +x inner side of the bend, -x outer wall
yp, ym = (lambda r: Fy(r)), (lambda r: Fy(-r))   # +y top, -y bottom
m0 = lambda r: 0.25 * (xp(r) + xm(r) + yp(r) + ym(r))
m1c = lambda r: 0.5 * (xp(r) - xm(r))
m1s = lambda r: 0.5 * (yp(r) - ym(r))
m2c = lambda r: 0.25 * ((xp(r) + xm(r)) - (yp(r) + ym(r)))


def field(x, y):
    r = np.clip(np.hypot(x, y), 0, 1); t = np.arctan2(y, x)
    return m0(r) + m1c(r) * np.cos(t) + m1s(r) * np.sin(t) + m2c(r) * np.cos(2 * t)


rg, wr = leggauss(400); rg = 0.5 * (rg + 1); wr = 0.5 * wr
bulk = 2 * np.sum(wr * rg * m0(rg))                       # mean velocity of the rebuilt field (Ub = 1)
dev = base_fn(7)
wdev = lambda r: bulk * dev(r, 0 * r)
parts = {"axisymmetric (m = 0)": 2 * np.sum(wr * rg * (m0(rg) - wdev(rg)) ** 2),
         "lopsided (m = 1)": 2 * np.sum(wr * rg * 0.5 * (m1c(rg) ** 2 + m1s(rg) ** 2)),
         "two-lobed (m = 2)": 2 * np.sum(wr * rg * 0.5 * m2c(rg) ** 2)}
tot = sum(parts.values())
RES["kth_field"] = {"station": "about 0.67 D after a 90-degree bend, Rc/D = 1.58, Re = 34 000, stereo PIV",
                    "bulk_of_rebuilt_field_over_Ub": bulk,
                    "distortion_rms_pct_of_mean": 100 * np.sqrt(tot) / bulk,
                    "share_of_distortion_energy": {k: v / tot for k, v in parts.items()},
                    "centre_velocity_over_bulk": float(m0(np.array([0.0]))[0] / bulk)}
# what the prior expects at 0.67 D
G0 = B.prior_cov(0.25, 1.5); E = B.evolve(2 * 0.67, 0.0)
RES["kth_field"]["prior_rms_pct_at_0.67D"] = 100 * np.sqrt(np.trace(E @ G0 @ E.T))
ms = B.m; diagz = np.diag(E @ G0 @ E.T)
RES["kth_field"]["prior_share_of_energy"] = {"m = 0": diagz[ms == 0].sum() / diagz.sum(),
                                             "m = 1": diagz[ms == 1].sum() / diagz.sum(),
                                             "m = 2": diagz[ms == 2].sum() / diagz.sum(),
                                             "m >= 3": diagz[ms >= 3].sum() / diagz.sum()}

# meters on the measured field (noise-free); truth = rebuilt field's own mean velocity
meters = {}
for name in ("1 path (diameter)", "2 paths", "4 paths", "8 paths"):
    errs = {f"{d} deg": meter_error(field, bulk, name, np.radians(d)) for d in (0, 45, 90, 135)}
    meters[name] = {"errors_pct_by_chord_direction": errs,
                    "spread_pct": float(np.sqrt(np.mean(np.square(list(errs.values()))))),
                    "predicted_sd_pct_at_0.67D": predicted_sd(name, 0.67)}
# two crossed 4-path planes and the Bayesian 4-path estimate with its stated uncertainty
crossed = 0.5 * (meters["4 paths"]["errors_pct_by_chord_direction"]["0 deg"] + meters["4 paths"]["errors_pct_by_chord_direction"]["90 deg"])
meters["4 + 4 paths, crossed"] = {"error_pct": crossed}
o4, a4, w4 = plane(4)
bayes = {}
for d in (0, 90):
    st = [Station(2 * 0.67, o4, [np.radians(d)] * 4, w4)]
    D = Design(B, st, G0, noise=0.0005)
    g, var = D.gls()
    y = np.array([chord_avg(field, p, np.radians(d)) for p in o4]) / bulk
    bayes[f"{d} deg"] = {"error_pct": 100 * (g @ y - 1), "stated_sd_pct": 100 * np.sqrt(var)}
meters["4 paths, Bayesian"] = bayes
f_m0 = lambda x, y: m0(np.clip(np.hypot(x, y), 0, 1))
f_m02 = lambda x, y: f_m0(x, y) + m2c(np.clip(np.hypot(x, y), 0, 1)) * np.cos(2 * np.arctan2(y, x))
meters["error_split_pct"] = {n: {"ring-shaped part only (m = 0)": meter_error(f_m0, bulk, n, 0.0),
                                 "ring + two-lobed (m = 0, 2)": meter_error(f_m02, bulk, n, 0.0),
                                 "everything rebuilt (m = 0, 1, 2)": meter_error(field, bulk, n, 0.0)}
                             for n in ("1 path (diameter)", "4 paths", "8 paths")}
RES["kth_meters"] = meters
# single diametral path at three Reynolds numbers from the horizontal hot-wire and PIV profiles (truth: Ub)
H = load_cols("IJHFF2013_Kalpakli_Orlu_HWA.txt"); P = load_cols("IJHFF2013_Kalpakli_Orlu_PIV.txt")
cdev = chord_avg(dev, 0.0, 0.0)
sp = {}
for k, Re in enumerate((14000, 24000, 34000)):
    fh = line_fn(H[:, 2 * k], H[:, 2 * k + 1]); fp = line_fn(P[:, 3 * k], P[:, 3 * k + 1])
    s_, w_ = leggauss(200)
    sp[f"Re {Re}"] = {"hot-wire": 100 * ((0.5 * w_ @ fh(s_)) / cdev - 1), "PIV": 100 * ((0.5 * w_ @ fp(s_)) / cdev - 1)}
sp["thesis_prior_sd_pct_at_0.67D"] = predicted_sd("1 path (diameter)", 0.67)
RES["kth_single_path_vs_Ub"] = sp

# ================================================================ Part B: published meter tests
# |shift| from the no-disturbance baseline, %. 'upper' = only an upper bound was reported.
OBS = [
    ("Vulovic 1995, 5-path meter, single 90 deg bend", "4 paths", 2, 2.0, False),
    ("Vulovic 1995, 5-path meter, single 90 deg bend", "4 paths", 5, 0.7, False),
    ("Vulovic 1995, 5-path meter, single 90 deg bend", "4 paths", 10, 0.3, True),
    ("Grimley 1997, M3 4-path, two in-plane elbows", "4 paths", 10, 0.25, True),
    ("Grimley 1997, M3 4-path, two in-plane elbows", "4 paths", 19, 0.25, True),
    ("Grimley 1997, M3 4-path, two out-of-plane elbows", "4 paths", 10, 0.4, False),
    ("Grimley 1997, M2 single path, single elbow", "1 path (diameter)", 10, 2.1, False),
    ("Grimley 1997, M2 single path, single elbow", "1 path (diameter)", 19, 2.1, False),
    ("Grimley 1997, M2 single path, single elbow, rotated 90 deg", "1 path (diameter)", 19, 3.4, False),
    ("Grimley 1997, M2 single path, two out-of-plane elbows", "1 path (diameter)", 10, 2.0, False),
    ("Grimley 1997, M2 single path, two out-of-plane elbows", "1 path (diameter)", 19, 2.0, False),
    ("Grimley 1997, M2 single path, two out-of-plane elbows", "1 path (diameter)", 28, 2.0, False),
    ("Grimley 1997, M2 single path, two out-of-plane elbows", "1 path (diameter)", 42, 1.0, False),
    ("Grimley 1997, M4 single path, single elbow", "1 path (diameter)", 10, 1.75, False),
    ("Grimley 1997, M4 single path, single elbow", "1 path (diameter)", 19, 1.75, False),
    ("Grimley 1997, M4 single path, two out-of-plane elbows", "1 path (diameter)", 10, 3.0, False),
    ("Grimley 1997, M4 single path, two out-of-plane elbows", "1 path (diameter)", 42, 0.25, True),
]
SIG_LAB = 0.15     # baseline reproducibility of the test rigs (both papers report 0.1 to 0.3 %)


_H = {}
def _h(lay):
    if lay not in _H:
        o, g = layout(lay); g = np.asarray(g)
        _H[lay] = (g @ B.chord_rows(o, [0.0] * len(o))) / np.dot(g, base_reading(o, 7))
    return _H[lay]
S1 = np.sqrt(np.diag(B.prior_cov(1.0, 1.5)))        # unit-size spectrum


def pred_sd(lay, zD, rms, decay):
    return 100 * rms * np.sqrt(np.sum((_h(lay) * S1) ** 2 * np.exp(-2 * decay * NU_HAT * B.k ** 2 * 2 * zD)))


def loglik_tests(rms, decay):
    ll = 0.0
    for _, lay, zD, val, upper in OBS:
        s = np.hypot(pred_sd(lay, zD, rms, decay), SIG_LAB)
        ll += np.log(erf(val / (np.sqrt(2) * s))) if upper else (-0.5 * (val / s) ** 2 - np.log(s))
    return ll


MS_KTH = (RES["kth_field"]["distortion_rms_pct_of_mean"] / 100) ** 2
def loglik_kth(rms, decay):
    """Measured mean-square distortion at 0.67 D vs the prior's: a weighted chi-square, taken as log-normal."""
    lam = rms ** 2 * S1 ** 2 * np.exp(-2 * decay * NU_HAT * B.k ** 2 * 2 * 0.67)
    m, v = lam.sum(), 2 * (lam ** 2).sum()
    sl = np.sqrt(np.log(1 + v / m ** 2))
    return -0.5 * ((np.log(MS_KTH) - np.log(m) + 0.5 * sl ** 2) / sl) ** 2 - np.log(sl)


loglik = lambda a, c: loglik_tests(a, c) + loglik_kth(a, c)

table = []
for lab, lay, zD, val, upper in OBS:
    s = predicted_sd(lay, zD)
    table.append({"test": lab, "distance_D": zD, "observed_abs_shift_pct": ("< " if upper else "") + f"{val}",
                  "thesis_prior_predicts_sd_pct": round(s, 3),
                  "ratio_observed_to_predicted": None if upper else round(val / np.hypot(s, SIG_LAB), 1)})
RES["meter_tests_vs_thesis_prior"] = table
rms_grid = np.geomspace(0.05, 1.5, 31)
dec_grid = np.geomspace(0.02, 2.0, 31)
LT = np.array([[loglik_tests(a, c) for c in dec_grid] for a in rms_grid])
LJ = LT + np.array([[loglik_kth(a, c) for c in dec_grid] for a in rms_grid])
it, jt = np.unravel_index(np.argmax(LT), LT.shape)
i, j = np.unravel_index(np.argmax(LJ), LJ.shape)
inside = LJ >= LJ[i, j] - 2.0                     # roughly the 86 % region for two parameters
RES["fit"] = {"thesis_prior": {"rms": 0.25, "recovery_rate_factor": 1.0,
                               "loglik_tests": float(loglik_tests(0.25, 1.0)), "loglik_joint": float(loglik(0.25, 1.0))},
              "best_tests_only": {"rms": float(rms_grid[it]), "recovery_rate_factor": float(dec_grid[jt]), "loglik": float(LT[it, jt])},
              "best_joint": {"rms": float(rms_grid[i]), "recovery_rate_factor": float(dec_grid[j]), "loglik": float(LJ[i, j])},
              "joint_region_rms": [float(rms_grid[inside.any(1)].min()), float(rms_grid[inside.any(1)].max())],
              "joint_region_recovery_factor": [float(dec_grid[inside.any(0)].min()), float(dec_grid[inside.any(0)].max())],
              "tests_only_ridge": {f"{c:.3g}": float(rms_grid[np.argmax(LT[:, k])]) for k, c in enumerate(dec_grid)},
              "note": "recovery_rate_factor multiplies the eddy viscosity; 0.2 means shapes fade five times more slowly. "
                      "Joint = meter tests + KTH measured distortion size at 0.67 D."}
a_b, c_b = rms_grid[i], dec_grid[j]
# the KTH meters under the fitted prior
for n in ("1 path (diameter)", "2 paths", "4 paths", "8 paths"):
    RES["kth_meters"][n]["fitted_sd_pct_at_0.67D"] = pred_sd(n, 0.67, a_b, c_b)
RES["fitted_prior_consequences"] = {
    f"{lay}, {zD}D": {"thesis_prior": predicted_sd(lay, zD), "fitted_prior": pred_sd(lay, zD, a_b, c_b)}
    for lay in ("1 path (diameter)", "4 paths", "8 paths") for zD in (2, 5, 10, 20)}
# unavoidable error under the fitted prior (Bayesian processing, noise-free) for the thesis layouts
unav = {}
for lay, n in (("4 paths", 4), ("8 paths", 8)):
    for zD in (5, 10, 20):
        o, a, w = plane(n)
        Gf = B.prior_cov(a_b, 1.5)
        D = Design(B, [Station(2 * zD, o, a, w)], Gf, noise=0.003, nu_hat=NU_HAT * c_b)
        unav[f"{lay}, {zD}D"] = {"unavoidable_fitted": D.sigma_Q_noisefree(),
                                 "unavoidable_thesis": Design(B, [Station(2 * zD, o, a, w)], G0, noise=0.003).sigma_Q_noisefree()}
pair = [Station(2 * 5, *plane(4)), Station(2 * 10, plane(4)[0], [np.pi / 4] * 4, plane(4)[2])]
Dp = Design(B, pair, B.prior_cov(a_b, 1.5), noise=0.0005, nu_hat=NU_HAT * c_b)
unav["4-path pair 5D + 10D, 45 deg"] = {"unavoidable_fitted": Dp.sigma_Q_noisefree(),
                                       "unavoidable_thesis": Design(B, pair, G0, noise=0.0005).sigma_Q_noisefree()}
RES["unavoidable_under_fitted_prior"] = unav

json.dump(RES, open(os.path.join(HERE, "real_data_test.json"), "w"), indent=1, default=float)

# ================================================================ figure
fig, (a1, a2, a3) = plt.subplots(1, 3, figsize=(17, 4.8), gridspec_kw={"width_ratios": [1, 1, 1.25], "wspace": 0.3})
r = np.linspace(-1, 1, 400)
a1.plot(xl, wx, color=AMBER, lw=2, label="horizontal (bend plane); left = outer wall")
a1.plot(yl, wy, color=INDIGO, lw=2, label="vertical; left = bottom")
a1.plot(r, bulk * dev(r, 0 * r), color=SLATE, lw=1.5, ls="--", label="developed 1/7 profile, same flow")
a1.set_xlabel("position across the pipe (r/R)"); a1.set_ylabel("axial velocity / bulk velocity")
a1.set_title("Measured flow 0.67 D after a 90° bend (KTH)"); a1.legend(fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=1)
names = ["1 path (diameter)", "2 paths", "4 paths", "8 paths"]
xs = np.arange(len(names))
for k, d in enumerate((0, 45, 90, 135)):
    a2.scatter(xs + (k - 1.5) * 0.08, [meters[n]["errors_pct_by_chord_direction"][f"{d} deg"] for n in names],
               color=[AMBER, TEAL, INDIGO, ROSE][k], s=28, label=f"chords at {d}°", zorder=3)
pr = [meters[n]["predicted_sd_pct_at_0.67D"] for n in names]
for k in range(len(names)):
    a2.fill_between([k - 0.3, k + 0.3], -2 * pr[k], 2 * pr[k], color=GRID, alpha=0.9, zorder=1)
a2.set_xticks(xs); a2.set_xticklabels(["1 path", "2 paths", "4 paths", "8 paths"])
a2.set_yscale("symlog", linthresh=0.1); a2.axhline(0, color=SLATE, lw=0.8)
a2.set_ylabel("flow-rate error (%)"); a2.set_title("Meters on the measured field")
a2.fill_between([], [], [], color=GRID, label="thesis prior, ±2σ")
a2.legend(fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=3)
zz = np.linspace(1, 45, 60)
for lay, c in (("1 path (diameter)", ROSE), ("4 paths", TEAL)):
    a3.plot(zz, [2 * predicted_sd(lay, z) for z in zz], color=c, lw=1.6, ls="--")
    a3.plot(zz, [2 * pred_sd(lay, z, a_b, c_b) for z in zz], color=c, lw=2.2)
for lab, lay, zD, val, upper in OBS:
    c = ROSE if lay.startswith("1") else TEAL
    a3.scatter(zD, val, marker="v" if upper else "o", color=c, s=36, zorder=3, edgecolor="white")
a3.plot([], [], color=ROSE, lw=2.2, label="single path"); a3.plot([], [], color=TEAL, lw=2.2, label="4 paths")
a3.plot([], [], color=SLATE, lw=1.6, ls="--", label="2σ, thesis prior"); a3.plot([], [], color=SLATE, lw=2.2, label=f"2σ, fitted prior ({100*a_b:.0f}% size, recovery ×{c_b:.2f})")
a3.scatter([], [], color=SLATE, marker="o", label="real meter test"); a3.scatter([], [], color=SLATE, marker="v", label="real test, upper bound")
a3.axhline(2 * SIG_LAB, color=SLATE, lw=1, ls=":"); a3.text(44, 2 * SIG_LAB * 1.12, "test-rig repeatability (2σ)", ha="right", fontsize=8, color=SLATE)
a3.set_ylim(3e-3, 40); a3.set_yscale("log"); a3.set_xlabel("distance from the bend (diameters)"); a3.set_ylabel("|installation shift| (%)")
a3.set_title("Real meter tests vs predicted spread"); a3.legend(fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=3)
fig.savefig(os.path.join(OUT, "b6_real_data.png")); plt.close(fig)
print("check", pred_sd("4 paths", 5, 0.25, 1.0), predicted_sd("4 paths", 5)); print("ok")
