"""Test 2: meters in series downstream of a disturbance.

The flow rate is the same at every station (mass conservation), while the disturbance decays
and (with swirl) rotates between stations according to the development model in bayes_ufm.py.
The physics therefore ties the stations together: a second meter is a second view of the same
unknown disturbance, seen later, partly decayed and possibly rotated.

Estimators compared for each layout:
  conventional    : each meter's Gauss-Chebyshev estimate, averaged
  summaries+phys  : physics-based combination of the meters' flow-rate outputs only (post-processing)
  direct+phys     : physics-based estimate from every raw path reading (what a B-PINN approximates)
  direct, no phys : raw readings, but stations treated as unrelated
Truths: the model's own prior (in-family) and a rougher, finer-scale prior with a different
Reynolds-number profile (n = 8) and wrong eddy viscosity (out-of-family).

Writes fig/b3_series.png, fig/b4_series_sweep.png, series.json.
"""
import json, os, warnings
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from bayes_ufm import Basis, Station, plane, base_reading, shape_reading, swirl_angle, NU_HAT, base_fn
from ufm_core import eccentric_power_law
warnings.filterwarnings("ignore", category=RuntimeWarning)

HERE = os.path.dirname(os.path.abspath(__file__)); OUT = os.path.join(HERE, "fig")
INK, SLATE, GRID = "#1c2833", "#6d7d8c", "#dfe5ea"
AMBER, INDIGO, TEAL, ROSE = "#c46d12", "#4650b0", "#0d7f86", "#b03a5b"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10.5, "axes.edgecolor": SLATE,
    "axes.labelcolor": INK, "xtick.color": SLATE, "ytick.color": SLATE, "text.color": INK,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.7, "axes.spines.top": False,
    "axes.spines.right": False, "axes.titlesize": 11, "axes.titleweight": "bold",
    "axes.titlelocation": "left", "legend.frameon": False, "savefig.dpi": 170,
    "savefig.bbox": "tight", "savefig.facecolor": "white"})

NOISE = 0.003
BM = Basis(M=8, N=6)                    # estimator's model
BT = Basis(M=14, N=10)                  # truth model: finer
G_M = BM.prior_cov(rms=0.25, p=1.5)
G_T = BT.prior_cov(rms=0.30, p=1.0)     # rougher, more fine-scale content
OMEGA = 0.05                            # swirl: pattern turns ~0.05 rad per radius (about 3 degrees at the wall)
_BASE = {}
_ROWS = {}


def rows(B, p, a):
    key = (id(B), tuple(np.round(p, 9)), tuple(np.round(a, 9)))
    if key not in _ROWS:
        _ROWS[key] = B.chord_rows(p, a)
    return _ROWS[key]


def b_of(p, n):
    key = (tuple(np.round(p, 9)), n)
    if key not in _BASE:
        _BASE[key] = base_reading(p, n)
    return _BASE[key]


SHAPE_SD = 1.0      # estimator's uncertainty in the profile exponent n (unknown Reynolds number)


def model(B, G, stations, nu=NU_HAT, omega=0.0, n=7, shape=None, noise=None):
    """Readings model. The estimator (shape=True) also carries an unknown developed-profile shape."""
    noise = NOISE if noise is None else noise
    F = np.vstack([rows(B, s.p, s.a) @ B.evolve(s.z, swirl_angle(s.z, omega), nu) for s in stations])
    b = np.concatenate([b_of(s.p, n) for s in stations])
    Sig = F @ G @ F.T + noise ** 2 * np.eye(len(b))
    if shape if shape is not None else (B is BM):
        d = np.concatenate([shape_reading(s.p, n) for s in stations])
        Sig = Sig + SHAPE_SD ** 2 * np.outer(d, d)
    return F, b, Sig


def meter(zD, n=4, ang=0.0):
    o, a, w = plane(n, np.radians(ang))
    return Station(2 * zD, o, a, w)


def estimators(stations, omega=0.0, nu=NU_HAT, noise=None):
    F, b, Sig = model(BM, G_M, stations, nu, omega, noise=noise)
    g = {}
    # conventional: average of each meter's own estimate
    g["conventional"] = np.concatenate([s.w / np.pi for s in stations]) / len(stations)
    # direct + physics: GLS on all raw readings
    Sb = np.linalg.solve(Sig, b); g["direct + physics"] = Sb / (b @ Sb)
    # summaries + physics: GLS on the meters' own outputs
    C = np.zeros((len(stations), len(b))); i = 0
    for k, s in enumerate(stations):
        C[k, i:i + len(s.p)] = s.w / np.pi; i += len(s.p)
    cb = C @ b; CS = C @ Sig @ C.T; h = np.linalg.solve(CS, cb); h /= cb @ h
    g["summaries + physics"] = C.T @ h
    # raw readings without physics: stations treated as independent disturbances
    Sig_ind = np.zeros_like(Sig); i = 0
    for s in stations:
        Fs, bs, Ss = model(BM, G_M, [s], nu, omega, noise=noise)
        Sig_ind[i:i + len(s.p), i:i + len(s.p)] = Ss; i += len(s.p)
    Sb = np.linalg.solve(Sig_ind, b); g["direct, no physics"] = Sb / (b @ Sb)
    return g


def evaluate(g, stations, truth="in-family", nu=NU_HAT, omega=0.0, noise=None):
    if truth == "in-family":
        F, b, Sig = model(BM, G_M, stations, nu, omega, 7, shape=False, noise=noise)
    else:
        F, b, Sig = model(BT, G_T, stations, nu, omega, 8, shape=False, noise=noise)
    bias = 100 * (g @ b - 1); sd = 100 * np.sqrt(g @ Sig @ g)
    return float(bias), float(sd), float(np.hypot(bias, sd))


LAYOUTS = {
    "one 4-path meter at 5D": [meter(5)],
    "one 8-path meter at 5D": [meter(5, 8)],
    "4-path meters at 5D and 10D, aligned": [meter(5), meter(10)],
    "4-path meters at 5D and 10D, 45° apart": [meter(5), meter(10, ang=45)],
    "4-path meters at 5D and 10D, 90° apart": [meter(5), meter(10, ang=90)],
    "4-path meters at 5D and 6D, 45° apart": [meter(5), meter(6, ang=45)],
    "4-path meters at 5D, 10D and 15D": [meter(5), meter(10, ang=45), meter(15, ang=90)],
    "one 4-path meter at 10D": [meter(10)],
}

RES = {"noise_levels": [0.003, 0.0005], "estimator_prior": "rms 0.25, k^-1.5, M=8 N=6",
       "truth_out_of_family": "rms 0.30, k^-1.0, M=14 N=10, base n=8", "swirl_omega_rad_per_R": OMEGA,
       "nu_hat": NU_HAT, "cases": {}}
for NOISE in (0.003, 0.0005):
  for swirl in (0.0, OMEGA):
    for name, st in LAYOUTS.items():
        g = estimators(st, omega=swirl)
        row = {}
        for k, gk in g.items():
            row[k] = {"in-family": evaluate(gk, st, "in-family", omega=swirl),
                      "out-of-family": evaluate(gk, st, "out", omega=swirl),
                      "out-of-family, eddy viscosity x0.5": evaluate(gk, st, "out", nu=NU_HAT / 2, omega=swirl),
                      "out-of-family, eddy viscosity x2": evaluate(gk, st, "out", nu=NU_HAT * 2, omega=swirl)}
        F, b, Sig = model(BM, G_M, st, omega=swirl, noise=1e-6)
        row["unavoidable (noise-free, in-family)"] = float(100 / np.sqrt(b @ np.linalg.solve(Sig, b)))
        g0 = estimators(st, omega=swirl, noise=1e-5)
        row["noise-free error of each estimator (in-family)"] = {k: evaluate(gk, st, "in-family", omega=swirl, noise=0.0)[2]
                                                                 for k, gk in g0.items()}
        RES["cases"][f"{name} | swirl {'on' if swirl else 'off'} | noise {NOISE}"] = row
        print(f"{name:42s} swirl {'on ' if swirl else 'off'} noise {NOISE} " + "  ".join(
            f"{k}: {v['out-of-family'][2]:.3f}" for k, v in row.items() if isinstance(v, dict) and "out-of-family" in v) +
            f"  unavoidable {row['unavoidable (noise-free, in-family)']:.3f}")

NOISE = 0.003
# sweep of the second meter's position, first at 5D
z2s = [5.5, 6, 7, 8, 10, 12, 15, 20, 25, 30]
sweep = {}
for ang in (0, 45, 90):
    for swirl in (0.0, OMEGA):
        key = f"angle {ang}, swirl {'on' if swirl else 'off'}"
        sweep[key] = {"direct + physics": [], "conventional": [], "summaries + physics": []}
        for z2 in z2s:
            st = [meter(5), meter(z2, ang=ang)]
            g = estimators(st, omega=swirl)
            for k in sweep[key]:
                sweep[key][k].append(evaluate(g[k], st, "out", omega=swirl)[2])
RES["second_meter_sweep_D"] = z2s; RES["second_meter_sweep"] = sweep

# first meter closer to the disturbance: second meter 5D further on, rotated 45 degrees
close = {}
for nz in (0.003, 0.0005):
    NOISE = nz
    for z1 in (2, 3, 5):
        for lay in ("single", "pair"):
            st = [meter(z1)] if lay == "single" else [meter(z1), meter(z1 + 5, ang=45)]
            g = estimators(st)
            close[f"first meter {z1}D, {lay}, noise {nz}"] = {k: evaluate(gk, st, "out")[2] for k, gk in g.items()}
NOISE = 0.003
RES["close_to_disturbance"] = close
for k, v in close.items():
    print(k, {a: round(b, 3) for a, b in v.items()})

# named example: a double-bend-like distortion at the bend exit, evolved by the truth model
def named_truth():
    f8 = base_fn(8)
    ecc = eccentric_power_law(8, 0.3 * np.cos(np.radians(30)), 0.3 * np.sin(np.radians(30)))
    from ufm_core import Q_true
    q = Q_true(ecc, 300, 256, 8)
    def d(x, y):
        r = np.hypot(x, y); t = np.arctan2(y, x)
        return ecc(x, y) * np.pi / q - f8(x, y) + 0.12 * r ** 2 * (1 - r ** 2) * np.cos(2 * (t - np.radians(30)))
    rq, wr = np.polynomial.legendre.leggauss(120); rq = 0.5 * (rq + 1); wr = 0.5 * wr
    tq = np.linspace(0, 2 * np.pi, 192, endpoint=False)
    R, T = np.meshgrid(rq, tq, indexing="ij"); X, Y = (R * np.cos(T)).ravel(), (R * np.sin(T)).ravel()
    W = np.sqrt((wr[:, None] * R).ravel())
    Phi = BT.eval(X, Y)
    coef = np.linalg.lstsq(Phi * W[:, None], d(X, Y) * W, rcond=None)[0]
    return coef, d
coef0, dfun = named_truth()
RES["named_truth"] = {}
for name in ("one 4-path meter at 5D", "one 8-path meter at 5D", "4-path meters at 5D and 10D, 45° apart"):
    st = LAYOUTS[name]
    for swirl in (0.0, OMEGA):
        F = np.vstack([rows(BT, s.p, s.a) @ BT.evolve(s.z, swirl_angle(s.z, swirl)) for s in st])
        b8 = np.concatenate([b_of(s.p, 8) for s in st])
        y = b8 + F @ coef0
        g = estimators(st, omega=swirl)
        RES["named_truth"][f"{name} | swirl {'on' if swirl else 'off'}"] = {k: float(100 * (gk @ y - 1)) for k, gk in g.items()}
        RES["named_truth"][f"{name} | swirl {'on' if swirl else 'off'}"]["readings"] = y.tolist()
np.save(os.path.join(HERE, "named_truth_coef.npy"), coef0)
print(json.dumps(RES["named_truth"], indent=1, default=float)[:2000])

with open(os.path.join(HERE, "series.json"), "w") as fh:
    json.dump(RES, fh, indent=2, default=float)

# ---------------------------------------------------------------- figure b3: bar chart of layouts
show = ["one 4-path meter at 5D", "one 4-path meter at 10D", "one 8-path meter at 5D",
        "4-path meters at 5D and 10D, aligned", "4-path meters at 5D and 10D, 45° apart",
        "4-path meters at 5D and 6D, 45° apart", "4-path meters at 5D, 10D and 15D"]
ests = [("conventional", SLATE), ("summaries + physics", AMBER), ("direct + physics", TEAL)]
fig, axs = plt.subplots(1, 2, figsize=(14, 5.2), sharey=True)
for ax, swirl in zip(axs, ("off", "on")):
    y = np.arange(len(show))
    for j, (k, c) in enumerate(ests):
        vals = [RES["cases"][f"{n} | swirl {swirl} | noise 0.003"][k]["out-of-family"][2] for n in show]
        ax.barh(y + (j - 1) * 0.26, vals, height=0.25, color=c, label=k)
    ax.set_yticks(y); ax.set_yticklabels(show, fontsize=9); ax.invert_yaxis()
    ax.set_xlabel("flow-rate error, root-mean-square (%)")
    ax.set_title(f"Swirl {swirl}: out-of-family disturbances")
axs[0].legend(fontsize=8.5, loc="lower right")
fig.savefig(os.path.join(OUT, "b3_series.png")); plt.close(fig)

# ---------------------------------------------------------------- figure b4: sweep
fig, ax = plt.subplots(figsize=(8.5, 4.6))
for ang, c in ((0, SLATE), (45, TEAL), (90, INDIGO)):
    for swirl, ls in (("off", "-"), ("on", "--")):
        ax.plot(z2s, sweep[f"angle {ang}, swirl {swirl}"]["direct + physics"], ls, color=c, lw=2,
                label=f"second meter rotated {ang}°, swirl {swirl}")
ax.plot(z2s, sweep["angle 0, swirl off"]["conventional"], ":", color=ROSE, lw=1.8, label="conventional average (aligned, no swirl)")
ax.axhline(RES["cases"]["one 4-path meter at 5D | swirl off | noise 0.003"]["direct + physics"]["out-of-family"][2], color=ROSE, lw=0.8)
ax.text(26, RES["cases"]["one 4-path meter at 5D | swirl off | noise 0.003"]["direct + physics"]["out-of-family"][2] + 0.005, "one meter at 5D", color=ROSE, fontsize=8.5)
ax.set_xlabel("position of the second 4-path meter (diameters); first meter at 5D")
ax.set_ylabel("flow-rate error, RMS (%)")
ax.set_title("Where to put the second meter")
ax.legend(fontsize=7.8)
fig.savefig(os.path.join(OUT, "b4_series_sweep.png")); plt.close(fig)
print("done")
