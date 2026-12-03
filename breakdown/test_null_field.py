"""Test 1: the null field of a meter, and what it costs in flow rate.

For each path layout at 5 diameters downstream of the disturbance:
  * how many flow patterns are invisible to every path,
  * the single invisible pattern that carries net flow (the "harmful null field"),
  * the unavoidable flow-rate error it implies (no processing of the readings can beat it),
  * the error of the conventional Gauss-Chebyshev meter and of the best (Bayesian) processing.
Then a goal-oriented layout search (Attia et al. 2018, C-optimal form): path offsets chosen
to minimise the flow-rate uncertainty, compared with offsets chosen to reconstruct the field.

Writes fig/b1_null_fields.png, fig/b2_layouts.png and null_field.json.
"""
import json, os, warnings
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle
from scipy.optimize import minimize
from bayes_ufm import Basis, Station, Design, plane, base_fn, base_reading, shape_fn, shape_reading
from ufm_core import gauss_chebyshev2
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

B = Basis(M=8, N=6)
GP = B.prior_cov(rms=0.25, p=1.5)
Z = 10.0          # 5 diameters
NOISE = 0.003
RES = {"basis_modes": B.P, "prior": {"rms_at_bend_exit": 0.25, "spectrum_power": 1.5},
       "noise_per_path": NOISE, "z_diameters": Z / 2, "layouts": {}}


def two_planes(n, ang):
    o1, a1, w1 = plane(n, 0.0); o2, a2, w2 = plane(n, np.radians(ang))
    return o1 + o2, a1 + a2, np.concatenate([w1, w2]) / 2


LAYOUTS = {
    "4 paths, 1 plane": plane(4),
    "8 paths, 1 plane": plane(8),
    "4 + 4 paths, planes 90° apart": two_planes(4, 90),
    "4 + 4 paths, planes 45° apart": two_planes(4, 45),
    "2 paths, 1 plane": plane(2),
    "16 paths, 1 plane": plane(16),
}

# polar quadrature for flux checks
rq, wrq = np.polynomial.legendre.leggauss(200); rq = 0.5 * (rq + 1); wrq = 0.5 * wrq
tq = np.linspace(0, 2 * np.pi, 256, endpoint=False)
RQ, TQ = np.meshgrid(rq, tq, indexing="ij"); XQ, YQ = RQ * np.cos(TQ), RQ * np.sin(TQ)
WQ = (wrq[:, None] * RQ * 2 * np.pi / 256)
f7 = base_fn(7)
fs = shape_fn(7)

NF = {}
for name, (o, a, w) in LAYOUTS.items():
    D = Design(B, [Station(Z, o, a, w)], GP, noise=NOISE)
    th0, eta = D.null_field()
    E = B.evolve(Z)
    th = E @ th0
    # full matrix including the base and profile-shape columns: rank tells how many patterns are invisible
    Ffull = np.column_stack([D.b, D.d, D.Fp])
    rank = np.linalg.matrix_rank(Ffull, tol=1e-10)
    pattern = lambda x, y, th=th, eta=eta: f7(x, y) - B.eval(x, y) @ th - eta * fs(x, y)
    reads = D.b - D.Fp @ th0 - eta * D.d
    flux = float(np.sum(WQ * pattern(XQ.ravel(), YQ.ravel()).reshape(XQ.shape)))
    bias, sd = D.conv_stats()
    sig_nf = D.sigma_Q_noisefree()
    NF[name] = (o, a, pattern, sig_nf)
    RES["layouts"][name] = {
        "paths": len(o), "unknowns": B.P + 2, "rank": int(rank),
        "invisible_patterns": int(B.P + 2 - rank), "null_field_shape_amplitude": float(eta),
        "null_field_max_path_reading": float(np.abs(reads).max()),
        "null_field_flux_over_pi": flux / np.pi,
        "unavoidable_error_pct": sig_nf,
        "best_processing_sd_pct": D.sigma_Q(),
        "conventional_bias_pct": bias, "conventional_sd_pct": sd,
        "conventional_rms_pct": float(np.hypot(bias, sd)),
    }
    print(f"{name:32s} invisible {B.P + 2 - rank:3d}  max|read| {np.abs(reads).max():.1e}  flux/pi {flux/np.pi:.4f}"
          f"  unavoidable {sig_nf:.3f}%  best {D.sigma_Q():.3f}%  conventional {bias:+.3f} ± {sd:.3f}%")

# distance sweep for the unavoidable error (4 and 8 paths, 2 planes)
zs = np.array([1, 2, 3, 5, 7, 10, 15, 20, 30])
RES["distance_sweep_D"] = zs.tolist()
for name in ("4 paths, 1 plane", "8 paths, 1 plane", "4 + 4 paths, planes 90° apart"):
    o, a, w = LAYOUTS[name]
    nf, be, cv = [], [], []
    for zD in zs:
        D = Design(B, [Station(2 * zD, o, a, w)], GP, noise=NOISE)
        nf.append(D.sigma_Q_noisefree()); be.append(D.sigma_Q())
        bb, ss = D.conv_stats(); cv.append(float(np.hypot(bb, ss)))
    RES.setdefault("distance", {})[name] = {"unavoidable": nf, "best": be, "conventional_rms": cv}

# prior sensitivity at 5D, 4 paths
sens = {}
for rms in (0.15, 0.25, 0.40):
    for p in (1.0, 1.5, 2.0):
        G = B.prior_cov(rms=rms, p=p)
        o, a, w = LAYOUTS["4 paths, 1 plane"]
        D = Design(B, [Station(Z, o, a, w)], G, noise=NOISE)
        bb, ss = D.conv_stats()
        sens[f"rms={rms}, p={p}"] = {"unavoidable": D.sigma_Q_noisefree(), "best": D.sigma_Q(),
                                     "conventional_rms": float(np.hypot(bb, ss))}
RES["prior_sensitivity_4path_5D"] = sens

# noise sweep (per-path noise as a fraction of mean velocity) at 2D and 5D
nsw = {}
for zD in (2, 5):
    for name in ("4 paths, 1 plane", "8 paths, 1 plane"):
        o, a, w = LAYOUTS[name]
        for nz in (0.0005, 0.001, 0.003):
            D = Design(B, [Station(2 * zD, o, a, w)], GP, noise=nz)
            bb, ss = D.conv_stats()
            nsw[f"{name}, {zD}D, noise {nz}"] = {"conventional_rms": float(np.hypot(bb, ss)), "best": D.sigma_Q(),
                                                 "unavoidable": D.sigma_Q_noisefree()}
RES["noise_sweep"] = nsw

# ---------------------------------------------------------------- goal-oriented layout (4 paths)
Mass = None
def mass_matrix():
    Phi = B.eval(XQ.ravel(), YQ.ravel())
    return (Phi * WQ.ravel()[:, None]).T @ Phi / np.pi

Mass = mass_matrix()
E = B.evolve(Z)
Gz = E @ GP @ E.T

def q_sd(offs):
    D = Design(B, [Station(Z, list(offs), [0.0] * len(offs))], GP, noise=NOISE)
    return D.sigma_Q()

def field_err(offs):
    """RMS error of the reconstructed disturbance field (posterior, % of mean velocity)."""
    Fp = B.chord_rows(list(offs), [0.0] * len(offs))
    b = base_reading(list(offs)); d = shape_reading(list(offs))
    # joint posterior over (a0 with vague prior, profile shape, disturbance at station)
    F = np.column_stack([b, d, Fp])
    Gpr = np.zeros((B.P + 2, B.P + 2)); Gpr[0, 0] = 1.0; Gpr[1, 1] = 1.0; Gpr[2:, 2:] = Gz
    Gpost = np.linalg.inv(F.T @ F / NOISE ** 2 + np.linalg.inv(Gpr + 1e-14 * np.eye(B.P + 2)))
    return 100 * np.sqrt(np.trace(Mass @ Gpost[2:, 2:]))

def search(obj, n=4, starts=24, seed=0):
    rng = np.random.default_rng(seed); best = None
    for _ in range(starts):
        x0 = np.sort(rng.uniform(-0.95, 0.95, n))
        r = minimize(lambda x: obj(np.clip(x, -0.97, 0.97)), x0, method="Nelder-Mead",
                     options={"xatol": 1e-4, "fatol": 1e-7, "maxiter": 3000})
        if best is None or r.fun < best.fun:
            best = r
    return np.sort(np.clip(best.x, -0.97, 0.97))

gc = gauss_chebyshev2(4)[0]
q_opt = search(q_sd); f_opt = search(field_err)
lay = {}
for nm, offs in (("Gauss-Chebyshev", gc), ("chosen for flow rate", q_opt), ("chosen for the field", f_opt)):
    lay[nm] = {"offsets": np.round(offs, 4).tolist(), "flow_rate_sd_pct": q_sd(offs), "field_rms_err_pct": field_err(offs)}
    print(nm, lay[nm])
RES["goal_oriented_layout_4path_5D"] = lay

# Bayes weights vs Gauss-Chebyshev weights for the standard layout
o, a, w = LAYOUTS["4 paths, 1 plane"]
D = Design(B, [Station(Z, o, a, w)], GP, noise=NOISE)
g, _ = D.gls()
RES["bayes_weights_vs_gc"] = {"offsets": [float(x) for x in o], "gc_weights_over_pi": (w / np.pi).tolist(),
                              "bayes_weights": g.tolist()}

with open(os.path.join(HERE, "null_field.json"), "w") as fh:
    json.dump(RES, fh, indent=2, default=float)

# ---------------------------------------------------------------- figure b1: null fields
xs = np.linspace(-1, 1, 321); XS, YS = np.meshgrid(xs, xs); MK = XS ** 2 + YS ** 2 <= 1
show = ["2 paths, 1 plane", "4 paths, 1 plane", "4 + 4 paths, planes 90° apart", "8 paths, 1 plane"]
fig, axs = plt.subplots(1, 4, figsize=(15, 4.3))
for ax, nm in zip(axs, show):
    o, a, pattern, sig = NF[nm]
    V = np.full(XS.shape, np.nan); V[MK] = pattern(XS[MK], YS[MK]) * sig / 100
    lim = np.nanmax(np.abs(V))
    im = ax.imshow(V, extent=[-1, 1, -1, 1], origin="lower", cmap="RdBu_r", vmin=-lim, vmax=lim)
    ax.add_patch(Circle((0, 0), 1, fill=False, ec=INK, lw=1.3))
    for p, al in zip(o, a):
        L = np.sqrt(1 - p * p); t = np.array([-L, L])
        ax.plot(t * np.cos(al) - p * np.sin(al), t * np.sin(al) + p * np.cos(al), color=AMBER, lw=1.6)
    ax.set_aspect("equal"); ax.axis("off")
    ax.set_title(f"{nm}\nhides {sig:.3g}% of the flow", fontsize=10)
    cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.02); cb.ax.tick_params(labelsize=8)
    cb.set_label("velocity / mean velocity", fontsize=8)
fig.suptitle("The harmful null field at 5 diameters: net flow that every path (amber) reads as zero, at the one-standard-deviation level",
             x=0.01, ha="left", fontsize=11.5, fontweight="bold")
fig.savefig(os.path.join(OUT, "b1_null_fields.png")); plt.close(fig)

# ---------------------------------------------------------------- figure b2: distance + layouts
fig, (a1, a2) = plt.subplots(1, 2, figsize=(12.5, 4.4), gridspec_kw={"width_ratios": [1.25, 1]})
cols = {"4 paths, 1 plane": ROSE, "8 paths, 1 plane": TEAL, "4 + 4 paths, planes 90° apart": INDIGO}
for nm, c in cols.items():
    d = RES["distance"][nm]
    a1.semilogy(zs, d["conventional_rms"], "-", color=c, lw=2, label=f"{nm}: conventional meter")
    a1.semilogy(zs, np.maximum(d["unavoidable"], 1e-4), "--", color=c, lw=1.5, label=f"{nm}: unavoidable part")
a1.axhline(100 * NOISE * 0.55, color=SLATE, lw=0.8, ls=":")
a1.set_xlabel("distance from the disturbance (diameters)"); a1.set_ylabel("flow-rate error, one standard deviation (%)")
a1.set_title("Error the paths cannot remove falls quickly with distance"); a1.legend(fontsize=7.6, loc="upper right")
a1.set_ylim(1e-4, 5)
for nm, c in (("Gauss-Chebyshev", SLATE), ("chosen for flow rate", ROSE), ("chosen for the field", TEAL)):
    offs = RES["goal_oriented_layout_4path_5D"][nm]["offsets"]
    y = {"Gauss-Chebyshev": 2, "chosen for flow rate": 1, "chosen for the field": 0}[nm]
    a2.scatter(offs, [y] * len(offs), s=60, color=c, zorder=3)
    L = RES["goal_oriented_layout_4path_5D"][nm]
    a2.text(1.06, y, f"Q: ±{L['flow_rate_sd_pct']:.3f}%\nfield: ±{L['field_rms_err_pct']:.2f}%", va="center", fontsize=8.5, color=c)
a2.set_yticks([0, 1, 2]); a2.set_yticklabels(["chosen for\nthe field", "chosen for\nflow rate", "Gauss–\nChebyshev"])
a2.set_xlim(-1, 1.45); a2.set_xlabel("path offset from the pipe centre (y/R)")
a2.set_title("Four paths placed for different goals")
fig.savefig(os.path.join(OUT, "b2_layouts.png")); plt.close(fig)
print("done")
