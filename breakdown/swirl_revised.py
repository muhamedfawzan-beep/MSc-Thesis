"""Revised Section 5.5: swirl with reference flows that respect the pipe wall.

Writes fig/12_swirl_revised.png, fig/13_swirl_paths.png and swirl_revised.json.
Run:  python swirl_revised.py
"""
import json, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle
from ufm_core import gauss_chebyshev2, chord_average, Q_true, power_law
from swirl_models import MODELS, rotate, Y0, RC

HERE = os.path.dirname(os.path.abspath(__file__)); OUT = os.path.join(HERE, "fig")
INK, SLATE, GRID = "#1c2833", "#6d7d8c", "#dfe5ea"
AMBER, INDIGO, TEAL, ROSE = "#c46d12", "#4650b0", "#0d7f86", "#b03a5b"
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 10.5, "axes.edgecolor": SLATE, "axes.labelcolor": INK,
    "xtick.color": SLATE, "ytick.color": SLATE, "text.color": INK, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.7, "axes.spines.top": False, "axes.spines.right": False, "axes.titlesize": 11.5,
    "axes.titleweight": "bold", "axes.titlelocation": "left", "legend.frameon": False,
    "savefig.dpi": 170, "savefig.bbox": "tight", "savefig.facecolor": "white"})

f17 = power_law(7); Q17 = 2 * np.pi * 49 / 120
LABEL = {"thesis_pair": "thesis pair (leaks through wall)", "image_pair": "pair + image vortices (impermeable)",
         "noslip_pair": "no-slip stream-function pair", "poly_dean": "low-order Dean pair"}
COLOR = {"thesis_pair": SLATE, "image_pair": ROSE, "noslip_pair": TEAL, "poly_dean": INDIGO}
ANGLES = [3.6, 7.1, 10.6, 17.3, 26.5]
THESIS_52 = [1.97, 3.83, 5.68, 9.39, 15.14]

xg = np.linspace(-1, 1, 1001); XG, YG = np.meshgrid(xg, xg); MG = XG ** 2 + YG ** 2 < 1
WG = f17(XG[MG], YG[MG])
thw = np.linspace(0, 2 * np.pi, 721)

def readings(fn, heights):
    return np.array([chord_average(fn, y, 300, 1) for y in heights])

class Swirl:
    """One in-plane model, scaled so tan(99th-percentile swirl angle) = 1 per unit strength."""
    def __init__(self, model):
        self.m = model
        self.q99 = np.percentile(np.hypot(*model(XG[MG], YG[MG])) / WG, 99)
        self.cache = {}
    def ux(self, x, y):
        return self.m(x, y)[0] / self.q99
    def u_bar(self, heights):
        key = tuple(np.round(heights, 12))
        if key not in self.cache:
            self.cache[key] = readings(self.ux, heights)
        return self.cache[key]
    def error(self, deg, n=4, tanphi=1.0, crossed=False, offset=1.0):
        yh, w = gauss_chebyshev2(n); t = np.tan(np.radians(deg))
        b = readings(f17, yh); up = b + tanphi * t * self.u_bar(yh)
        if crossed:
            h2 = yh * offset
            dn = readings(f17, h2) - tanphi * t * self.u_bar(h2)
            up = 0.5 * (up + dn)
        return 100 * (2 * w @ up / Q17 - 1)

S = {k: Swirl(m) for k, m in MODELS.items()}
base = S["thesis_pair"].error(0.0)
RES = {"baseline_4path": base, "pair_y0": Y0, "pair_rc": RC, "models": {}}
for k, s in S.items():
    G = np.tan(np.radians(17.3)) / s.q99
    u, v = s.m(0.99999 * np.cos(thw), 0.99999 * np.sin(thw))
    Xs, Ys = XG[MG], YG[MG]; Us, Vs = s.m(Xs, Ys); rr = np.hypot(Xs, Ys)
    uth = (-Ys * Us + Xs * Vs) / np.where(rr > 0, rr, 1)
    RES["models"][k] = {
        "wall_normal_max_at_17_3": float(G * np.abs(u * np.cos(thw) + v * np.sin(thw)).max()),
        "net_crossflow_pct_Q_at_17_3": float(100 * Q_true(lambda a, b: G * s.m(a, b)[0], 400, 512, 1) / Q17),
        "swirl_number_at_17_3": float(G * np.sum(WG * uth * rr) / np.sum(WG ** 2)),
        "table_5_2_4path": [s.error(a) for a in ANGLES],
        "table_5_2_8path": [s.error(a, 8) for a in ANGLES],
        "crossed_17_3": s.error(17.3, crossed=True),
        "crossed_offset2pct_17_3_pts": s.error(17.3, crossed=True, offset=0.98) - base,
        "slope_30_45_60": [(s.error(17.3, tanphi=np.tan(np.radians(p))) - base) / np.tan(np.radians(p)) for p in (30, 45, 60)],
        "paths_17_3": {n: s.error(17.3, n) for n in (2, 3, 4, 5, 6, 8, 10, 12, 16)},
    }
# orientation of the bend plane relative to the paths, 17.3 deg, 4 paths
orients = np.arange(0, 181, 7.5)
orient = {}; orient8 = {}
base8 = S["thesis_pair"].error(0.0, 8)
for k in ("image_pair", "noslip_pair", "poly_dean"):
    vals = []; vals8 = []
    for o in orients:
        s = Swirl(rotate(MODELS[k], o)); vals.append(s.error(17.3) - base); vals8.append(s.error(17.3, 8) - base8)
    orient[k] = vals; orient8[k] = vals8
    i = int(np.argmax(np.abs(vals)))
    sw = Swirl(rotate(MODELS[k], orients[i]))
    RES["models"][k]["orientation_excess_pts_range"] = [float(min(vals)), float(max(vals))]
    RES["models"][k]["orientation_excess8_pts_range"] = [float(min(vals8)), float(max(vals8))]
    RES["models"][k]["worst_orientation_deg"] = float(orients[i])
    RES["models"][k]["worst_orientation_by_paths_pts"] = {n: sw.error(17.3, n) - S["thesis_pair"].error(0.0, n) for n in (4, 6, 8, 10)}
    RES["models"][k]["worst_orientation_crossed"] = sw.error(17.3, crossed=True)
RES["orientations_deg"] = orients.tolist()

# ---------------------------------------------------------------- figure 12: revised Table 5.2
angs = np.linspace(0, 28, 15)
fig, (a, b) = plt.subplots(1, 2, figsize=(11, 4.4), gridspec_kw={"width_ratios": [1, 1.45]})
xs = np.linspace(-1, 1, 45); XS, YS = np.meshgrid(xs, xs)
Ux, Uy = MODELS["noslip_pair"](XS, YS); Mk = XS ** 2 + YS ** 2 > 0.995; Ux[Mk] = np.nan; Uy[Mk] = np.nan
a.streamplot(XS, YS, Ux, Uy, color=np.hypot(Ux, Uy), cmap="Greens", density=1.3, linewidth=0.9, arrowsize=0.8)
a.add_patch(Circle((0, 0), 1, fill=False, ec=INK, lw=1.4))
for y in gauss_chebyshev2(4)[0]:
    L = np.sqrt(1 - y * y); a.plot([-L, L], [y, y], color=AMBER, lw=1.6)
a.set_aspect("equal"); a.set_xlim(-1.08, 1.08); a.set_ylim(-1.08, 1.08); a.axis("off")
a.set_title("No-slip Dean pair, same vortex geometry")
for k in ("thesis_pair", "image_pair", "noslip_pair", "poly_dean"):
    b.plot(angs, [S[k].error(t) for t in angs], color=COLOR[k], lw=2.2 if k != "thesis_pair" else 1.2,
           ls="-" if k != "thesis_pair" else "--", label=LABEL[k] + ", 4 paths")
b.plot(angs, [S["image_pair"].error(t, crossed=True) for t in angs], ":", color=AMBER, lw=1.8, label="any model, crossed paths")
b.plot(ANGLES, THESIS_52, "D", color=INK, ms=5, mfc="white", mew=1.3, label="thesis Table 5.2")
b.axhspan(-0.5, 0.5, color=TEAL, alpha=0.07); b.axhline(0.5, color=TEAL, lw=0.8, ls="--")
b.set_ylim(-0.4, 3.2); b.set_xlabel("swirl angle, 99th percentile of arctan(|u⊥|/w)  (°)"); b.set_ylabel("4-path flow-rate error (%)")
b.set_title("Revised Table 5.2, bend plane as in the thesis")
b.legend(fontsize=8.1, loc="center right")
b.text(6.3, 2.9, "← thesis pair continues to 15% at 26.5°", fontsize=8.3, color=SLATE)
fig.savefig(os.path.join(OUT, "12_swirl_revised.png")); plt.close(fig)

# ---------------------------------------------------------------- figure 13: paths and orientation
fig, (a, b) = plt.subplots(1, 2, figsize=(11.5, 4.2))
ns = [2, 3, 4, 5, 6, 8, 10, 12, 16]
for k in ("thesis_pair", "image_pair", "noslip_pair", "poly_dean"):
    e = [RES["models"][k]["paths_17_3"][n] - RES["models"]["poly_dean"]["paths_17_3"][n] * 0 for n in ns]
    a.plot(ns, e, marker="o", ms=3.5, color=COLOR[k], lw=2 if k != "thesis_pair" else 1.2, ls="-" if k != "thesis_pair" else "--", label=LABEL[k])
a.axhspan(-0.5, 0.5, color=TEAL, alpha=0.07)
a.axhline(8.737, color=SLATE, lw=0.7, ls=":"); a.text(10.2, 8.0, "thesis pair → 8.74%,\nits net cross-flow", color=SLATE, fontsize=8.3)
a.set_xticks(ns); a.set_ylim(-1.5, 10.5); a.set_xlabel("number of paths"); a.set_ylabel("flow-rate error at 17.3° (%)")
a.set_title("More paths remove impermeable swirl"); a.legend(fontsize=8.1, loc="center right")
for k in ("image_pair", "noslip_pair", "poly_dean"):
    b.plot(orients, orient[k], "-", color=COLOR[k], lw=2, label=LABEL[k] + ", 4 paths")
    b.plot(orients, orient8[k], ":", color=COLOR[k], lw=1.6)
b.plot([], [], ":", color=SLATE, label="dotted: same model, 8 paths")
b.axhspan(-0.5, 0.5, color=TEAL, alpha=0.07)
b.axhline(0, color=SLATE, lw=0.7)
b.set_xticks([0, 30, 60, 90, 120, 150, 180]); b.set_xlabel("bend-plane orientation relative to the paths (°)")
b.set_ylabel("swirl contribution, 4 paths (pts)"); b.set_title("Orientation sets the sign and size")
b.legend(fontsize=8.1, loc="lower left")
fig.savefig(os.path.join(OUT, "13_swirl_paths.png")); plt.close(fig)

with open(os.path.join(HERE, "swirl_revised.json"), "w") as fh:
    json.dump(RES, fh, indent=2, default=float)
for k, v in RES["models"].items():
    print(k, {kk: (np.round(vv, 4).tolist() if isinstance(vv, list) else vv) for kk, vv in v.items() if kk != "paths_17_3"})
