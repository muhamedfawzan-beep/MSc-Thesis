"""Thesis figure for Section 5.4 (the observability limit): the null-space family.

Same computation as panel 4 of make_figures.py (04_blind_spot.png), redrawn for the thesis: the
recreation's "thesis: up to 0.56%" marker is replaced by the custody-transfer band label.

Run:  python thesis_fig_null_space.py      (numpy, scipy, matplotlib)
"""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle
from ufm_core import gauss_chebyshev2, chord_average, Q_meter, Q_true, power_law, U

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fig")
INK, SLATE, GRID = "#1c2833", "#6d7d8c", "#dfe5ea"
AMBER, INDIGO, TEAL = "#c46d12", "#4650b0", "#0d7f86"
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 10.5, "axes.edgecolor": SLATE,
    "axes.labelcolor": INK, "xtick.color": SLATE, "ytick.color": SLATE, "text.color": INK,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.7, "axes.spines.top": False,
    "axes.spines.right": False, "axes.titlesize": 11.5, "axes.titleweight": "bold",
    "axes.titlelocation": "left", "legend.frameon": False,
    "savefig.dpi": 200, "savefig.bbox": "tight", "savefig.facecolor": "white",
})

f17 = power_law(7)
Q17 = 2 * np.pi * 49 / 120                         # exact Q of (1 - r)^(1/7)
Qm, _ = Q_meter(f17, 4)
yh4, _ = gauss_chebyshev2(4)

gU = lambda x, y: f17(x, y) * U(4, y)              # wall-vanishing radial factor times U4
_, vnull = Q_meter(gU, 4)
qU = Q_true(gU)
eps = np.linspace(-0.2, 0.8, 101)                  # keeps w = f17 (1 + eps U4) non-negative
fam = 100 * (Qm / (Q17 + eps * qU) - 1)

fig, axs = plt.subplots(1, 3, figsize=(13.2, 4.0), gridspec_kw={"width_ratios": [1, 1.2, 1.2]})
x = np.linspace(-1, 1, 301); X, Y = np.meshgrid(x, x)
Z = gU(X, Y).astype(float); Z[X ** 2 + Y ** 2 > 1] = np.nan
lim = np.nanmax(np.abs(Z))
axs[0].contourf(X, Y, Z, levels=np.linspace(-lim, lim, 25), cmap="PuOr_r")
axs[0].add_patch(Circle((0, 0), 1, fill=False, ec=INK, lw=1.4))
for y in yh4:
    L = np.sqrt(1 - y * y); axs[0].plot([-L, L], [y, y], color=AMBER, lw=1.6)
axs[0].set_aspect("equal"); axs[0].set_xlim(-1.08, 1.08); axs[0].set_ylim(-1.08, 1.08); axs[0].axis("off")
axs[0].set_title("(a) Null-space field, four paths")

yy = np.linspace(-0.999, 0.999, 500)
cav = np.array([chord_average(gU, y, 300) for y in yy])
axs[1].plot(yy, cav, color=INDIGO, lw=1.8, label="chord average")
axs[1].plot(yh4, vnull, "o", color=AMBER, ms=8, label="what the four paths see")
axs[1].axhline(0, color=SLATE, lw=0.7)
axs[1].set_xlabel("ŷ (chord position)"); axs[1].set_ylabel("chord-averaged velocity")
axs[1].set_title("(b) Zero on every path"); axs[1].legend(fontsize=8.5)

axs[2].plot(eps, fam, color=AMBER, lw=2)
axs[2].axhspan(-0.5, 0.5, color=TEAL, alpha=0.07); axs[2].axhline(0.5, color=TEAL, lw=0.8, ls="--")
axs[2].text(0.79, -0.44, "±0.5% custody-transfer band", color=TEAL, fontsize=8.5, ha="right")
axs[2].set_xlabel("family amplitude ε"); axs[2].set_ylabel("meter flow-rate error (%)")
axs[2].set_title("(c) Same readings, different Q")
fig.subplots_adjust(wspace=0.38)
fig.savefig(os.path.join(OUT, "thesis_fig_null_space.png")); plt.close(fig)
print("max |path average| =", float(np.abs(vnull).max()), " error range (%) =", float(fam.min()), float(fam.max()))
