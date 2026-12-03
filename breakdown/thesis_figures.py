"""Figures for the thesis placeholders: 2.1, 4.1, 5.1 and 5.3 (5.2 comes from swirl_revised.py).

Run:  python thesis_figures.py     → fig/thesis_fig_2_1.png, _4_1, _5_1, _5_3 and thesis_figures.json
"""
import json, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyBboxPatch, FancyArrowPatch, Rectangle
from ufm_core import gauss_chebyshev2, Q_meter, Q_true, eccentric_power_law, power_law, womersley

HERE = os.path.dirname(os.path.abspath(__file__)); OUT = os.path.join(HERE, "fig")
INK, SLATE, GRID = "#1c2833", "#6d7d8c", "#dfe5ea"
AMBER, INDIGO, TEAL, ROSE = "#c46d12", "#4650b0", "#0d7f86", "#b03a5b"
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 10.5, "axes.edgecolor": SLATE, "axes.labelcolor": INK,
    "xtick.color": SLATE, "ytick.color": SLATE, "text.color": INK, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.7, "axes.spines.top": False, "axes.spines.right": False, "axes.titlesize": 11.5,
    "axes.titleweight": "bold", "axes.titlelocation": "left", "legend.frameon": False,
    "savefig.dpi": 200, "savefig.bbox": "tight", "savefig.facecolor": "white"})
RES = {}

# ------------------------------------------------------------------ Figure 2.1: measurement geometry
fig, (a, b) = plt.subplots(1, 2, figsize=(11.5, 4.6), gridspec_kw={"width_ratios": [1, 1.6]})
yh, wq = gauss_chebyshev2(4)
a.add_patch(Circle((0, 0), 1, fill=False, ec=INK, lw=1.6))
a.add_patch(Circle((0, 0), 1.08, fill=False, ec=SLATE, lw=0.8))
for i, (y, w) in enumerate(zip(yh, wq)):
    L = np.sqrt(1 - y * y)
    a.plot([-L, L], [y, y], color=AMBER, lw=1.8)
    for xe in (-L, L):
        a.add_patch(Rectangle((xe - 0.05 if xe > 0 else xe - 0.03, y - 0.035), 0.08, 0.07, color=INK))
    a.text(1.2, y, f"ŷ = {y:+.3f}\nw = {w:.3f}", va="center", fontsize=8.6, color=AMBER)
a.annotate("", xy=(0, 1.0), xytext=(0, 0), arrowprops=dict(arrowstyle="<->", color=SLATE, lw=0.9))
a.text(0.04, 0.5, "R", color=SLATE)
a.set_aspect("equal"); a.set_xlim(-1.25, 1.75); a.set_ylim(-1.2, 1.2); a.axis("off")
a.set_title("Cross-section: four chordal paths")
# side view
b.add_patch(Rectangle((0, -1), 6, 2, fill=False, ec=INK, lw=1.6))
phi = np.radians(45)
x0, x1 = 1.5, 1.5 + 2 / np.tan(phi)
b.plot([x0, x1], [-1, 1], color=AMBER, lw=2)
b.plot([x0, x1], [1, -1], color=AMBER, lw=1.2, ls="--")
for (x, y) in ((x0, -1), (x1, 1), (x0, 1), (x1, -1)):
    b.add_patch(Rectangle((x - 0.12, y - 0.1 if y > 0 else y - 0.02), 0.24, 0.12, color=INK))
b.annotate("", xy=(5.6, 0), xytext=(4.3, 0), arrowprops=dict(arrowstyle="-|>", color=TEAL, lw=1.6))
b.text(4.3, 0.12, "flow, w", color=TEAL)
ang = np.linspace(0, phi, 30)
b.plot(x0 + 0.55 * np.cos(ang), -1 + 0.55 * np.sin(ang), color=SLATE, lw=0.9)
b.text(x0 + 0.62, -0.88, "φ", color=SLATE, fontsize=11)
b.text(x1 + 0.15, 0.55, "beam ê", color=AMBER)
b.text(0.1, -1.45, "Each path returns v̄ᵢ = (1/Lᵢ)∫ u·ê dℓ = w̄ᵢ + tan φ · ūₓ,ᵢ   (dashed: the crossed partner, −tan φ)", fontsize=8.8, color=INK)
b.set_xlim(-0.2, 6.2); b.set_ylim(-1.6, 1.3); b.set_aspect("equal"); b.axis("off")
b.set_title("Side view: inclined transit-time path")
fig.savefig(os.path.join(OUT, "thesis_fig_2_1.png")); plt.close(fig)

# ------------------------------------------------------------------ Figure 4.1: architecture
fig, ax = plt.subplots(figsize=(12, 4.4)); ax.axis("off"); ax.set_xlim(0, 12); ax.set_ylim(0, 4.4)
def box(x, y, w, h, title, body, color):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08", fc="white", ec=color, lw=1.6))
    ax.text(x + 0.12, y + h - 0.22, title, fontsize=10, weight="bold", color=color, va="top")
    ax.text(x + 0.12, y + h - 0.6, body, fontsize=8.6, color=INK, va="top", linespacing=1.35)
def arrow(x0, y0, x1, y1, color=SLATE):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=12, color=color, lw=1.2))
box(0.1, 1.6, 1.7, 1.3, "Inputs", "(x, y) on the\ncross-section", INK)
box(2.2, 1.4, 2.2, 1.7, "Network", "tanh MLP →\nRe, Im of mode\nshapes ŵₖ(x,y)\nk = 0 … K", INDIGO)
box(4.8, 1.4, 2.1, 1.7, "Hard no-slip", "× tanh[γ(1 − r/R)]\nexact at the wall\nfor every θ", TEAL)
box(7.3, 1.4, 2.0, 1.7, "Modal sum", "w = Σₖ ŵₖ exp(ikωt)\n(time recovered\nanalytically)", INDIGO)
box(9.8, 2.6, 2.1, 1.5, "Data loss", "chord averages by\nGauss–Legendre, per\nmode, vs path FFT", AMBER)
box(9.8, 0.3, 2.1, 1.5, "Physics loss", "modal momentum\nresiduals at interior\ncollocation points", ROSE)
for (x0, x1) in ((1.8, 2.2), (4.4, 4.8), (6.9, 7.3)):
    arrow(x0, 2.25, x1, 2.25)
arrow(9.3, 2.5, 9.8, 3.2, AMBER); arrow(9.3, 2.0, 9.8, 1.1, ROSE)
ax.text(10.85, 2.25, "Adam → L-BFGS\n(trainable G)", ha="center", va="center", fontsize=8.4, color=SLATE)
ax.text(0.1, 0.35, "The data term constrains integrals of the output, not point values; by commutation\nit compares the k-th path Fourier coefficient with the chord average of the k-th mode.",
        fontsize=8.6, color=SLATE)
fig.savefig(os.path.join(OUT, "thesis_fig_4_1.png")); plt.close(fig)

# ------------------------------------------------------------------ Figure 5.1: displaced profile
d0 = 0.3
psis = np.arange(0, 181, 7.5)
o4, o8 = [], []
for p in psis:
    g = eccentric_power_law(7, d0 * np.cos(np.radians(p)), d0 * np.sin(np.radians(p))); qt = Q_true(g)
    o4.append(100 * (Q_meter(g, 4)[0] / qt - 1)); o8.append(100 * (Q_meter(g, 8)[0] / qt - 1))
ds = np.linspace(0, 0.6, 25); a4, a8 = [], []
for d in ds:
    g = eccentric_power_law(7, 0, d); qt = Q_true(g)
    a4.append(100 * (Q_meter(g, 4)[0] / qt - 1)); a8.append(100 * (Q_meter(g, 8)[0] / qt - 1))
RES["fig_5_1"] = {"orientation_deg": psis.tolist(), "err4": o4, "err8": o8, "max4": max(o4), "argmax4_deg": float(psis[int(np.argmax(o4))])}
fig, (a, b) = plt.subplots(1, 2, figsize=(11.5, 4.2))
for ax_, x, y4, y8, xl, ttl in ((a, psis, o4, o8, "bend-plane orientation relative to the paths (°)", "δ = 0.3R, all orientations"),
                                (b, ds, a4, a8, "displacement δ / R (perpendicular to the paths)", "Perpendicular displacement, all amplitudes")):
    ax_.axhspan(-0.5, 0.5, color=TEAL, alpha=0.07); ax_.axhline(0.5, color=TEAL, lw=0.8, ls="--")
    ax_.plot(x, y4, color=AMBER, lw=2.2, label="4 paths"); ax_.plot(x, y8, color=INDIGO, lw=2, label="8 paths")
    ax_.set_xlabel(xl); ax_.set_ylabel("flow-rate error (%)"); ax_.set_title(ttl); ax_.set_ylim(-0.05, 0.6)
a.set_xticks([0, 30, 60, 90, 120, 150, 180]); a.text(2, 0.53, "custody-transfer band ±0.5%", color=TEAL, fontsize=8.5)
a.legend(loc="center right", fontsize=9)
fig.savefig(os.path.join(OUT, "thesis_fig_5_1.png")); plt.close(fig)

# ------------------------------------------------------------------ Figure 5.3: Womersley amplitude and phase
fig, (a, b) = plt.subplots(1, 2, figsize=(11.5, 4.2))
r = np.linspace(0, 1, 600)
for al, c in ((2, SLATE), (5, INDIGO), (10, TEAL), (16, AMBER)):
    P = womersley(al)(r)
    a.plot(r, np.abs(P) / np.abs(P).max(), color=c, lw=2, label=f"α = {al}")
    ph = np.degrees(np.unwrap(np.angle(P)) - np.angle(P[0]))
    b.plot(r[:-1], ph[:-1], color=c, lw=2, label=f"α = {al}")
a.set_xlabel("r / R"); a.set_ylabel("|Φ(r)| / max |Φ|"); a.set_title("Amplitude: the maximum leaves the centreline"); a.legend(fontsize=9, loc="lower left")
b.axhline(0, color=SLATE, lw=0.7)
b.set_xlabel("r / R"); b.set_ylabel("phase relative to the centreline (°)"); b.set_title("Phase varies with radius"); b.legend(fontsize=9, loc="upper left")
fig.savefig(os.path.join(OUT, "thesis_fig_5_3.png")); plt.close(fig)

with open(os.path.join(HERE, "thesis_figures.json"), "w") as fh:
    json.dump(RES, fh, indent=2, default=float)
print("max 4-path error over orientation at δ=0.3:", round(max(o4), 4), "at", RES["fig_5_1"]["argmax4_deg"], "deg")

# ------------------------------------------------------------------ Figure 5.2: impermeable Dean swirl
from swirl_revised import Swirl, MODELS, rotate, S as SW, base as BASE4
fig, (a, b, c) = plt.subplots(1, 3, figsize=(15, 4.3), gridspec_kw={"width_ratios": [1, 1.25, 1.25]})
xs = np.linspace(-1, 1, 45); XS, YS = np.meshgrid(xs, xs)
Ux, Uy = MODELS["noslip_pair"](XS, YS); Mk = XS ** 2 + YS ** 2 > 0.995; Ux[Mk] = np.nan; Uy[Mk] = np.nan
a.streamplot(XS, YS, Ux, Uy, color=np.hypot(Ux, Uy), cmap="Greens", density=1.3, linewidth=0.9, arrowsize=0.8)
a.add_patch(Circle((0, 0), 1, fill=False, ec=INK, lw=1.4))
for y in gauss_chebyshev2(4)[0]:
    L = np.sqrt(1 - y * y); a.plot([-L, L], [y, y], color=AMBER, lw=1.6)
a.set_aspect("equal"); a.set_xlim(-1.08, 1.08); a.set_ylim(-1.08, 1.08); a.axis("off"); a.grid(False)
a.set_title("(a) Dean pair, impermeable, no-slip")
angs = np.linspace(0, 28, 15)
for k, col in (("image_pair", ROSE), ("noslip_pair", TEAL)):
    lab = "image-vortex pair" if k == "image_pair" else "no-slip pair"
    b.plot(angs, [SW[k].error(t) for t in angs], color=col, lw=2.2, label=f"{lab}, 4 paths")
    b.plot(angs, [SW[k].error(t, 8) for t in angs], color=col, lw=1.6, ls=":", label=f"{lab}, 8 paths")
b.plot(angs, [SW["image_pair"].error(t, crossed=True) for t in angs], color=AMBER, lw=1.8, ls="--", label="crossed paths (any pair)")
b.axhspan(-0.5, 0.5, color=TEAL, alpha=0.07); b.axhline(0.5, color=TEAL, lw=0.8, ls="--")
b.set_ylim(-0.1, 1.2); b.set_xlabel("swirl angle, 99th percentile of arctan(|u⊥|/w) (°)"); b.set_ylabel("flow-rate error (%)")
b.set_title("(b) Bend plane across the paths"); b.legend(fontsize=8.2, loc="upper left")
orients = np.arange(0, 181, 7.5)
base8 = SW["thesis_pair"].error(0.0, 8)
for k, col in (("image_pair", ROSE), ("noslip_pair", TEAL)):
    v4 = []; v8 = []
    for o in orients:
        s = Swirl(rotate(MODELS[k], o)); v4.append(s.error(17.3) - BASE4); v8.append(s.error(17.3, 8) - base8)
    lab = "image-vortex pair" if k == "image_pair" else "no-slip pair"
    c.plot(orients, v4, color=col, lw=2.2, label=f"{lab}, 4 paths"); c.plot(orients, v8, color=col, lw=1.6, ls=":", label=f"{lab}, 8 paths")
c.axhspan(-0.5, 0.5, color=TEAL, alpha=0.07); c.axhline(0, color=SLATE, lw=0.7)
c.set_xticks([0, 30, 60, 90, 120, 150, 180]); c.set_xlabel("bend-plane orientation relative to the paths (°)")
c.set_ylabel("swirl contribution at 17.3° (percentage points)"); c.set_title("(c) Orientation at 17.3°"); c.set_ylim(-1.45, 1.95); c.legend(fontsize=8.2, loc="upper left", ncol=2)
fig.subplots_adjust(wspace=0.32)
fig.savefig(os.path.join(OUT, "thesis_fig_5_2.png")); plt.close(fig)
