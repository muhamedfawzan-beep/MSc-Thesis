"""Figure b5: Bayesian PINN against the exact Bayesian answer (reads bpinn.json and the HMC samples)."""
import json, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__)); OUT = os.path.join(HERE, "fig")
INK, SLATE, GRID = "#1c2833", "#6d7d8c", "#dfe5ea"
AMBER, INDIGO, TEAL, ROSE = "#c46d12", "#4650b0", "#0d7f86", "#b03a5b"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10.5, "axes.edgecolor": SLATE,
    "axes.labelcolor": INK, "xtick.color": SLATE, "ytick.color": SLATE, "text.color": INK,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.7, "axes.spines.top": False,
    "axes.spines.right": False, "axes.titlesize": 11, "axes.titleweight": "bold",
    "axes.titlelocation": "left", "legend.frameon": False, "savefig.dpi": 170,
    "savefig.bbox": "tight", "savefig.facecolor": "white"})

R = json.load(open(os.path.join(HERE, "bpinn.json")))
fig, (a1, a2) = plt.subplots(1, 2, figsize=(14, 4.8), gridspec_kw={"width_ratios": [1.2, 1], "wspace": 0.75})
x = np.linspace(-0.8, 0.8, 400)
m, s = R["exact_direct_err_pct"], R["exact_direct_sd_pct"]
a1.plot(x, np.exp(-0.5 * ((x - m) / s) ** 2) / (s * np.sqrt(2 * np.pi)), color=INK, lw=2, label="exact posterior (Gaussian)")
for mode, c in (("direct", TEAL), ("direct+energy", INDIGO)):
    f = os.path.join(HERE, f"bpinn_samples_{mode.replace('+', '_')}.npy")
    if os.path.exists(f):
        e = 100 * (np.load(f) - 1.0)
        a1.hist(e, bins=40, density=True, color=c, alpha=0.35, label=f"B-PINN HMC, {mode.replace('+', ' + ')}")
a1.axvline(0, color=ROSE, lw=1.5, label="truth")
a1.axvline(R["conventional_err_pct"], color=SLATE, lw=1.5, ls="--", label="conventional meters")
a1.set_xlabel("flow-rate error (%)"); a1.set_ylabel("probability density")
a1.set_title("Uncertainty in the flow rate: network samples vs exact answer"); a1.legend(fontsize=8.3, loc="upper left")
rows = [("conventional (average of meters)", R["conventional_err_pct"], None, SLATE),
        ("exact, summaries + physics", R["exact_summaries_err_pct"], R["exact_summaries_sd_pct"], AMBER),
        ("exact, direct + physics", m, s, INK)]
for key, lab, c in (("map_summaries", "PINN, summaries (best of 3)", AMBER), ("map_direct", "PINN, direct (best of 3)", TEAL),
                    ("map_direct+energy", "PINN, direct + energy (best of 3)", INDIGO)):
    if key in R:
        best = min(R[key], key=lambda r: r["U"])
        rows.append((lab, best["a0_err_pct"], None, c))
for key, lab, c in (("hmc_direct", "B-PINN HMC, direct", TEAL), ("hmc_direct+energy", "B-PINN HMC, direct + energy", INDIGO)):
    if key in R:
        rows.append((lab, R[key]["mean_err_pct"], R[key]["sd_pct"], c))
for i, (lab, v, sd, c) in enumerate(rows):
    a2.errorbar(v, i, xerr=None if sd is None else 1.96 * sd, fmt="o", color=c, capsize=3, ms=6)
a2.axvline(0, color=ROSE, lw=1.2)
a2.set_yticks(range(len(rows))); a2.set_yticklabels([r[0] for r in rows], fontsize=8.6); a2.invert_yaxis()
a2.set_xlabel("flow-rate error (%), bars = 95% interval")
a2.set_title("Estimates from the same eight readings")
fig.savefig(os.path.join(OUT, "b5_bpinn.png")); plt.close(fig)
print("ok")
