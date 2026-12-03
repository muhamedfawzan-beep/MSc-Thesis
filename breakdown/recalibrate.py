"""Recompute the thesis's main numbers under the prior refitted to real data (real_data_test.py).

Writes recalibrated.json. Each number is given for the thesis prior (25 % size, model recovery rate) and the
refitted prior (best joint fit), with the low-high spread over the refit's plausible region.
"""
import json, os, sys
import numpy as np
from scipy.optimize import minimize

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
src = open(os.path.join(HERE, "real_data_test.py")).read()
src = src.split("# ================================================================ figure")[0]
src = src.replace("json.dump(RES, open(os.path.join(HERE, \"real_data_test.json\"), \"w\"), indent=1, default=float)", "")
exec(compile(src.replace("__file__", repr(os.path.join(HERE, "real_data_test.py"))), "real_data_test", "exec"))

NOISE = 0.003
region = [(rms_grid[a], dec_grid[c]) for a, c in zip(*np.where(inside))]
PRIORS = {"thesis": (0.25, 1.0), "refit": (a_b, c_b)}


def design(stations, rms, dec, noise=NOISE):
    return Design(B, stations, B.prior_cov(rms, 1.5), noise=noise, nu_hat=NU_HAT * dec)


def stat(fn):
    """fn(rms, dec) -> number. Thesis value, refit value, and range over the plausible region."""
    vals = [fn(r, d) for r, d in region]
    return {"thesis": fn(*PRIORS["thesis"]), "refit": fn(*PRIORS["refit"]), "refit_low": min(vals), "refit_high": max(vals)}


def two_planes(n, ang):
    o1, a1, w1 = plane(n, 0.0); o2, a2, w2 = plane(n, np.radians(ang))
    return o1 + o2, a1 + a2, np.concatenate([w1, w2]) / 2


OUT = {"refit": {"size_rms": a_b, "recovery_factor": c_b, "region_points": len(region),
                 "region_rms": [min(r for r, _ in region), max(r for r, _ in region)],
                 "region_recovery": [min(d for _, d in region), max(d for _, d in region)]}}

# Table 5.1: layouts at 5 D
LAY = {"2 paths": plane(2), "4 paths": plane(4), "4 + 4 paths, 90°": two_planes(4, 90),
       "4 + 4 paths, 45°": two_planes(4, 45), "8 paths": plane(8), "16 paths": plane(16)}
t51 = {}
for nm, (o, a, w) in LAY.items():
    st = [Station(10.0, o, a, w)]
    t51[nm] = {"unavoidable": stat(lambda r, d: design(st, r, d).sigma_Q_noisefree()),
               "best_at_0.3pct_noise": stat(lambda r, d: design(st, r, d).sigma_Q())}
OUT["layouts_5D"] = t51

# Table 5.2: distance, 4 paths and 8 paths
t52 = {}
for nm in ("4 paths", "8 paths"):
    o, a, w = LAY[nm]
    for zD in (1, 2, 3, 5, 7, 10, 15, 20, 30):
        st = [Station(2 * zD, o, a, w)]
        t52[f"{nm}, {zD}D"] = {"unavoidable": stat(lambda r, d: design(st, r, d).sigma_Q_noisefree()),
                               "best_at_0.3pct_noise": stat(lambda r, d: design(st, r, d).sigma_Q())}
OUT["distance"] = t52

# Table 5.3: path placement for the flow rate at 5 D (4 paths)
def q_sd(offs, rms, dec):
    return design([Station(10.0, list(offs), [0.0] * len(offs))], rms, dec).sigma_Q()


def search(rms, dec, starts=16, seed=0):
    rng = np.random.default_rng(seed); best = None
    for _ in range(starts):
        x0 = np.sort(rng.uniform(-0.95, 0.95, 4))
        r = minimize(lambda x: q_sd(np.clip(x, -0.97, 0.97), rms, dec), x0, method="Nelder-Mead",
                     options={"xatol": 1e-4, "fatol": 1e-7, "maxiter": 3000})
        if best is None or r.fun < best.fun:
            best = r
    return np.sort(np.clip(best.x, -0.97, 0.97))


gc = plane(4)[0]
thesis_opt = [-0.8583, -0.3725, 0.117, 0.5983]
refit_opt = search(a_b, c_b)
OUT["placement_5D"] = {
    "gauss_chebyshev": {"offsets": [round(x, 4) for x in gc], "sd": stat(lambda r, d: q_sd(gc, r, d))},
    "thesis_flow_rate_layout": {"offsets": thesis_opt, "sd": stat(lambda r, d: q_sd(thesis_opt, r, d))},
    "refit_flow_rate_layout": {"offsets": np.round(refit_opt, 4).tolist(), "sd": stat(lambda r, d: q_sd(refit_opt, r, d))}}

# Table 5.4: meters in series (unavoidable error; second meter rotated 45° unless stated)
def meter(zD, n=4, ang=0):
    o, a, w = plane(n, np.radians(ang)); return Station(2 * zD, o, a, w)


SER = {"4-path at 5D alone": [meter(5)], "8-path at 5D alone": [meter(5, 8)],
       "4-path at 10D alone": [meter(10)],
       "4-path pair 5D + 10D, aligned": [meter(5), meter(10)],
       "4-path pair 5D + 10D, 45°": [meter(5), meter(10, ang=45)],
       "4-path pair 5D + 6D, 45°": [meter(5), meter(6, ang=45)],
       "4-path trio 5D + 10D + 15D": [meter(5), meter(10, ang=45), meter(15, ang=90)],
       "4-path pair 2D + 7D, 45°": [meter(2), meter(7, ang=45)],
       "4-path pair 10D + 15D, 45°": [meter(10), meter(15, ang=45)],
       "4-path at 15D alone": [meter(15)]}
OUT["series"] = {nm: {"unavoidable": stat(lambda r, d: design(st, r, d, noise=0.0005).sigma_Q_noisefree()),
                      "best_at_0.05pct_noise": stat(lambda r, d: design(st, r, d, noise=0.0005).sigma_Q())}
                 for nm, st in SER.items()}

json.dump(OUT, open(os.path.join(HERE, "recalibrated.json"), "w"), indent=1, default=float)


def fmt(s):
    return f"{s['thesis']:.3g} -> {s['refit']:.3g} [{s['refit_low']:.3g}, {s['refit_high']:.3g}]"


print(OUT["refit"])
for k, v in t51.items(): print("5D", k, "unav", fmt(v["unavoidable"]), "| best", fmt(v["best_at_0.3pct_noise"]))
for k, v in t52.items(): print(k, "unav", fmt(v["unavoidable"]), "| best", fmt(v["best_at_0.3pct_noise"]))
for k, v in OUT["placement_5D"].items(): print(k, v["offsets"], fmt(v["sd"]))
for k, v in OUT["series"].items(): print(k, "unav", fmt(v["unavoidable"]), "| best", fmt(v["best_at_0.05pct_noise"]))
