"""Section 5.7 options: steady streaming from S = 2 Re[conj(u1) . grad w1], with the code-reference distortion
w1 = Phi_alpha(r) (1 + B_AZ cos theta), B_AZ = 0.5, and u1 the Dean pair (unit peak in-plane speed).
Mean flow: grad^2 W = Re_s * S_bar  (W(1) = 0), base flow w_b = 1 - r^2 (centreline 1), so Q_b = pi/2.
Writes streaming_options.json and fig/thesis_fig_5_4.png (recommended option).
"""
import json, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.special import jv
from scipy.integrate import cumulative_trapezoid
from ufm_core import Q_meter, chord_average, gauss_chebyshev2
from swirl_models import thesis_pair, image_pair, noslip_pair

HERE = os.path.dirname(os.path.abspath(__file__)); OUT = os.path.join(HERE, "fig")
B_AZ = 0.5
xg = np.linspace(-1, 1, 801); XG, YG = np.meshgrid(xg, xg); MG = XG ** 2 + YG ** 2 < 1

def unit(pair):
    s = np.hypot(*pair(XG[MG], YG[MG])).max()
    return lambda x, y: tuple(c / s for c in pair(x, y))

def stream(alpha, pair, phase=0.0, nr=1500, nth=360):
    beta = alpha * np.exp(3j * np.pi / 4); J0b = jv(0, beta)
    rr = np.linspace(1e-4, 1 - 1e-7, nr); th = np.linspace(0, 2 * np.pi, nth, endpoint=False)
    R_, T_ = np.meshgrid(rr, th, indexing="ij"); X = R_ * np.cos(T_); Y = R_ * np.sin(T_)
    def w(x, y):
        r = np.hypot(x, y); return (1 - jv(0, beta * r) / J0b) * (1 + B_AZ * x / np.where(r > 0, r, 1))
    h = 1e-6
    gx = (w(X + h, Y) - w(X - h, Y)) / (2 * h); gy = (w(X, Y + h) - w(X, Y - h)) / (2 * h)
    ux, uy = pair(X, Y)
    S = 2 * np.real(np.exp(-1j * phase) * (ux * gx + uy * gy)); Sb = S.mean(axis=1)
    I = cumulative_trapezoid(rr * Sb, rr, initial=0); Wp = I / rr
    W = -(cumulative_trapezoid(Wp[::-1], rr[::-1], initial=0))[::-1]
    return rr, W, Sb

def analyse(alpha, pair, rng):
    rr, W, Sb = stream(alpha, pair)
    f = lambda x, y: np.interp(np.hypot(x, y), rr, W, right=0.0)
    Qu = 2 * np.pi * np.trapezoid(W * rr, rr)
    e4 = Q_meter(f, 4, n=400)[0] / Qu - 1; e8 = Q_meter(f, 8, n=400)[0] / Qu - 1
    _, W9, _ = stream(alpha, pair, np.pi / 2); Q9 = 2 * np.pi * np.trapezoid(W9 * rr, rr)
    yh, wq = gauss_chebyshev2(4)
    pb = np.array([chord_average(lambda x, y: 1 - x * x - y * y, y, 300) for y in yh])
    ps = np.array([chord_average(f, y, 400) for y in yh])
    A = np.stack([pb, ps], 1); Qb = np.pi / 2
    def at(Res):
        Qs = Res * Qu; share = Qs / (Qb + Qs); err = Qs * e4 / (Qb + Qs); return share, err
    Rs = np.linspace(0, 40, 40001); errs = np.array([abs(at(x)[1]) for x in Rs])
    cross = float(Rs[np.argmax(errs >= 0.005)]) if errs.max() >= 0.005 else None
    # Re_s that gives the thesis' P = 3 streaming share (-30.07 %) in magnitude, for a like-for-like noise table
    target = 0.3007                                   # share = Qs/(Qb+Qs) = -0.3007  ->  Qs = -0.3007 Qb / 1.3007
    Res3 = float(-target * Qb / ((1 + target) * Qu))
    v = pb + Res3 * ps; Qt = Qb + Res3 * Qu
    noise = []
    for s in (0.005, 0.01, 0.02):
        em, ef = [], []
        for _ in range(4000):
            vn = v * (1 + s * rng.standard_normal(4))
            em.append(2 * wq @ vn / Qt - 1)
            c = np.linalg.lstsq(A, vn, rcond=None)[0]; ef.append((c[0] * Qb + c[1] * Qu) / Qt - 1)
        em, ef = 100 * np.array(em), 100 * np.array(ef)
        noise.append({"noise_pct": 100 * s, "meter_rms": float(np.sqrt(np.mean(em ** 2))), "fit_rms": float(np.sqrt(np.mean(ef ** 2))),
                      "ratio": float(np.sqrt(np.mean(em ** 2)) / np.sqrt(np.mean(ef ** 2)))})
    table53 = []
    for P in (0.3, 1.0, 2.0, 3.0):
        Res = P / 3 * Res3; sh, er = at(Res); table53.append({"P_scaled": P, "Re_s": float(Res), "share_pct": 100 * sh, "err_pct": 100 * er})
    return {"alpha": alpha, "shape_err4_pct": 100 * e4, "shape_err8_pct": 100 * e8, "phase90_ratio": float(abs(Q9 / Qu)),
            "design_cond": float(np.linalg.cond(A)), "Q_unit": float(Qu), "band_crossing_Re_s": cross,
            "share_at_crossing_pct": float(100 * at(cross)[0]) if cross else None, "Re_s_for_30pct_share": Res3,
            "table_5_3_like": table53, "table_5_4_like": noise}, (rr, W, Sb)

if __name__ == "__main__":
    rng = np.random.default_rng(11)
    RES = {"B_AZ": B_AZ, "options": {}}
    keep = None
    for name, pair, alpha in (("thesis_pair_a16", thesis_pair, 16), ("image_pair_a16", image_pair, 16),
                              ("noslip_pair_a16", noslip_pair, 16), ("noslip_pair_a8", noslip_pair, 8)):
        res, prof = analyse(alpha, unit(pair), rng); RES["options"][name] = res
        if name == "noslip_pair_a16": keep = prof
        print(name, {k: (round(v, 3) if isinstance(v, float) else v) for k, v in res.items() if not isinstance(v, list)})
    rr, W, Sb = keep
    fig, (a, b) = plt.subplots(1, 2, figsize=(11.5, 4.2))
    for ax_ in (a, b):
        ax_.grid(True, color="#dfe5ea", lw=0.7); ax_.spines[["top", "right"]].set_visible(False)
    a.plot(rr, Sb / np.abs(Sb).max(), color="#b03a5b", lw=2); a.axhline(0, color="#6d7d8c", lw=0.7)
    a.set_xlabel("r / R"); a.set_ylabel("azimuthal-mean source S̄(r) (normalised)"); a.set_title("Streaming source", loc="left", weight="bold")
    a.text(0.02, 0.06, "α = 16, b_az = 0.5, no-slip Dean pair", transform=a.transAxes, color="#6d7d8c", fontsize=9)
    Wn = W / np.abs(W).max() * np.sign(W[0] if W[0] != 0 else 1)
    b.plot(rr, Wn, color="#b03a5b", lw=2.2, label="streaming shape W_s")
    b.plot(rr, 1 - rr ** 2, color="#1c2833", lw=1.3, ls="--", label="parabola (weights tuned to it)")
    b.axhline(0, color="#6d7d8c", lw=0.7)
    e4 = RES["options"]["noslip_pair_a16"]["shape_err4_pct"]; e8 = RES["options"]["noslip_pair_a16"]["shape_err8_pct"]
    b.set_xlabel("r / R"); b.set_ylabel("normalised velocity"); b.legend(fontsize=9, frameon=False, loc="lower left")
    b.set_title(f"Streaming profile: 4 paths {e4:+.2f}%, 8 paths {e8:+.2f}%", loc="left", weight="bold")
    fig.savefig(os.path.join(OUT, "thesis_fig_5_4.png"), dpi=200, bbox_inches="tight", facecolor="white"); plt.close(fig)
    with open(os.path.join(HERE, "streaming_options.json"), "w") as fh:
        json.dump(RES, fh, indent=2, default=float)
