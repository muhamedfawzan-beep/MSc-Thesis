"""Test 3: a Bayesian physics-informed neural network (B-PINN) for two meters in series,
following Molnar & Grauer (Meas. Sci. Technol. 33, 065305, 2022; arXiv 2108.09247):

  * the network predicts the whole axial disturbance field w'(x, y, z) between the meters;
  * the data enter directly as path integrals (chord averages) of the predicted field,
    not as a pre-processed reconstruction ("direct" reconstruction);
  * the physics enters as a Gaussian likelihood on the PDE residual with spread sigma_phys;
  * the posterior over the network weights and the flow rate is sampled with Hamiltonian
    Monte Carlo, hot-started from the MAP (conventional PINN) solution.

Hard constraints: w' = (1 - r^2) (v - c(z)) vanishes at the wall and carries no net flow,
so the flow rate is pi * a0 exactly, with a0 a trainable scalar.
Physics: dw'/dz + omega dw'/dtheta = nu_hat Lap(w') - g(z), with g eliminating the pressure.

Variants:
  direct          : raw chord readings + physics            (Molnar & Grauer)
  direct + energy : as above + a Gaussian prior on the disturbance size at the first meter
  summaries       : only each meter's flow-rate output + physics (post-processing), MAP only

Writes bpinn.json and fig/b5_bpinn.png.  Run: python bpinn_series.py
"""
import json, os, sys, time, warnings
import numpy as np
import torch
warnings.filterwarnings("ignore", category=RuntimeWarning)
from bayes_ufm import Basis, Station, Design, plane, base_reading, shape_reading, swirl_angle, NU_HAT
torch.set_default_dtype(torch.float64)
torch.manual_seed(0); np.random.seed(0)
HERE = os.path.dirname(os.path.abspath(__file__))

# ---------------------------------------------------------------- the measurement case
Z1, Z2 = 10.0, 20.0                      # 5D and 10D, in radii
ANG2 = np.radians(45)
NOISE = 0.003
OMEGA = float(os.environ.get("OMEGA", "0"))
ST = [Station(Z1, *plane(4, 0.0)[:2], plane(4)[2]), Station(Z2, *plane(4, ANG2)[:2], plane(4)[2])]

BT = Basis(M=14, N=10)
coef0 = np.load(os.path.join(HERE, "named_truth_coef.npy"))
y_clean = np.concatenate([base_reading(s.p, 8) + BT.chord_rows(s.p, s.a) @ BT.evolve(s.z, swirl_angle(s.z, OMEGA)) @ coef0
                          for s in ST])
rng = np.random.default_rng(7)
y_obs = y_clean + NOISE * rng.standard_normal(y_clean.size)
b7 = np.concatenate([base_reading(s.p, 7) for s in ST])          # the estimator assumes n = 7 ...
d7 = np.concatenate([shape_reading(s.p, 7) for s in ST])         # ... with an unknown shift in n (prior N(0, 1))
Q_TRUE = 1.0                                                     # a0 of the truth (its base has unit mean velocity)

# ---------------------------------------------------------------- collocation
NZ, NR, NT = 11, 8, 16
zs = np.linspace(Z1, Z2, NZ)
rg, wr = np.polynomial.legendre.leggauss(NR); rg = 0.5 * (rg + 1); wr = 0.5 * wr
tg = np.linspace(0, 2 * np.pi, NT, endpoint=False)
R, T = np.meshgrid(rg, tg, indexing="ij")
xc, yc = (R * np.cos(T)).ravel(), (R * np.sin(T)).ravel()
wA = (wr[:, None] * R * 2 * np.pi / NT).ravel()                   # sums to pi
NC = xc.size
X = torch.tensor(np.tile(xc, NZ)); Y = torch.tensor(np.tile(yc, NZ)); Zc = torch.tensor(np.repeat(zs, NC))
WA = torch.tensor(wA)
S_INT = float(np.sum(wA * (1 - xc ** 2 - yc ** 2)))                # integral of s = 1 - r^2, ~ pi/2

# chord points
sg, wsg = np.polynomial.legendre.leggauss(24)
cx, cy, cz, cw, cid = [], [], [], [], []
k = 0
for j, s in enumerate(ST):
    for p, a in zip(s.p, s.a):
        L = np.sqrt(1 - p * p); xs = L * sg
        cx += list(xs * np.cos(a) - p * np.sin(a)); cy += list(xs * np.sin(a) + p * np.cos(a))
        cz += [s.z] * len(sg); cw += list(0.5 * wsg); cid += [k] * len(sg); k += 1
CX, CY, CZ = map(torch.tensor, (cx, cy, cz)); CW = torch.tensor(cw); CID = torch.tensor(cid)
STATION_SLICE = [0, NZ - 1]
YOBS = torch.tensor(y_obs); B7 = torch.tensor(b7); D7 = torch.tensor(d7)
GC_W = torch.tensor(np.concatenate([s.w / np.pi for s in ST]))

# ---------------------------------------------------------------- network
H = 20
sizes = [3, H, H, H, 1]
shapes = []
for i in range(len(sizes) - 1):
    shapes += [(sizes[i + 1], sizes[i]), (sizes[i + 1],)]
NPAR = sum(int(np.prod(s)) for s in shapes) + 2                  # + eta (profile shape) + a0


def unpack(th):
    out, i = [], 0
    for s in shapes:
        n = int(np.prod(s)); out.append(th[i:i + n].view(*s)); i += n
    return out, th[i]          # th[-2] = eta, th[-1] = a0


def net(th, x, y, z):
    Ws, _ = unpack(th); a0 = th[-1]
    h = torch.stack([x, y, (z - 15.0) / 5.0], 1)
    for i in range(0, len(Ws) - 2, 2):
        h = torch.tanh(h @ Ws[i].T + Ws[i + 1])
    return (h @ Ws[-2].T + Ws[-1]).squeeze(1), a0


def init_theta():
    parts = []
    for s in shapes:
        if len(s) == 2:
            parts.append(torch.randn(*s).flatten() * np.sqrt(1.0 / s[1]))
        else:
            parts.append(torch.zeros(s))
    parts.append(torch.tensor([0.0, 1.0]))
    return torch.cat(parts)


def fields(th):
    """Residual at collocation points, c(z) at every slice, and the model's chord readings."""
    x = X.clone().requires_grad_(True); y = Y.clone().requires_grad_(True); z = Zc.clone().requires_grad_(True)
    v, a0 = net(th, x, y, z)
    gx, gy, gz = torch.autograd.grad(v.sum(), (x, y, z), create_graph=True)
    gxx = torch.autograd.grad(gx.sum(), x, create_graph=True)[0]
    gyy = torch.autograd.grad(gy.sum(), y, create_graph=True)[0]
    s = 1 - x ** 2 - y ** 2
    V = v.view(NZ, NC); S = s.view(NZ, NC)
    c = (S * V * WA).sum(1) / S_INT                                  # c(z) per slice
    cz = (S * gz.view(NZ, NC) * WA).sum(1) / S_INT
    C = c.repeat_interleave(NC); CZz = cz.repeat_interleave(NC)
    wz = s * (gz - CZz)
    lap = s * (gxx + gyy) - 4 * (x * gx + y * gy) - 4 * (v - C)
    wth = s * (x * gy - y * gx)
    g = NU_HAT * (lap.view(NZ, NC) * WA).sum(1) / np.pi
    om = OMEGA * torch.exp(-Zc / 100.0)
    res = wz + om * wth - NU_HAT * lap + g.repeat_interleave(NC)
    # disturbance energy at the first meter (for the energy prior)
    wp1 = (S[0] * (V[0] - c[0]))
    energy1 = (wp1 ** 2 * WA).sum() / np.pi
    # chord readings
    vc, _ = net(th, CX, CY, CZ)
    cst = torch.where(CZ < 15.0, c[0], c[-1])
    wpc = (1 - CX ** 2 - CY ** 2) * (vc - cst)
    chord = torch.zeros(len(y_obs)).index_add(0, CID, CW * wpc)
    pred = a0 * (B7 + th[-2] * D7) + chord
    return res, pred, a0, energy1


SIG_PHYS = 2e-4
SIG_W = 1.0
SIG_E = 0.10          # energy prior: RMS disturbance at 5D about 10% of mean velocity


def neg_log_post(th, mode):
    res, pred, a0, e1 = fields(th)
    U = 0.5 * (res ** 2).sum() / SIG_PHYS ** 2 + 0.5 * (th[:-2] ** 2).sum() / SIG_W ** 2 + 0.5 * th[-2] ** 2
    if mode == "summaries":
        q_pred = torch.stack([(GC_W[:4] * pred[:4]).sum(), (GC_W[4:] * pred[4:]).sum()])
        q_obs = torch.stack([(GC_W[:4] * YOBS[:4]).sum(), (GC_W[4:] * YOBS[4:]).sum()])
        U = U + 0.5 * ((q_pred - q_obs) ** 2).sum() / (NOISE * 0.55 / np.pi) ** 2
    else:
        U = U + 0.5 * ((pred - YOBS) ** 2).sum() / NOISE ** 2
    if mode == "direct+energy":
        U = U + 0.5 * e1 / SIG_E ** 2
    return U, res, pred, a0


def train_map(mode, steps=6000, seed=0):
    torch.manual_seed(seed)
    th = init_theta().requires_grad_(True)
    opt = torch.optim.Adam([th], lr=3e-3)
    sched = torch.optim.lr_scheduler.StepLR(opt, 2000, 0.3)
    for it in range(steps):
        opt.zero_grad(); U, res, pred, a0 = neg_log_post(th, mode); U.backward(); opt.step(); sched.step()
    lb = torch.optim.LBFGS([th], lr=0.5, max_iter=400, history_size=50, line_search_fn="strong_wolfe")
    def closure():
        lb.zero_grad(); U = neg_log_post(th, mode)[0]; U.backward(); return U
    lb.step(closure)
    U, res, pred, a0 = neg_log_post(th, mode)
    return th.detach(), float(U), float(a0), float(res.abs().mean()), float((pred - YOBS).abs().max())


def hmc(th0, mode, n_samples, burn, L=12, eps0=2e-4, seed=1):
    torch.manual_seed(seed)
    th = th0.clone(); eps = eps0
    def grad(t):
        t = t.clone().requires_grad_(True); U = neg_log_post(t, mode)[0]
        g, = torch.autograd.grad(U, t); return float(U), g
    U, g = grad(th)
    a0s, acc, accs = [], 0, []
    for it in range(n_samples + burn):
        p = torch.randn_like(th); H0 = U + 0.5 * (p ** 2).sum()
        t, gg, pp = th.clone(), g.clone(), p.clone()
        pp = pp - 0.5 * eps * gg
        for l in range(L):
            t = t + eps * pp
            Un, gg = grad(t)
            if l < L - 1:
                pp = pp - eps * gg
        pp = pp - 0.5 * eps * gg
        H1 = Un + 0.5 * (pp ** 2).sum()
        a = float(torch.exp(torch.clamp(torch.tensor(H0 - H1), max=0.0)))
        ok = np.random.rand() < a if np.isfinite(H1) else False
        if ok:
            th, U, g = t, Un, gg; acc += 1
        accs.append(a)
        if it < burn:                                        # adapt the step towards ~65% acceptance
            eps *= np.exp(0.05 * (a - 0.65))
        else:
            a0s.append(float(th[-1]))
        if it % 200 == 0:
            print(f"  {mode} hmc it {it} eps {eps:.2e} acc {np.mean(accs[-200:]):.2f} a0 {float(th[-1]):.5f}", flush=True)
    return np.array(a0s), eps, float(np.mean(accs[burn:]))


if __name__ == "__main__":
    out = {"case": "4-path meters at 5D and 10D, second rotated 45 deg", "omega": OMEGA, "noise": NOISE,
           "sigma_phys": SIG_PHYS, "sigma_weights": SIG_W, "sigma_energy": SIG_E, "params": NPAR,
           "readings": y_obs.tolist()}
    # conventional and exact physics-based (linear-Gaussian) estimates on the same noisy readings
    BM = Basis(M=8, N=6); G_M = BM.prior_cov(rms=0.25, p=1.5)
    D = Design(BM, ST, G_M, noise=NOISE, omega=OMEGA)
    gd, var = D.gls()
    gc = D.conventional()
    C = np.zeros((2, 8)); C[0, :4] = ST[0].w / np.pi; C[1, 4:] = ST[1].w / np.pi
    cb = C @ D.b; h = np.linalg.solve(C @ D.Sig @ C.T, cb); h /= cb @ h; gs = C.T @ h
    out["conventional_err_pct"] = float(100 * (gc @ y_obs - 1))
    out["exact_direct_err_pct"] = float(100 * (gd @ y_obs - 1))
    out["exact_direct_sd_pct"] = float(100 * np.sqrt(var))
    out["exact_summaries_err_pct"] = float(100 * (gs @ y_obs - 1))
    out["exact_summaries_sd_pct"] = float(100 * np.sqrt(gs @ D.Sig @ gs))
    print({k: v for k, v in out.items() if "pct" in k}, flush=True)

    t0 = time.time()
    for mode in ("summaries", "direct", "direct+energy"):
        runs = [train_map(mode, seed=s) for s in range(3)]
        out[f"map_{mode}"] = [{"U": r[1], "a0_err_pct": 100 * (r[2] - Q_TRUE), "mean_abs_residual": r[3],
                               "max_reading_misfit": r[4]} for r in runs]
        print(mode, [(round(100 * (r[2] - 1), 4), round(r[3], 6), round(r[4], 5)) for r in runs], f"{time.time() - t0:.0f}s", flush=True)
        if mode != "summaries":
            best = min(runs, key=lambda r: r[1])
            n_s = int(os.environ.get("NSAMP", "1500")); n_b = int(os.environ.get("NBURN", "500"))
            a0s, eps, acc = hmc(best[0], mode, n_s, n_b)
            np.save(os.path.join(HERE, f"bpinn_samples_{mode.replace('+', '_')}{'_swirl' if OMEGA else ''}.npy"), a0s)
            e = 100 * (a0s - Q_TRUE)
            out[f"hmc_{mode}"] = {"samples": n_s, "burn": n_b, "eps": eps, "acceptance": acc,
                                  "mean_err_pct": float(e.mean()), "sd_pct": float(e.std()),
                                  "ci95_pct": [float(np.percentile(e, 2.5)), float(np.percentile(e, 97.5))],
                                  "truth_inside_ci95": bool(np.percentile(e, 2.5) <= 0 <= np.percentile(e, 97.5)),
                                  "trace_err_pct": e[::5].tolist()}
            print(mode, "HMC", {k: v for k, v in out[f"hmc_{mode}"].items() if k != "trace_err_pct"}, f"{time.time() - t0:.0f}s", flush=True)
        with open(os.path.join(HERE, f"bpinn{'_swirl' if OMEGA else ''}.json"), "w") as fh:
            json.dump(out, fh, indent=2)
    print("done", f"{time.time() - t0:.0f}s")
