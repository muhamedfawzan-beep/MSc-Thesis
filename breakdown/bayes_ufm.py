"""Bayesian model of a chordal ultrasonic flow meter downstream of a disturbance.

Everything here is linear and Gaussian, so the posterior is exact. The B-PINN in
bpinn_series.py is checked against these numbers.

Units: pipe radius R = 1, mean velocity of the reference profile = 1, so Q = pi * a0.
Axial positions z are in radii; z_D = z / 2 is in diameters.

The axial velocity at a station is
    w(x, y, z) = a0 * base(r) + sum_k theta_k(z) * phi_k(x, y)
where base is the developed 1/n power law scaled to unit mean velocity and every phi_k
carries zero net flow. So the flow rate depends on a0 alone, and the disturbance
modes only matter through how the paths see them.

Development physics (a parabolised eddy-viscosity model, linearised about a uniform
advection speed):  dw'/dz + omega(z) dw'/dtheta = nu_hat * Lap_perp(w') - g(z),
with w' = 0 at the wall and zero net flux. Its exact modes are
    m = 0:  J0(k r) - J0(k),           k a root of J2  (the zero-flux condition)
    m >= 1: J_m(k r) cos/sin(m theta), k a root of J_m (no-slip)
and mode k decays as exp(-nu_hat k^2 z) while the swirl rotates the m-th harmonic by
m * psi(z).
"""
import warnings
import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy.special import jv, jn_zeros
from ufm_core import gauss_chebyshev2, chord_average

# numpy 2.0 with Apple Accelerate raises spurious FP warnings inside matmul; results are checked finite
warnings.filterwarnings("ignore", message=".*encountered in matmul", category=RuntimeWarning)

NU_HAT = 0.0028   # nu_t / (U R): mean eddy viscosity ~0.07 u_tau R with u_tau/U ~ 0.04


def q_n(n):
    """Flow rate of (1 - r)^(1/n) on the unit disc."""
    return 2 * np.pi * n * n / ((n + 1) * (2 * n + 1))


def base_fn(n):
    s = np.pi / q_n(n)
    return lambda x, y: s * np.clip(1.0 - np.hypot(x, y), 0.0, None) ** (1.0 / n)


class Basis:
    """Zero-flux disturbance modes, each scaled to unit RMS over the disc."""

    def __init__(self, M=8, N=6):
        self.M, self.N = M, N
        modes = []
        for n, k in enumerate(jn_zeros(2, N), 1):
            modes.append(("m0", 0, n, k))
        for m in range(1, M + 1):
            for n, k in enumerate(jn_zeros(m, N), 1):
                modes.append(("cos", m, n, k))
                modes.append(("sin", m, n, k))
        self.modes = modes
        self.P = len(modes)
        self.k = np.array([md[3] for md in modes])
        self.m = np.array([md[1] for md in modes])
        # RMS normalisation on a polar grid
        rg, wr = leggauss(120); rg = 0.5 * (rg + 1); wr = 0.5 * wr
        tg = np.linspace(0, 2 * np.pi, 256, endpoint=False)
        R, T = np.meshgrid(rg, tg, indexing="ij")
        self.scale = np.ones(self.P)
        raw = self._raw(R.ravel() * np.cos(T.ravel()), R.ravel() * np.sin(T.ravel()))
        wA = (wr[:, None] * R * (2 * np.pi / 256)).ravel()
        self.scale = 1.0 / np.sqrt((wA[:, None] * raw ** 2).sum(0) / np.pi)
        self.flux_check = (wA[:, None] * raw * self.scale).sum(0)

    def _raw(self, x, y):
        r = np.hypot(x, y); t = np.arctan2(y, x)
        out = np.empty((x.size, self.P))
        for i, (kind, m, n, k) in enumerate(self.modes):
            if kind == "m0":
                out[:, i] = jv(0, k * r) - jv(0, k)
            elif kind == "cos":
                out[:, i] = jv(m, k * r) * np.cos(m * t)
            else:
                out[:, i] = jv(m, k * r) * np.sin(m * t)
        out[r > 1] = 0.0
        return out

    def eval(self, x, y):
        x = np.atleast_1d(x).ravel(); y = np.atleast_1d(y).ravel()
        return self._raw(x, y) * self.scale

    # ---------------------------------------------------------- measurement
    def chord_rows(self, offsets, angles, ngl=64):
        """Chord averages of every mode for paths at signed offset p and chord direction alpha."""
        s, ws = leggauss(ngl)
        rows = np.empty((len(offsets), self.P))
        for i, (p, a) in enumerate(zip(offsets, angles)):
            L = np.sqrt(1 - p * p); xs = L * s
            x = xs * np.cos(a) - p * np.sin(a); y = xs * np.sin(a) + p * np.cos(a)
            rows[i] = 0.5 * ws @ self.eval(x, y)
        return rows

    # ---------------------------------------------------------- physics
    def evolve(self, z, psi=0.0, nu_hat=NU_HAT):
        """Matrix taking bend-exit amplitudes to amplitudes at distance z (radii); psi = swirl rotation."""
        E = np.diag(np.exp(-nu_hat * self.k ** 2 * z))
        i = 0
        while i < self.P:
            kind, m = self.modes[i][0], self.modes[i][1]
            if kind == "cos":
                c, s = np.cos(m * psi), np.sin(m * psi)
                d = E[i, i]
                E[i:i + 2, i:i + 2] = d * np.array([[c, -s], [s, c]])
                i += 2
            else:
                i += 1
        return E

    def prior_cov(self, rms=0.25, p=1.5):
        """Bend-exit disturbance prior: independent modes, std ~ k^-p, total RMS = rms (fraction of mean velocity)."""
        s = self.k ** (-p)
        s *= rms / np.sqrt((s ** 2).sum())
        return np.diag(s ** 2)


_BR = {}
def base_reading(offsets, n=7):
    key = (tuple(np.round(offsets, 10)), n)
    if key not in _BR:
        f = base_fn(n)
        _BR[key] = np.array([chord_average(f, abs(p), 400, max(n, 1)) for p in offsets])
    return _BR[key]


def shape_reading(offsets, n=7):
    """Chord readings of d(base_n)/dn: a zero-flux change of the developed profile with Reynolds number."""
    return 0.5 * (base_reading(offsets, n + 1) - base_reading(offsets, n - 1))


def shape_fn(n=7):
    f1, f0 = base_fn(n + 1), base_fn(n - 1)
    return lambda x, y: 0.5 * (f1(x, y) - f0(x, y))


# ------------------------------------------------------------------ layouts
def plane(n_paths, angle=0.0):
    """Gauss-Chebyshev plane rotated by `angle` (chord direction). Returns offsets, angles, weights."""
    y, w = gauss_chebyshev2(n_paths)
    return list(y), [angle] * n_paths, 2 * w


class Station:
    def __init__(self, z, offsets, angles, weights=None):
        self.z, self.p, self.a = z, list(offsets), list(angles)
        self.w = None if weights is None else np.asarray(weights)


def swirl_angle(z, omega=0.0, Ls=100.0):
    """Rotation of the pattern after distance z for solid-body swirl decaying over Ls radii."""
    return omega * Ls * (1 - np.exp(-z / Ls)) if omega else 0.0


# ------------------------------------------------------------------ estimators
class Design:
    """A set of stations, with the exact linear-Gaussian quantities needed for Q."""

    def __init__(self, B, stations, Gp, noise=0.003, omega=0.0, nu_hat=NU_HAT, n_base=7, shape_sd=1.0):
        """shape_sd: uncertainty of the developed-profile exponent n (Reynolds number), in units of n."""
        self.B, self.st, self.noise = B, stations, noise
        rows, b, d = [], [], []
        for s in stations:
            Fp = B.chord_rows(s.p, s.a) @ B.evolve(s.z, swirl_angle(s.z, omega), nu_hat)
            rows.append(Fp); b.append(base_reading(s.p, n_base)); d.append(shape_reading(s.p, n_base))
        self.Fp = np.vstack(rows); self.b = np.concatenate(b); self.d = np.concatenate(d)
        self.Gp, self.shape_sd = Gp, shape_sd
        self.S = self.Fp @ Gp @ self.Fp.T + shape_sd ** 2 * np.outer(self.d, self.d)   # reading covariance
        self.Sig = self.S + noise ** 2 * np.eye(len(self.b))

    # best linear unbiased estimate of a0 (flat prior on Q): generalised least squares
    def gls(self):
        Si_b = np.linalg.solve(self.Sig, self.b)
        var = 1.0 / (self.b @ Si_b)
        return Si_b * var, var                     # weights g: a0_hat = g @ y

    def sigma_Q(self):
        return 100 * np.sqrt(self.gls()[1])       # % of Q

    def sigma_Q_noisefree(self):
        Sr = self.S + 1e-12 * np.eye(len(self.b))
        return 100 / np.sqrt(self.b @ np.linalg.solve(Sr, self.b))

    def conventional(self):
        """Each station's own Gauss-Chebyshev estimate, averaged over stations. Returns weights g on y."""
        g = []
        for s in self.st:
            w = s.w if s.w is not None else plane(len(s.p))[2]
            g.append(w / np.pi / len(self.st))   # a0_hat = Q_hat / pi
        g = np.concatenate(g)
        return g

    def conv_stats(self):
        g = self.conventional()
        bias = 100 * (g @ self.b - 1)
        sd = 100 * np.sqrt(g @ self.Sig @ g)
        return bias, sd

    def null_field(self):
        """Most probable zero-flux disturbance that mimics a +1 change in mean velocity on every path.
        Returns (theta, eta): bend-exit amplitudes and profile-shape amplitude, so that
        base - sum(theta phi) - eta * shape  is read as zero by every path."""
        Sr = self.S + 1e-12 * np.eye(len(self.b))
        u = np.linalg.solve(Sr, self.b)
        return self.Gp @ self.Fp.T @ u, self.shape_sd ** 2 * (self.d @ u)
