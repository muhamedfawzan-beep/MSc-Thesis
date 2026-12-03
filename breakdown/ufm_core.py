"""Shared numerics for the UFM breakdown figures.

Conventions follow rung1_ufm_quadrature_validation.ipynb: a path reports the chord
AVERAGE of the measured velocity, and the meter forms Q = 2 R^2 sum_i w_i vbar_i with
Gauss-Chebyshev (second kind) nodes and weights. R = 1 throughout (lengths are y/R).
"""
import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy.special import jv

# ---------------------------------------------------------------- quadrature
def gauss_chebyshev2(n):
    i = np.arange(1, n + 1)
    th = i * np.pi / (n + 1)
    return np.cos(th), (np.pi / (n + 1)) * np.sin(th) ** 2


_GL = {}
def _gl(n):
    if n not in _GL:
        _GL[n] = leggauss(n)
    return _GL[n]


def _graded(n, p=7):
    """Nodes/weights on [0,1] for t = 1 - tau^p, which removes a (1-t)^(1/p) branch point."""
    s, w = _gl(n)
    tau = 0.5 * (s + 1.0)
    wt = 0.5 * w
    return 1.0 - tau ** p, wt * p * tau ** (p - 1)


def chord_average(f, y, n=400, p=7):
    """Average of f(x, y) along the chord at height y (both half-chords graded to the wall)."""
    L = np.sqrt(1.0 - y ** 2)
    t, wt = _graded(n, p)
    x = L * t
    return 0.5 * (np.sum(wt * f(x, np.full_like(x, y))) + np.sum(wt * f(-x, np.full_like(x, y))))


def Q_meter(f, n_paths=4, heights=None, n=400):
    yh, wq = gauss_chebyshev2(n_paths)
    if heights is not None:
        yh = heights
    vbar = np.array([chord_average(f, y, n) for y in yh])
    return 2.0 * np.sum(wq * vbar), vbar


def Q_true(f, nr=400, nth=512, p=7):
    """Exact-to-quadrature flow rate over the unit disc (graded radial rule, periodic in theta)."""
    r, wr = _graded(nr, p)
    th = np.linspace(0, 2 * np.pi, nth, endpoint=False)
    Rr, Tt = np.meshgrid(r, th, indexing="ij")
    vals = f(Rr * np.cos(Tt), Rr * np.sin(Tt))
    return np.sum(wr[:, None] * Rr * vals) * (2 * np.pi / nth)


def Q_axisym(g, nr=600, p=7):
    r, wr = _graded(nr, p)
    return 2 * np.pi * np.sum(wr * r * g(r))


# ---------------------------------------------------------------- profiles
def power_law(m):
    return lambda x, y: np.clip(1.0 - np.hypot(x, y), 0.0, None) ** (1.0 / m)


def eccentric_power_law(m, dx, dy):
    """Profile whose iso-velocity lines are nested circles. Level t=1 is the pipe wall,
    level t=0 is the peak at (dx, dy). Circle of level t has radius t, centre (1-t)(dx, dy)."""
    d2 = dx * dx + dy * dy
    def f(x, y):
        px, py = x - dx, y - dy
        b = dx * px + dy * py
        c = px * px + py * py
        a = 1.0 - d2
        t = (b + np.sqrt(b * b + a * c)) / a
        return np.clip(1.0 - t, 0.0, None) ** (1.0 / m)
    return f


def womersley(alpha):
    beta = alpha * np.exp(3j * np.pi / 4)
    J0b = jv(0, beta)
    return lambda r: 1.0 - jv(0, beta * r) / J0b


def U(n, y):
    th = np.arccos(np.clip(y, -1, 1))
    s = np.sin(th)
    return np.where(np.abs(s) < 1e-14, (n + 1.0) * np.sign(y) ** n, np.sin((n + 1) * th) / np.where(s == 0, 1, s))
