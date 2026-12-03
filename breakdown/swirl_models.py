"""Swirl models for the revised Section 5.5.

thesis_pair   superposed Lamb-Oseen vortices at (0, +-Y0), core RC   (as in the thesis; leaks through the wall)
image_pair    same pair plus circle-theorem image vortices at R^2/Y0 (wall-normal velocity < 0.1% of centreline)
noslip_pair   stream function (1 - r^2)^2 * psi_pair: exactly impermeable and no-slip at the wall
poly_dean     classical low-order Dean cell pair, psi = (1 - r^2)^2 y
All return (u, v) for unit strength; the caller scales to a swirl angle.
"""
import numpy as np
from scipy.special import exp1

Y0, RC = 0.45, 0.30

def _lo(x, y, xv, yv, s, rc):
    dx = x - xv; dy = y - yv; r2 = dx * dx + dy * dy
    k = s * (1 - np.exp(-r2 / rc ** 2)) / np.where(r2 > 0, r2, 1) / (2 * np.pi)
    return -k * dy, k * dx

def thesis_pair(x, y, y0=Y0, rc=RC):
    u1, v1 = _lo(x, y, 0, y0, 1, rc); u2, v2 = _lo(x, y, 0, -y0, -1, rc)
    return u1 + u2, v1 + v2

def image_pair(x, y, y0=Y0, rc=RC):
    u, v = thesis_pair(x, y, y0, rc); ui, vi = thesis_pair(x, y, 1 / y0, rc)
    return u - ui, v - vi

def _psi_lo(x, y, yv, rc):
    q = (x * x + (y - yv) ** 2) / rc ** 2
    q = np.maximum(q, 1e-300)
    return (np.log(q) + exp1(q)) / (4 * np.pi)          # stream function of a unit Lamb-Oseen vortex

def _psi_noslip(x, y, y0=Y0, rc=RC):
    return (1 - x * x - y * y) ** 2 * (_psi_lo(x, y, y0, rc) - _psi_lo(x, y, -y0, rc))

def noslip_pair(x, y, h=1e-6):
    u = (_psi_noslip(x, y + h) - _psi_noslip(x, y - h)) / (2 * h)
    v = -(_psi_noslip(x + h, y) - _psi_noslip(x - h, y)) / (2 * h)
    return -u, -v          # sign chosen so the centreline jet runs in +x, as in the thesis pair

def poly_dean(x, y):
    r2 = x * x + y * y
    return (1 - r2) * (1 - r2 - 4 * y * y), -(-4 * x * y * (1 - r2))

def rotate(model, deg):
    """Same pair with the bend plane rotated by deg about the pipe axis."""
    c, s = np.cos(np.radians(deg)), np.sin(np.radians(deg))
    def f(x, y):
        u, v = model(c * x + s * y, -s * x + c * y)
        return c * u - s * v, s * u + c * v
    return f

MODELS = {"thesis_pair": thesis_pair, "image_pair": image_pair, "noslip_pair": noslip_pair, "poly_dean": poly_dean}
