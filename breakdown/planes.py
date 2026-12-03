"""Does rotating path planes act like extra camera angles? Error of K planes x n paths.
Run: python planes.py   (writes planes.json)"""
import json, numpy as np
from ufm_core import gauss_chebyshev2, chord_average, Q_true, power_law, eccentric_power_law
f17 = power_law(7)

def bend_like(x, y, a1=0.30, a2=0.25, a3=0.10, a4=0.08):
    r = np.hypot(x, y); t = np.arctan2(y, x)
    return f17(x, y) * (1 + a1*r*np.cos(t) + a2*r**2*np.cos(2*(t - 0.35)) + a3*r**3*np.cos(3*t) + a4*r**4*np.cos(4*(t + 0.2)))

def rot(f, th):
    c, s = np.cos(th), np.sin(th)
    return lambda x, y: f(c*x - s*y, s*x + c*y)

def meter(f, K, n, th0):
    y, w = gauss_chebyshev2(n)
    return np.mean([2 * w @ np.array([chord_average(rot(f, th0 + k*np.pi/K), yy, 300, 7) for yy in y]) for k in range(K)])

FIELDS = {"eccentric 0.2R": eccentric_power_law(7, 0.2*np.cos(0.5), 0.2*np.sin(0.5)), "bend-like m=1..4": bend_like}
th0s = np.linspace(0, np.pi, 13)[:-1]
out = {}
for name, f in FIELDS.items():
    Qt = Q_true(f, 400, 512, 7); row = {}
    for K, n in [(1, 4), (2, 4), (3, 4), (4, 4), (1, 8), (1, 16), (2, 2), (4, 2)]:
        e = [100*(meter(f, K, n, t)/Qt - 1) for t in th0s]
        row[f"{K}x{n}"] = [float(min(e)), float(max(e))]
    out[name] = row
    print(name); [print(f"  {k:5s} planes x paths: error range over orientation {v[0]:+.3f} .. {v[1]:+.3f} %") for k, v in row.items()]
json.dump(out, open("planes.json", "w"), indent=2)
