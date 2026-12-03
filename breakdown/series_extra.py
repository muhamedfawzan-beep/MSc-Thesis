"""Supplement to test_series.py: does a second meter add information, or does it only help
because it sits further from the disturbance? Compares each pair with its downstream meter alone.
Writes series_extra.json."""
import json, os
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
src = open(os.path.join(HERE, "test_series.py")).read()
exec(src[:src.index("LAYOUTS = {")])

out = {}
for noise in (0.003, 0.0005):
    tag = f"noise {noise}"
    out[tag] = {}
    def best(st):
        g = estimators(st, 0.0, NU_HAT, noise)["direct + physics"]
        return evaluate(g, st, "out-of-family", NU_HAT, 0.0, noise)[2]
    def conv(st):
        g = estimators(st, 0.0, NU_HAT, noise)["conventional"]
        return evaluate(g, st, "out-of-family", NU_HAT, 0.0, noise)[2]
    for z1, z2 in ((2, 7), (3, 8), (5, 6), (5, 10), (10, 15)):
        pair = [meter(z1), meter(z2, ang=45)]
        down = [meter(z2, ang=45)]
        up = [meter(z1)]
        out[tag][f"{z1}D+{z2}D"] = {"pair_best": best(pair), "downstream_alone_best": best(down),
                                    "upstream_alone_best": best(up), "pair_conventional": conv(pair),
                                    "downstream_alone_conventional": conv(down)}
    out[tag]["single_4path_by_distance"] = {f"{z}D": (conv([meter(z)]), best([meter(z)])) for z in (2, 3, 5, 7, 10, 15, 20)}
    out[tag]["single_8path_by_distance"] = {f"{z}D": (conv([meter(z, 8)]), best([meter(z, 8)])) for z in (2, 3, 5, 7, 10)}
for k, v in out.items():
    print(k)
    for kk, vv in v.items():
        print("  ", kk, json.dumps(vv, default=lambda x: round(x, 3)) if isinstance(vv, dict) else vv)
json.dump(out, open(os.path.join(HERE, "series_extra.json"), "w"), indent=1)
