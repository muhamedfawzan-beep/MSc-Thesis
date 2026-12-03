"""Figure b3 (redrawn from series.json): meters in series at two noise levels, swirl off, out-of-family flows."""
import json, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
HERE = os.path.dirname(os.path.abspath(__file__)); OUT = os.path.join(HERE, "fig")
exec(open(os.path.join(HERE, "make_b5.py")).read().split("R = json.load")[0].split("HERE =")[1].split("\n", 1)[1])
C = json.load(open(os.path.join(HERE, "series.json")))["cases"]
show = ["one 4-path meter at 5D", "one 4-path meter at 10D", "one 8-path meter at 5D", "4-path meters at 5D and 10D, aligned",
        "4-path meters at 5D and 10D, 45° apart", "4-path meters at 5D and 6D, 45° apart", "4-path meters at 5D, 10D and 15D"]
est = [("conventional", SLATE), ("summaries + physics", AMBER), ("direct + physics", TEAL)]
fig, axs = plt.subplots(1, 2, figsize=(14, 5.0), sharey=True)
for ax, noise, lab in zip(axs, ("0.003", "0.0005"), ("0.3", "0.05")):
    y = np.arange(len(show))
    for j, (k, c) in enumerate(est):
        vals = [C[f"{s} | swirl off | noise {noise}"][k]["out-of-family"][2] for s in show]
        ax.barh(y + (j - 1) * 0.26, vals, height=0.25, color=c, label=k)
    unav = [C[f"{s} | swirl off | noise {noise}"].get("unavoidable_pct") for s in show]
    ax.set_yticks(y); ax.set_yticklabels(show, fontsize=9); ax.invert_yaxis()
    ax.set_xlabel("flow-rate error, root-mean-square (%)")
    ax.set_title(f"Path noise {lab}% of mean velocity")
handles, labels = axs[0].get_legend_handles_labels()
fig.legend(handles, labels, loc="lower center", ncol=3, fontsize=9.5, bbox_to_anchor=(0.55, -0.04))
fig.subplots_adjust(bottom=0.2)
fig.savefig(os.path.join(OUT, "b3_series.png")); plt.close(fig)
print("ok")
