"""Training crop 192 vs 256 (full frame) and sharp vs blurred depth (train+test), in5, mean ± std over 3 seeds.
Reads outputs/sweep_c256/run_means.csv. Usage: python outputs/plot_c256_dblur.py out.png"""
import sys
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
r = pd.read_csv("outputs/sweep_c256/run_means.csv")
a = r.groupby(["cfg", "variant"]).psnr_masked.agg(["mean", "std"])
V = [("rgb", "RGB"), ("rgb_kinfilm", "RGB+K"), ("rgbd", "RGB+D"), ("rgbd_kinfilm", "RGB+D+K")]
C = [("c192", "train crop 192", "#9fc3ee", None), ("c256", "train full 256", "#2a78d6", None),
     ("c256_dblur", "256 + blurred depth", "#eb6834", "//")]
fig, ax = plt.subplots(figsize=(8, 4.2)); w = .27
for i, (c, lab, col, h) in enumerate(C):
    xs, ys, es = [], [], []
    for j, (v, _) in enumerate(V):
        if (c, v) in a.index: xs.append(j + (i - 1) * w); ys.append(a.loc[(c, v), "mean"]); es.append(a.loc[(c, v), "std"])
    b = ax.bar(xs, ys, w - .03, yerr=es, color=col, hatch=h, edgecolor="white", label=lab, capsize=3)
    for bb, y in zip(b, ys): ax.text(bb.get_x() + bb.get_width() / 2, y + .08, f"{y:.2f}", ha="center", fontsize=7.5)
ax.axhline(28.61, color="#888", lw=1, ls="-.", label="blurred input")
ax.set_xticks(range(4), [l for _, l in V]); ax.set_ylim(28, 33.8); ax.set_ylabel("masked PSNR (dB) ↑")
ax.set_title("5 input frames, v2 test, mean ± std over 3 seeds"); ax.legend(frameon=False, fontsize=8, loc="upper left")
ax.spines[["top", "right"]].set_visible(False); ax.grid(alpha=.25, axis="y")
fig.tight_layout(); fig.savefig(sys.argv[1], dpi=130)
