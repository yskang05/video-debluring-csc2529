"""RQ3 / severity figure: PSNR gain over RGB (masked) on v1 vs v2, vs blur size, vs scene depth.

v1-vs-v2 uses the teammate's in5 seed-13 evals (results/*/eval/per_frame_v{1,2}.csv, same env for both sets);
severity / depth use the 3-seed in5 sweep (outputs/sweep_in_c192). Usage: python outputs/plot_rq3.py out.png
"""
import glob, sys
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt

V = {"rgb_kinfilm": ("RGB+K", "#eb6834"), "rgbd": ("RGB+D", "#1baf7a"), "rgbd_kinfilm": ("RGB+D+K", "#eda100")}
TM = {"rgb": "rgb_data-v2_in-5frames", "rgb_kinfilm": "rgb-k_data-v2_in-5frames", "rgbd": "rgb-d_data-v2_in-5frames",
      "rgbd_kinfilm": "rgbd-k_data-v2_in-5frames"}
key = ["clip", "frame"]
fig, ax = plt.subplots(1, 3, figsize=(15, 4.3))
# (a) v1 vs v2
rows = []
for d in ["v1", "v2"]:
    base = pd.read_csv(f"results/{TM['rgb']}/eval/per_frame_{d}.csv").set_index(key).psnr_masked
    for v in V:
        g = pd.read_csv(f"results/{TM[v]}/eval/per_frame_{d}.csv").set_index(key).psnr_masked - base
        rows.append((d, v, g.mean()))
r = pd.DataFrame(rows, columns=["d", "v", "g"]); print(r.pivot(index="v", columns="d", values="g").round(3))
w = 0.38
for i, d in enumerate(["v1", "v2"]):
    x = np.arange(3) + (i - .5) * w
    bars = ax[0].bar(x, r[r.d == d].g, w - .04, color=[V[v][1] for v in V], alpha=.55 if d == "v1" else 1,
                     hatch="//" if d == "v1" else None, edgecolor="white")
    for b, y in zip(bars, r[r.d == d].g): ax[0].text(b.get_x() + b.get_width() / 2, y + .02, f"{y:.2f}", ha="center", fontsize=8)
ax[0].set_xticks(range(3), [V[v][0] for v in V]); ax[0].set_title("Gain over RGB: v1 (hatched) vs v2 (+rotation)")
ax[0].set_ylabel("dB")
# (b, c) sweep in5, 3 seeds, v2
df = pd.concat(pd.read_csv(f) for f in glob.glob("outputs/sweep_in_c192/*_v2_in5_seed*/clean/per_frame.csv"))
k2 = ["seed", "clip", "frame"]
base = df[df.variant == "rgb"].set_index(k2)
for j, (col, edges, lab) in enumerate([("blur_px", [0, 5, 10, 15, 20, 30, 1e9], "blur size (px)"),
                                       ("depth_median_m", [0, .15, .2, .25, .3, .4, 9], "median scene depth (m)")], 1):
    b = pd.cut(base[col], edges)
    cnt = b.value_counts(sort=False)
    for v, (l, c) in V.items():
        g = (df[df.variant == v].set_index(k2).psnr_masked - base.psnr_masked).groupby(b, observed=True).mean()
        ax[j].plot(range(len(g)), g.values, color=c, lw=2, marker="o", ms=7, label=l)
    names = [f"{e.left:g}-{e.right:g}" if e.right < 100 else f">{e.left:g}" for e in g.index]
    ax[j].set_xticks(range(len(g)), [f"{n}\n(n={cnt[e]//3})" for n, e in zip(names, g.index)], fontsize=8)
    ax[j].set_xlabel(lab); ax[j].set_title(f"Gain over RGB vs {lab.split(' (')[0]} (v2, 3 seeds)")
    ax[j].axhline(0, color="#999", lw=1)
ax[1].legend(frameon=False)
for a in ax: a.grid(alpha=.25, axis="y"); a.spines[["top", "right"]].set_visible(False)
fig.tight_layout(); fig.savefig(sys.argv[1], dpi=130)
