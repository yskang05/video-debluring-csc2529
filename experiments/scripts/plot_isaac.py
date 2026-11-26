"""Unseen-scene (Isaac) results: masked PSNR per scene for each model (mean ± std over 3 seeds), vs the blurred input.

Usage (repo root): python outputs/isaac_eval/plot_isaac.py
Writes outputs/isaac_eval/{summary.csv, isaac_unseen.png}.
"""
import glob
import os.path as osp

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

O = "outputs/isaac_eval"
SCENES: dict[str, str] = {"isaac_kitchen_with_orange_v2": "Kitchen w/ orange\n(LIBERO motion)",
                          "isaac_lightwheel_toyroom_v2": "Toyroom\n(LIBERO motion)",
                          "isaaclab_stack_v2": "Cube stack\n(new motion)"}
# (run prefix, run suffix, label, colour, hatch)
MODELS: list[tuple[str, str, str, str, str]] = [
    ("rgb", "", "RGB (192)", "#8fb6e8", ""), ("rgbd_kinfilm", "", "RGB+D+K (192)", "#f3c766", ""),
    ("rgb", "_c256", "RGB (256)", "#2a78d6", ""), ("rgbd_kinfilm", "_c256", "RGB+D+K (256)", "#eda100", ""),
    ("rgbd_kinfilm", "_c256_dblur", "RGB+D+K blurred depth (256)", "#eda100", "//")]


def load(run: str) -> pd.DataFrame:
    """Per-frame rows of one run, with the dataset name normalised (the _dblur symlink sets map to the sharp name)."""
    fs = glob.glob(f"{O}/{run}/per_frame_*.csv")
    df = pd.concat([pd.read_csv(f) for f in fs]) if fs else pd.DataFrame()
    if len(df):
        df["dataset"] = df["dataset"].str.replace("_dblur", "", regex=False)
    return df


rows = []
blur = load("blur_input")
for d in SCENES:
    rows.append(dict(model="Blurred input", scene=d, seed=0, psnr_masked=blur[blur.dataset == d].psnr_masked.mean()))
for pre, suf, lab, _, _ in MODELS:
    for s in (13, 10, 17):
        df = load(f"{pre}_v2_in5_seed{s}{suf}")
        for d in SCENES:
            x = df[df.dataset == d] if len(df) else df
            if len(x):
                rows.append(dict(model=lab, scene=d, seed=s, psnr_masked=x.psnr_masked.mean(),
                                 ssim_masked=x.ssim_masked.mean(), lpips_masked=x.lpips_masked.mean()))
res = pd.DataFrame(rows)
summ = res.groupby(["model", "scene"]).agg(psnr=("psnr_masked", "mean"), std=("psnr_masked", "std"),
                                            ssim=("ssim_masked", "mean"), lpips=("lpips_masked", "mean"),
                                            n=("seed", "count")).reset_index()
summ.round(4).to_csv(f"{O}/summary.csv", index=False)
print(summ.pivot(index="model", columns="scene", values="psnr").round(2).to_string())

fig, ax = plt.subplots(figsize=(11, 4.6))
w = 0.8 / (len(MODELS) + 1)
x = np.arange(len(SCENES))
for i, (lab, c, h) in enumerate([("Blurred input", "#b9b8b3", "")] + [(m[2], m[3], m[4]) for m in MODELS]):
    s = summ[summ.model == lab].set_index("scene").reindex(list(SCENES))
    ax.bar(x + (i - len(MODELS) / 2) * w, s.psnr, w * 0.92, yerr=s["std"].fillna(0), color=c, hatch=h,
           edgecolor="white" if not h else "#7a5a00", lw=0.6, capsize=2, label=lab)
    for xi, v in zip(x + (i - len(MODELS) / 2) * w, s.psnr):
        if np.isfinite(v):
            ax.text(xi, v + 0.15, f"{v:.1f}", ha="center", va="bottom", fontsize=7.5, color="#333")
ax.set_xticks(x, list(SCENES.values()))
lo = np.nanmin(summ.psnr) - 1.5
ax.set_ylim(lo, np.nanmax(summ.psnr) + 1.2)
ax.set_ylabel("masked PSNR (dB) ↑")
ax.set_title("Unseen Isaac Sim scenes (trained on LIBERO v2 only, in5) — mean ± std over 3 seeds")
ax.grid(axis="y", alpha=.25); ax.spines[["top", "right"]].set_visible(False)
ax.legend(frameon=False, fontsize=8.5, ncol=3, loc="upper right")
fig.tight_layout(); fig.savefig(f"{O}/isaac_unseen.png", dpi=140)
print("->", osp.join(O, "isaac_unseen.png"))
