"""RQ2 plots: masked metrics vs input length (mean ± std over 3 seeds), + RQ3 gain vs rotation share."""
import glob, sys
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt

root, suffix, out = sys.argv[1], sys.argv[2], sys.argv[3]
fs = [f for f in glob.glob(f"{root}/*_v2_in*_seed*/clean/per_frame.csv") if f.split("/")[-3].endswith(suffix) and
      f.split("/")[-3].split("seed")[1][2:] == suffix]
df = pd.concat([pd.read_csv(f) for f in fs])
blur = pd.read_csv(f"{root}/blur_input_v2/clean/per_frame.csv") if glob.glob(f"{root}/blur_input_v2/*/per_frame.csv") else None
V = {"rgb": ("RGB", "#2a78d6"), "rgb_kinfilm": ("RGB+K", "#eb6834"), "rgbd": ("RGB+D", "#1baf7a"), "rgbd_kinfilm": ("RGB+D+K", "#eda100")}
run = df.groupby(["variant", "in_len", "seed"])[["psnr_masked", "ssim_masked", "lpips_masked"]].mean().reset_index()
agg = run.groupby(["variant", "in_len"]).agg(["mean", "std"])
print(agg.round(4).to_string())
fig, ax = plt.subplots(1, 4, figsize=(19, 4.3))
for k, (lab, c) in V.items():
    a = agg.loc[k]
    for i, (m, t) in enumerate([("psnr_masked", "PSNR (dB) ↑"), ("lpips_masked", "LPIPS ↓")]):
        ax[i].errorbar(a.index, a[(m, "mean")], a[(m, "std")], color=c, lw=2, marker="o", ms=8, capsize=4, label=lab)
        ax[i].set_title(t); ax[i].set_xticks([3, 5, 7]); ax[i].set_xlabel("input frames")
    if k != "rgb":  # gain over RGB, paired by (in_len, seed)
        g = (run[run.variant == k].set_index(["in_len", "seed"]).psnr_masked - run[run.variant == "rgb"].set_index(["in_len", "seed"]).psnr_masked).groupby("in_len")
        ax[2].errorbar(g.mean().index, g.mean(), g.std(), color=c, lw=2, marker="o", ms=8, capsize=4, label=lab)
ax[2].axhline(0, color="#999", lw=1); ax[2].set_title("PSNR gain over RGB (dB)"); ax[2].set_xticks([3, 5, 7]); ax[2].set_xlabel("input frames")
# RQ3: per-frame gain vs rotation-share quartile, all in_len & seeds pooled (paired with RGB)
key = ["in_len", "seed", "clip", "frame"]
base = df[df.variant == "rgb"].set_index(key)
q = pd.qcut(base.rot_frac, 4, labels=False)
for k, (lab, c) in V.items():
    if k == "rgb": continue
    g = (df[df.variant == k].set_index(key).psnr_masked - base.psnr_masked).groupby(q).mean()
    ax[3].plot(np.arange(4), g.values, color=c, lw=2, marker="o", ms=8, label=lab)
ax[3].set_xticks(range(4), ["low", "Q2", "Q3", "high"]); ax[3].set_xlabel("rotation share of blur (quartile)")
ax[3].set_title("PSNR gain over RGB vs rotation"); ax[3].axhline(0, color="#999", lw=1)
for a in ax: a.grid(alpha=.25); a.spines[["top", "right"]].set_visible(False)
ax[1].legend(frameon=False, loc="upper right")
if blur is not None:
    ax[0].text(0.02, 0.02, f"blurred input: {blur.psnr_masked.mean():.2f} dB", transform=ax[0].transAxes, color="#52514e", fontsize=9)
fig.suptitle(f"v2 test set (gripper masked), mean ± std over 3 seeds — training crop {suffix or '192'}", fontsize=12)
fig.tight_layout(); fig.savefig(out, dpi=130)
