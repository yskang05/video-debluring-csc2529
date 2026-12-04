"""RQ4 figure: masked PSNR under test-time corruption of kinematics / depth (in5 seed-13 v2 models, local 3090,
torch 2.5.1). Reads outputs/robustness/<run>/<tag>/per_frame_v2.csv. Usage: python outputs/plot_robustness.py out.png"""
import glob, os.path as osp, sys
import pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt

R = "outputs/robustness"
RUN = {"rgb": "rgb_data-v2_in-5frames", "rgb_kinfilm": "rgb-k_data-v2_in-5frames", "rgbd": "rgb-d_data-v2_in-5frames",
       "rgbd_kinfilm": "rgbd-k_data-v2_in-5frames"}
V = {"rgb": ("RGB", "#2a78d6"), "rgb_kinfilm": ("RGB+K", "#eb6834"), "rgbd": ("RGB+D", "#1baf7a"), "rgbd_kinfilm": ("RGB+D+K", "#eda100")}
psnr = lambda v, t: pd.read_csv(glob.glob(f"{R}/{RUN[v]}/{t}/per_frame_*v2.csv")[0]).psnr_masked.mean()
clean = {v: psnr(v, "clean") for v in V}
P = [("kin_noise", [0, 0.5, 1, 2], "kinematics noise std (cm / deg)", ["rgb_kinfilm", "rgbd_kinfilm"], "rgb"),
     ("kin_scale", [0, 0.5, 1, 1.5], "kinematics scale (1 = correct, 0 = zeroed)", ["rgb_kinfilm", "rgbd_kinfilm"], "rgb"),
     ("kin_sync", [0, 1, 2, 4], "kinematics time offset (frames)", ["rgb_kinfilm", "rgbd_kinfilm"], "rgb"),
     ("depth_noise", [0, 0.05, 0.1, 0.2], "depth noise (relative std)", ["rgbd", "rgbd_kinfilm"], "rgb"),
     ("depth_holes", [0, 0.1, 0.3, 0.5], "depth missing fraction", ["rgbd", "rgbd_kinfilm"], "rgb")]
neutral = {"kin_scale": 1}
fig, ax = plt.subplots(1, 6, figsize=(24, 4.2))
rows = []
for a, (p, lv, lab, vs, ref) in zip(ax, P):
    for v in vs:
        y = [clean[v] if x == neutral.get(p, 0) else psnr(v, f"{p}{x:g}") for x in lv]
        a.plot(lv, y, color=V[v][1], lw=2, marker="o", ms=7, label=V[v][0])
        rows += [(p, x, V[v][0], round(yy, 3)) for x, yy in zip(lv, y)]
    # reference: the model without that input
    for r, ls in [("rgb", ":"), ("rgbd" if p.startswith("kin") else "rgb_kinfilm", "--")]:
        a.axhline(clean[r], color=V[r][1], lw=1.2, ls=ls, label=f"{V[r][0]} (clean)")
    a.axhline(28.61, color="#888", lw=1, ls="-.", label="blurred input")
    a.set_xlabel(lab, fontsize=9); a.set_xticks(lv)
    a.grid(alpha=.25); a.spines[["top", "right"]].set_visible(False); a.legend(frameon=False, fontsize=7.5)
ax[0].set_ylabel("masked PSNR (dB) on v2 test ↑")
ax[0].set_title("Kinematics: noise"); ax[1].set_title("Kinematics: wrong scale"); ax[2].set_title("Kinematics: time offset")
ax[3].set_title("Depth: noise"); ax[4].set_title("Depth: holes")
# blurred depth at test time (models trained on sharp depth) vs models trained on blurred depth (3-seed c256 runs)
bd = {v: psnr(v, "depth_blurred") for v in ["rgbd", "rgbd_kinfilm"]}
labels = ["RGB", "RGB+D\nsharp", "RGB+D\nblurred@test", "RGB+D+K\nsharp", "RGB+D+K\nblurred@test"]
vals = [clean["rgb"], clean["rgbd"], bd["rgbd"], clean["rgbd_kinfilm"], bd["rgbd_kinfilm"]]
cols = [V["rgb"][1], V["rgbd"][1], V["rgbd"][1], V["rgbd_kinfilm"][1], V["rgbd_kinfilm"][1]]
b = ax[5].bar(range(5), vals, color=cols, edgecolor="white", hatch=[None, None, "//", None, "//"])
for bb, y in zip(b, vals): ax[5].text(bb.get_x() + bb.get_width() / 2, y + .05, f"{y:.2f}", ha="center", fontsize=8)
ax[5].set_xticks(range(5), labels, fontsize=8); ax[5].set_title("Depth: motion-blurred at test")
ax[5].spines[["top", "right"]].set_visible(False); ax[5].set_ylim(26, 33.8); ax[5].axhline(28.61, color="#888", lw=1, ls="-.")
rows += [("depth_blurred", 1, k, round(v, 3)) for k, v in zip(["RGB+D", "RGB+D+K"], bd.values())]
pd.DataFrame(rows, columns=["perturb", "level", "variant", "psnr_masked"]).to_csv(f"{R}/summary.csv", index=False)
fig.suptitle("Robustness (RQ4): sharp-input models tested with corrupted depth / kinematics — v2 test, gripper masked", fontsize=12)
fig.tight_layout(); fig.savefig(sys.argv[1], dpi=120)
print(clean); print(bd)
