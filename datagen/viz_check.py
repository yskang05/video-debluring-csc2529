"""Sanity checks + visualisations for a generated split.

1. Reprojection check: warp GT frame k+1 into frame k using depth_k, K and the stored mid poses.
   If kinematics/intrinsics/axis conventions are right, warped error << unwarped error.
2. Figures: per-clip strip (blur | gt | depth), blur magnitude histogram (full/rot/trans),
   side-by-side mp4 per clip.
"""
import argparse, glob, os, os.path as osp
import cv2, numpy as np
import imageio.v2 as imageio
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def load(root, sub, clip, t, flag=cv2.IMREAD_COLOR):
    im = cv2.imread(osp.join(root, sub, clip, f"{t:08d}.png"), flag)
    return im[..., ::-1] if im.ndim == 3 else im


def warp(src, depth_dst, K, T_dst, T_src):
    """backward warp src image into dst view"""
    H, W = depth_dst.shape
    ys, xs = np.mgrid[0:H, 0:W].astype(np.float64)
    p = np.linalg.inv(K) @ np.stack([xs.ravel(), ys.ravel(), np.ones(H * W)]) * depth_dst.ravel()
    Trel = np.linalg.inv(T_src) @ T_dst
    q = K @ (Trel[:3, :3] @ p + Trel[:3, 3:])
    u, v = (q[0] / q[2]).reshape(H, W).astype(np.float32), (q[1] / q[2]).reshape(H, W).astype(np.float32)
    valid = (u >= 0) & (u < W - 1) & (v >= 0) & (v < H - 1)
    return cv2.remap(src, u, v, cv2.INTER_LINEAR), valid


def colorize_depth(d_mm, lo=None, hi=None):
    lo = np.percentile(d_mm, 1) if lo is None else lo
    hi = np.percentile(d_mm, 99) + 1 if hi is None else hi
    x = np.clip((d_mm.astype(np.float32) - lo) / (hi - lo), 0, 1)
    return cv2.applyColorMap((255 * (1 - x)).astype(np.uint8), cv2.COLORMAP_TURBO)[..., ::-1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n_vis", type=int, default=4)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    clips = sorted(os.listdir(osp.join(args.root, "gt")))
    vis_ids = set(np.linspace(0, len(clips) - 1, args.n_vis).round().astype(int).tolist())
    allstats = {"full": [], "rot": [], "trans": []}
    reproj = []
    for ci, clip in enumerate(clips):
        kin = np.load(osp.join(args.root, "kinematics", clip + ".npz"))
        T = len(kin["mid_pose"])
        for k in ("full", "rot", "trans"):
            allstats[k] += list(kin["blur_px" + ("" if k == "full" else "_" + k)])
        # reprojection check
        for t in range(0, T - 1, max(1, T // 8)):
            a, b = load(args.root, "gt", clip, t).astype(np.float32), load(args.root, "gt", clip, t + 1).astype(np.float32)
            d = load(args.root, "depth", clip, t, cv2.IMREAD_ANYDEPTH).astype(np.float64) / 1000.0
            w, valid = warp(b, d, kin["K"].astype(np.float64), kin["mid_pose"][t].astype(np.float64), kin["mid_pose"][t + 1].astype(np.float64))
            reproj.append((np.abs(a - b)[valid].mean(), np.abs(a - w)[valid].mean()))
            if ci == 0 and t == T // 2 - (T // 2) % max(1, T // 8):
                errs = [np.abs(a - b).mean(-1), np.abs(a - w).mean(-1) * valid]
                fig, ax = plt.subplots(1, 4, figsize=(13, 3.4))
                for x, im, ti in zip(ax, [a / 255, b / 255, errs[0], errs[1]],
                                     ["frame t", "frame t+1", f"|t - (t+1)|  mean={errs[0].mean():.1f}", f"|t - warp(t+1)|  mean={errs[1][valid].mean():.1f}"]):
                    x.imshow(im, cmap="magma", vmin=0, vmax=60) if im.ndim == 2 else x.imshow(im); x.set_title(ti, fontsize=9); x.axis("off")
                plt.suptitle("Kinematics check: warping with depth + stored camera poses should remove the error", fontsize=10)
                plt.tight_layout(); plt.savefig(osp.join(args.out, "reprojection_check.png"), dpi=110); plt.close()
        if ci not in vis_ids:
            continue
        # strip figure: 4 frames, rows blur/gt/depth
        ts = np.linspace(0, T - 1, 4).round().astype(int)
        fig, ax = plt.subplots(4, 4, figsize=(11, 11.4))
        for j, t in enumerate(ts):
            ax[0, j].imshow(load(args.root, "blur", clip, t)); ax[0, j].set_title(f"t={t}  blur≈{kin['blur_px'][t]:.0f}px", fontsize=9)
            ax[1, j].imshow(load(args.root, "gt", clip, t))
            dsh = load(args.root, "depth", clip, t, cv2.IMREAD_ANYDEPTH)
            lo, hi = np.percentile(dsh, 1), np.percentile(dsh, 99) + 1
            ax[2, j].imshow(colorize_depth(dsh, lo, hi))
            ax[3, j].imshow(colorize_depth(load(args.root, "depth_blur", clip, t, cv2.IMREAD_ANYDEPTH), lo, hi))
            for i in range(4): ax[i, j].axis("off")
        for i, n in enumerate(["blurred input", "sharp GT", "depth (mid)", "depth (blurred)"]):
            ax[i, 0].text(-0.08, 0.5, n, transform=ax[i, 0].transAxes, rotation=90, va="center", ha="right", fontsize=11)
        plt.suptitle(f"{clip.split('__')[-1]}  speedup={float(kin['speedup']):.2f}  exposure={1000*float(kin['exposure_s']):.0f}ms", fontsize=10)
        plt.tight_layout(); plt.savefig(osp.join(args.out, f"strip_{ci}.png"), dpi=100); plt.close()
        # video: blur | gt | depth
        frames = []
        for t in range(T):
            row = np.concatenate([load(args.root, "blur", clip, t), load(args.root, "gt", clip, t),
                                  colorize_depth(load(args.root, "depth", clip, t, cv2.IMREAD_ANYDEPTH))], 1)
            frames.append(row)
        imageio.mimsave(osp.join(args.out, f"video_{ci}.mp4"), frames, fps=8, quality=9, macro_block_size=1)
    # histogram
    fig, ax = plt.subplots(figsize=(6, 3.5))
    bins = np.linspace(0, max(60, np.percentile(allstats["full"], 99)), 40)
    for k, c in zip(("full", "rot", "trans"), ("k", "tab:blue", "tab:orange")):
        ax.hist(allstats[k], bins=bins, histtype="step", lw=2, color=c, label=f"{k} (median {np.median(allstats[k]):.1f}px)")
    ax.set_xlabel("mean blur trajectory length per frame (px)"); ax.set_ylabel("# frames"); ax.legend()
    ax.set_title("Blur magnitude: rotation-only vs translation-only part")
    plt.tight_layout(); plt.savefig(osp.join(args.out, "blur_hist.png"), dpi=110); plt.close()
    r = np.array(reproj)
    print(f"reprojection: unwarped L1={r[:,0].mean():.2f}  warped L1={r[:,1].mean():.2f}  (n={len(r)})")


if __name__ == "__main__":
    main()
