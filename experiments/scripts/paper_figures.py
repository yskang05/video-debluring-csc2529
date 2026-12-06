"""Figures for the final report (report/figures/*.pdf), sized for the CVPR two-column template.

Usage (repo root, any env with pandas + matplotlib + Pillow):
    python experiments/scripts/paper_figures.py
Inputs (all produced by the eval scripts, see experiments/README.md):
    experiments/tables/c192_sweep_summary.csv           RQ1/RQ2 (192-crop sweep, 3 seeds)
    experiments/tables/rq3_per_frame_in5.csv.gz         RQ3 per-frame analysis (3 seeds; rebuilt from the raw
    experiments/tables/rq3_v1_v2_seed13.csv.gz          eval csvs when present, see build_rq3_tables)
    experiments/tables/robustness_summary.csv           RQ4
    experiments/figures/cherry_pick_frames/, cherry_pick_isaaclab/   qualitative frames (seed 13)
    outputs/isaac_eval/<run>/frames_<scene>/            Isaac outputs (seed 13, --save_frames)
Also prints the dataset statistics quoted in the report.
"""
import glob
import os
import os.path as osp

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

OUT = "report/figures"
COL, FULL = 3.25, 6.875  # CVPR column / text width (in)
C = {"rgb": "#237ce0", "rgbd": "#00b893", "rgb_kinfilm": "#f4712f", "rgbd_kinfilm": "#f2a400"}
L = {"rgb": "RGB", "rgbd": "RGB-D", "rgb_kinfilm": "RGB-K", "rgbd_kinfilm": "RGB-K-D"}
BLUR_PSNR = 28.61  # blurred input, masked, v2 test
plt.rcParams.update({"font.family": "serif", "font.serif": ["Liberation Serif", "Times New Roman", "DejaVu Serif"],
                     "font.size": 7.5, "axes.titlesize": 8, "axes.labelsize": 7.5, "legend.fontsize": 6.5,
                     "xtick.labelsize": 6.5, "ytick.labelsize": 6.5, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.linewidth": 0.6, "lines.linewidth": 1.4,
                     "lines.markersize": 3.5, "pdf.fonttype": 42})


def save(fig: plt.Figure, name: str) -> None:
    """Write report/figures/<name>.pdf."""
    fig.savefig(f"{OUT}/{name}.pdf", bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    print("wrote", f"{OUT}/{name}.pdf")


def fig_rq2() -> None:
    """PSNR vs number of input frames for the four variants (mean +- std over 3 seeds)."""
    s = pd.read_csv("experiments/tables/c192_sweep_summary.csv")
    fig, ax = plt.subplots(figsize=(COL, 1.75))
    for v in ("rgbd_kinfilm", "rgbd", "rgb_kinfilm", "rgb"):
        d = s[s.variant == v].sort_values("in_len")
        ax.errorbar(d.in_len, d.psnr_masked_mean, yerr=d.psnr_masked_std, color=C[v], marker="o", capsize=2,
                    capthick=0.8, elinewidth=0.8, label=L[v])
    ax.set_xticks([3, 5, 7], ["3 frames", "5 frames", "7 frames"])
    ax.set_xlim(2.6, 7.4)
    ax.set_ylabel("PSNR (dB) $\\uparrow$")
    ax.grid(axis="y", alpha=0.3, lw=0.5)
    ax.legend(frameon=False, ncol=4, loc="upper center", bbox_to_anchor=(0.5, 1.13), handlelength=1.2,
              columnspacing=0.9)
    save(fig, "rq2_frames")


RQ3_FRAMES = "experiments/tables/rq3_per_frame_in5.csv.gz"
RQ3_V1V2 = "experiments/tables/rq3_v1_v2_seed13.csv.gz"


def build_rq3_tables() -> None:
    """Compact per-frame tables for RQ3 from the raw eval outputs (skipped if the raw outputs are not present).

    rq3_per_frame_in5: 3-seed in5 192-crop sweep on v2 (archived layout outputs/sweep_in_c192/<run>/clean/per_frame.csv
    or the current layout results/<run>/eval/per_frame_libero_blur_v2.csv).
    rq3_v1_v2_seed13: the seed-13 in5 models evaluated on the v1 and v2 test sets.
    """
    fs = glob.glob("outputs/sweep_in_c192/*_v2_in5_seed*/clean/per_frame.csv") or \
        glob.glob("results/*_v2_in5_seed*/eval/per_frame_libero_blur_v2.csv")
    if fs:
        cols = ["variant", "seed", "clip", "frame", "psnr_masked", "blur_px", "rot_frac", "depth_median_m"]
        df = pd.concat(pd.read_csv(f, usecols=cols) for f in fs)
        df.round(4).to_csv(RQ3_FRAMES, index=False)
    tm = {"rgb": "rgb_data-v2_in-5frames", "rgb_kinfilm": "rgb-k_data-v2_in-5frames",
          "rgbd": "rgb-d_data-v2_in-5frames", "rgbd_kinfilm": "rgbd-k_data-v2_in-5frames"}
    if all(osp.exists(f"results/{r}/eval/per_frame_v1.csv") for r in tm.values()):
        rows = [pd.read_csv(f"results/{r}/eval/per_frame_{d}.csv", usecols=["clip", "frame", "psnr_masked"])
                .assign(variant=v, dataset=d) for v, r in tm.items() for d in ("v1", "v2")]
        pd.concat(rows).round(4).to_csv(RQ3_V1V2, index=False)


def fig_rq3() -> None:
    """Gain over RGB: v1 vs v2 test set, and per-frame vs blur size / rotation share / scene depth."""
    fig, ax = plt.subplots(1, 4, figsize=(FULL, 1.65), gridspec_kw={"width_ratios": [0.8, 1, 1, 1]})
    vs = ("rgb_kinfilm", "rgbd", "rgbd_kinfilm")
    # (a) v1 (no mount shake) vs v2 test, seed-13 in5 models trained on v2
    vv = pd.read_csv(RQ3_V1V2).set_index(["dataset", "variant", "clip", "frame"]).psnr_masked
    w = 0.38
    for i, d in enumerate(("v1", "v2")):
        base = vv.loc[(d, "rgb")]
        g = [(vv.loc[(d, v)] - base).mean() for v in vs]
        x = np.arange(3) + (i - 0.5) * w
        ax[0].bar(x, g, w - 0.03, color=[C[v] for v in vs], alpha=0.45 if d == "v1" else 1.0,
                  hatch="////" if d == "v1" else None, edgecolor="white", lw=0.3)
        for xx, gg in zip(x, g):
            ax[0].text(xx, gg + 0.02, f"{gg:.2f}", ha="center", va="bottom", fontsize=5.2)
    ax[0].set_xticks(range(3), [L[v] for v in vs])
    ax[0].set_ylabel("gain over RGB (dB)")
    ax[0].set_title("(a) v1 (hatched) vs v2", fontsize=7.5)
    # (b-d) 3-seed in5 sweep on v2, per-frame gains binned by frame properties
    df = pd.read_csv(RQ3_FRAMES)
    k2 = ["seed", "clip", "frame"]
    base = df[df.variant == "rgb"].set_index(k2)
    panels = [("blur_px", [0, 5, 10, 15, 20, 30, 1e9], "blur extent (px)", "(b) vs. blur size"),
              ("rot_frac", [0, 0.2, 0.4, 0.6, 0.8, 1.0], "rotation share of blur", "(c) vs. rotation share"),
              ("depth_median_m", [0, 0.15, 0.2, 0.25, 0.3, 0.4, 9], "median scene depth (m)", "(d) vs. scene depth")]
    for a, (col, edges, xl, title) in zip(ax[1:], panels):
        b = pd.cut(base[col], edges, include_lowest=True)
        for v in vs:
            g = (df[df.variant == v].set_index(k2).psnr_masked - base.psnr_masked).groupby(b, observed=True).mean()
            a.plot(range(len(g)), g.values, color=C[v], marker="o", label=L[v])
        names = [f"{e.left:g}-{e.right:g}" if e.right < 100 else f">{e.left:g}" for e in g.index]
        names = [n.replace("-0.001", "0") for n in names]
        a.set_xticks(range(len(g)), names, rotation=30, ha="right")
        a.set_xlabel(xl, labelpad=1)
        a.set_title(title, fontsize=7.5)
        a.axhline(0, color="#999", lw=0.5)
        a.grid(axis="y", alpha=0.3, lw=0.5)
    ax[1].legend(frameon=False, loc="upper left", handlelength=1.2)
    fig.tight_layout(w_pad=0.6)
    save(fig, "rq3_analysis")
    # numbers quoted in the text
    for col, edges in [(p[0], p[1]) for p in panels]:
        b = pd.cut(base[col], edges, include_lowest=True)
        t = pd.DataFrame({L[v]: (df[df.variant == v].set_index(k2).psnr_masked - base.psnr_masked)
                         .groupby(b, observed=True).mean() for v in vs})
        t["n"] = b.value_counts(sort=False) // 3
        print(col, "\n", t.round(2).to_string())


def fig_rq4() -> None:
    """Test-time corruption of kinematics / depth for the clean-trained seed-13 in5 models."""
    r = pd.read_csv("experiments/tables/robustness_summary.csv")
    clean = {"RGB": 31.63, "RGB-D": 32.70, "RGB-K": 32.21, "RGB-K-D": 33.03}  # same models, clean inputs
    name = {"RGB+K": "RGB-K", "RGB+D": "RGB-D", "RGB+D+K": "RGB-K-D"}
    r["variant"] = r.variant.map(lambda s: name.get(s, s))
    col = {"RGB-K": C["rgb_kinfilm"], "RGB-D": C["rgbd"], "RGB-K-D": C["rgbd_kinfilm"]}
    P = [("kin_noise", "(a) kinematics noise", "std (cm / deg)"),
         ("kin_sync", "(b) kinematics time offset", "offset (frames)"),
         ("kin_scale", "(c) kinematics scale", "scale (1 = correct)"),
         ("depth_noise", "(d) depth noise", "relative std"),
         ("depth_holes", "(e) depth holes", "missing fraction")]
    fig, ax = plt.subplots(1, 5, figsize=(FULL, 1.55), sharey=False)
    for a, (p, title, xl) in zip(ax, P):
        d = r[r.perturb == p]
        for v, g in d.groupby("variant"):
            a.plot(g.level, g.psnr_masked, color=col[v], marker="o", label=v)
        a.axhline(clean["RGB"], color=C["rgb"], ls=":", lw=0.9, label="RGB (clean)")
        a.axhline(BLUR_PSNR, color="#777", ls="-.", lw=0.8, label="blurred input")
        a.set_xticks(sorted(d.level.unique()))
        a.set_xlabel(xl, labelpad=1)
        a.set_title(title, fontsize=7.5)
        a.grid(alpha=0.3, lw=0.5)
    ax[0].set_ylabel("PSNR (dB)")
    h = {}
    for a in ax:
        for hh, ll in zip(*a.get_legend_handles_labels()):
            h.setdefault(ll, hh)
    order = ["RGB-K", "RGB-D", "RGB-K-D", "RGB (clean)", "blurred input"]
    fig.legend([h[o] for o in order], order, frameon=False, ncol=5, loc="upper center",
               bbox_to_anchor=(0.5, 1.08), handlelength=1.6)
    fig.tight_layout(w_pad=0.5)
    save(fig, "rq4_robustness")


def grid(rows: list[list[str]], col_titles: list[str], cell_text: list[list[str]], name: str, width: float,
         row_titles: list[str] | None = None, crop: int = 176) -> None:
    """Image grid with column titles and a small PSNR label under each image (images cropped to rows < crop)."""
    nr, nc = len(rows), len(rows[0])
    asp = crop / 256
    lw = 0.13 if row_titles else 0.0
    cw = (width - lw) / nc
    fig = plt.figure(figsize=(width, nr * (cw * asp + 0.13) + 0.16))
    H = fig.get_figheight()
    for i, row in enumerate(rows):
        for j, path in enumerate(row):
            im = np.asarray(Image.open(path).convert("RGB"))[:crop]
            x0 = (lw + j * cw) / width
            y0 = 1 - (0.16 + (i + 1) * (cw * asp + 0.13) - 0.13) / H
            a = fig.add_axes((x0 + 0.002, y0, cw / width - 0.004, cw * asp / H))
            a.imshow(im)
            a.set_xticks([]); a.set_yticks([])
            for s in a.spines.values():
                s.set_visible(False)
            if cell_text[i][j]:
                a.text(0.5, -0.02, cell_text[i][j], transform=a.transAxes, ha="center", va="top", fontsize=6.2)
            if i == 0:
                a.set_title(col_titles[j], fontsize=7, pad=2)
            if row_titles and j == 0:
                a.text(-0.06, 0.5, row_titles[i], transform=a.transAxes, rotation=90, ha="right", va="center",
                       fontsize=6.5)
    save(fig, name)


GT_TXT = "$\\infty$ dB (reference)"  # PSNR of the sharp ground truth against itself


def info_psnr(d: str) -> dict:
    """Parse 'masked PSNR (dB): blur x | rgb y | ...' from a cherry-pick info.txt."""
    line = next(l for l in open(osp.join(d, "info.txt")) if l.startswith("masked PSNR"))
    return {k: float(v) for k, v in (p.strip().split() for p in line.split(":", 1)[1].split("|"))}


def fig_qualitative() -> None:
    """LIBERO v2 test qualitative grid (seed-13 in5 models) and the page-1 teaser."""
    base = "experiments/figures/cherry_pick_frames"
    pick = ["3_STUDY", "4_LIVING_ROOM", "5_KITCHEN_SCENE7"]
    dirs = [glob.glob(f"{base}/{p}*")[0] for p in pick]
    files = ["0_blur_input", "6_depth_inferno", "1_rgb", "2_rgb_k", "3_rgb_d", "4_rgb_k_d", "5_ground_truth"]
    keys = ["blur", None, "rgb", "rgb_k", "rgb_d", "rgb_k_d", None]
    rows = [[f"{d}/{f}.png" for f in files] for d in dirs]
    txt = [[f"{info_psnr(d)[k]:.2f} dB" if k else "" for k in keys[:-1]] + [GT_TXT] for d in dirs]
    grid(rows, ["Blurred input", "Depth", "RGB", "RGB-K", "RGB-D", "RGB-K-D", "Ground truth"], txt,
         "qualitative_libero", FULL, crop=256)
    d = glob.glob(f"{base}/1_KITCHEN*")[0]
    p = info_psnr(d)
    grid([[f"{d}/{f}.png" for f in ("0_blur_input", "1_rgb", "4_rgb_k_d", "5_ground_truth")]],
         ["Blurred input", "RGB only", "RGB-K-D (ours)", "Ground truth"],
         [[f"{p['blur']:.2f} dB", f"{p['rgb']:.2f} dB", f"{p['rgb_k_d']:.2f} dB", GT_TXT]], "teaser", COL, crop=256)


def best_frame(scene: str, a: str, b: str, min_blur: float = 0.7) -> tuple[str, int, dict]:
    """Frame (among the top-30% blur frames) with the largest masked-PSNR gain of run b over run a."""
    E = "outputs/isaac_eval"
    pa = pd.read_csv(f"{E}/{a}/per_frame_{scene}.csv").set_index(["clip", "frame"])
    pb = pd.read_csv(f"{E}/{b}/per_frame_{scene}.csv").set_index(["clip", "frame"])
    bl = pd.read_csv(f"{E}/blur_input/per_frame_{scene}.csv").set_index(["clip", "frame"])
    g = (pb.psnr_masked - pa.psnr_masked)[pa.blur_px >= pa.blur_px.quantile(min_blur)]
    c, f = g.idxmax()
    return c, f, {"blur": bl.psnr_masked[(c, f)], a: pa.psnr_masked[(c, f)], b: pb.psnr_masked[(c, f)]}


def fig_isaac() -> None:
    """Unseen Isaac scenes (192-crop seed-13 models): two successes and one failure case (toyroom)."""
    E, A, B = "outputs/isaac_eval", "rgb_v2_in5_seed13", "rgbd_kinfilm_v2_in5_seed13"
    rows, txt, rt = [], [], []
    # stack (unseen motion): teammate's cherry-pick
    d = glob.glob("experiments/figures/cherry_pick_isaaclab/4_demo_14*")[0]
    p = info_psnr(d)
    rows.append([f"{d}/{f}.png" for f in ("0_blur_input", "4_depth_inferno", "1_rgb", "2_rgb_k_d", "3_ground_truth")])
    txt.append([f"{p['blur']:.2f} dB", "", f"{p['rgb']:.2f} dB", f"{p['rgb_k_d']:.2f} dB", GT_TXT])
    rt.append("Cube stack")
    for scene, lab, how in (("isaac_kitchen_with_orange_v2", "Kitchen", "best"),
                            ("isaac_lightwheel_toyroom_v2", "Toyroom", "fail")):
        c, f, p = pick_isaac(scene, A, B, how)
        fn = f"{f:08d}.png"
        root = f"data/{scene}/test"
        dep = depth_vis(f"{root}/depth/{c}/{fn}")
        rows.append([f"{root}/blur/{c}/{fn}", dep, f"{E}/{A}/frames_{scene}/{c}/{fn}",
                     f"{E}/{B}/frames_{scene}/{c}/{fn}", f"{root}/gt/{c}/{fn}"])
        txt.append([f"{p['blur']:.2f} dB", "", f"{p[A]:.2f} dB", f"{p[B]:.2f} dB", GT_TXT])
        rt.append(lab + (" (failure)" if how == "fail" else ""))
    grid(rows, ["Blurred input", "Depth", "RGB", "RGB-K-D", "Ground truth"], txt, "qualitative_isaac", FULL * 0.78,
         row_titles=rt)


def texture(path: str) -> float:
    """Mean gradient magnitude of the image above the gripper (how much fine detail there is to restore)."""
    g = np.asarray(Image.open(path).convert("L"), np.float32)[:176]
    return float(np.abs(np.diff(g, axis=0)).mean() + np.abs(np.diff(g, axis=1)).mean())


def pick_isaac(scene: str, a: str, b: str, how: str) -> tuple[str, int, dict]:
    """Pick an Isaac frame among the 30% most blurred ones (and of above-median texture among the candidates).

    how='best': largest gain of run b over the blurred input; how='fail': run b below the blurred input.
    """
    E = "outputs/isaac_eval"
    rd = lambda r: pd.read_csv(f"{E}/{r}/per_frame_{scene}.csv").set_index(["clip", "frame"]).psnr_masked  # noqa: E731
    pa, pb, bl = rd(a), rd(b), rd("blur_input")
    bp = pd.read_csv(f"{E}/{a}/per_frame_{scene}.csv").set_index(["clip", "frame"]).blur_px
    gain = (pb - bl)[bp >= bp.quantile(0.7)]
    cand = gain.nlargest(40) if how == "best" else gain[gain < 0].nsmallest(40)
    tex = pd.Series({i: texture(f"data/{scene}/test/gt/{i[0]}/{i[1]:08d}.png") for i in cand.index})
    cand = cand[tex >= tex.median()]
    c, f = cand.index[0]
    p = {"blur": bl[(c, f)], a: pa[(c, f)], b: pb[(c, f)]}
    print(scene, how, c, f, {k: round(float(v), 2) for k, v in p.items()})
    return c, f, p


def depth_vis(path: str) -> str:
    """Inferno depth visualisation (near = bright), 1-99th percentile above the gripper; returns a temp png path."""
    d = np.asarray(Image.open(path)).astype(np.float32) / 1000.0
    lo, hi = np.percentile(d[:176][d[:176] > 0], [1, 99])
    v = 1 - np.clip((d - lo) / max(hi - lo, 1e-6), 0, 1)
    rgb = (plt.get_cmap("inferno")(v)[..., :3] * 255).astype(np.uint8)
    out = f"{OUT}/_tmp_depth_{abs(hash(path)) % 10**8}.png"
    Image.fromarray(rgb).save(out)
    return out


def dataset_stats() -> None:
    """Blur statistics of the LIBERO v1 / v2 test sets (quoted in Sec. 3); needs the raw per-frame eval csvs."""
    if not osp.exists("results/rgb_data-v2_in-5frames/eval/per_frame_v1.csv"):
        return
    for d, f in (("v1", "results/rgb_data-v2_in-5frames/eval/per_frame_v1.csv"),
                 ("v2", "results/rgb_data-v2_in-5frames/eval/per_frame_v2.csv")):
        x = pd.read_csv(f)
        print(d, "frames", len(x), "clips", x["clip"].nunique(), "median blur px", round(x.blur_px.median(), 1),
              "rot", round(x.blur_px_rot.median(), 1), "trans", round(x.blur_px_trans.median(), 1),
              "rot_frac", round(x.rot_frac.median(), 2), "depth", round(x.depth_median_m.median(), 3))


def main() -> None:
    """Write every report figure."""
    os.makedirs(OUT, exist_ok=True)
    dataset_stats()
    build_rq3_tables()
    fig_rq2()
    fig_rq3()
    fig_rq4()
    if glob.glob("experiments/figures/cherry_pick_frames/*/info.txt"):
        fig_qualitative()
    else:
        print("skip qualitative_libero / teaser (needs experiments/figures/cherry_pick_frames)")
    if osp.isdir("data/isaac_kitchen_with_orange_v2/test") and osp.isdir("outputs/isaac_eval/rgb_v2_in5_seed13"):
        fig_isaac()
    else:
        print("skip qualitative_isaac (needs data/isaac_*_v2 and outputs/isaac_eval/<run>/frames_*)")
    for f in glob.glob(f"{OUT}/_tmp_depth_*.png"):
        os.remove(f)


if __name__ == "__main__":
    main()
