"""Teaser (Fig. 1) and Isaac qualitative figure with the report's default models (256 crops, blurred depth).

Teaser = the same cherry-picked LIBERO kitchen frame as before. The Isaac rows are picked for the new models with the
`plots.pick_isaac` rules (top-30% blur, above-median texture; largest gain over the blurred input, or below it for the
Toyroom failure case).

Writes report/figures/{teaser,qualitative_isaac}_c256_dblur.pdf. Run from the repo root.
"""
import glob
import os
import os.path as osp
import sys

import pandas as pd

sys.path.insert(0, "report/figures")
import plots as P  # noqa: E402

E = "outputs/isaac_eval"
A, B = "rgb_v2_in5_seed13_c256", "rgbd_kinfilm_v2_in5_seed13_c256_dblur"


def psnr(run: str, scene: str, c: str, f: int) -> float:
    """Masked PSNR of one Isaac frame for an eval run (blurred-depth runs store results under '<scene>_dblur')."""
    s = scene + ("_dblur" if run.endswith("_dblur") else "")
    return float(pd.read_csv(f"{E}/{run}/per_frame_{s}.csv").set_index(["clip", "frame"]).psnr_masked[(c, f)])


def frame(run: str, scene: str, c: str, f: int) -> str:
    """Restored frame path of an eval run."""
    s = scene + ("_dblur" if run.endswith("_dblur") else "")
    return f"{E}/{run}/frames_{s}/{c}/{f:08d}.png"


def pick(scene: str, how: str) -> tuple[str, int]:
    """Frame selection as in plots.pick_isaac, for runs A (RGB) and B (RGB-K-D, blurred depth)."""
    rd = lambda r, s: pd.read_csv(f"{E}/{r}/per_frame_{s}.csv").set_index(["clip", "frame"])  # noqa: E731
    pb, bl = rd(B, scene + "_dblur").psnr_masked, rd("blur_input", scene).psnr_masked
    bp = rd(A, scene).blur_px
    gain = (pb - bl)[bp >= bp.quantile(0.7)]
    cand = gain.nlargest(40) if how == "best" else gain[gain < 0].nsmallest(40)
    tex = pd.Series({i: P.texture(f"data/{scene}/test/gt/{i[0]}/{i[1]:08d}.png") for i in cand.index})
    return cand[tex >= tex.median()].index[0]


def teaser() -> None:
    """Fig. 1: the cherry-picked LIBERO kitchen frame restored by the c256 RGB and blurred-depth RGB-K-D models."""
    d = glob.glob("experiments/figures/cherry_pick_frames/1_KITCHEN*")[0]
    kv = dict(l.split(":", 1) for l in open(osp.join(d, "info.txt")) if l.startswith(("clip:", "frame:")))
    c, f = kv["clip"].strip(), int(kv["frame"])
    fn, T = f"{f:08d}.png", "data/libero_blur_v2/test"
    ps = {v: pd.read_csv(P.rc_csv(v, "clean")).set_index(["clip", "frame"]).psnr_masked[(c, f)]
          for v in ("rgb", "rgbd_kinfilm")}
    out = {v: glob.glob(f"{P.RC}/{P.RUN_C256[v].format(13)}/clean/frames_*/{c}/{fn}")[0] for v in ps}
    print("teaser", c, f, {k: round(float(v), 2) for k, v in ps.items()}, "blur", P.info_psnr(d)["blur"])
    P.grid([[f"{T}/blur/{c}/{fn}", out["rgb"], out["rgbd_kinfilm"], f"{T}/gt/{c}/{fn}"]],
           ["Blurred input", "RGB only", "RGB-K-D (ours)", "Ground truth"],
           [[f"{P.info_psnr(d)['blur']:.2f} dB", f"{ps['rgb']:.2f} dB", f"{ps['rgbd_kinfilm']:.2f} dB", P.GT_TXT]],
           "teaser_c256_dblur", P.COL, crop=256)


def isaac() -> None:
    """Fig. 7: cube stack and kitchen (best gain) and toyroom (failure) with the c256 / blurred-depth models."""
    rows, txt, rt = [], [], []
    sel = []
    for scene, lab, how in (("isaaclab_stack_v2", "Cube stack", "best"), ("isaac_kitchen_with_orange_v2", "Kitchen", "best"),
                            ("isaac_lightwheel_toyroom_v2", "Toyroom (failure)", "fail")):
        c, f = pick(scene, how)
        sel.append((scene, c, f, lab))
    for scene, c, f, lab in sel:
        root = f"data/{scene}/test"
        bl = float(pd.read_csv(f"{E}/blur_input/per_frame_{scene}.csv").set_index(["clip", "frame"])
                   .psnr_masked[(c, f)])
        pa, pb = psnr(A, scene, c, f), psnr(B, scene, c, f)
        print(lab, c, f, {"blur": round(bl, 2), "rgb": round(pa, 2), "rgb_k_d": round(pb, 2)})
        rows.append([f"{root}/blur/{c}/{f:08d}.png", P.depth_vis(f"{root}/depth_blur/{c}/{f:08d}.png"),
                     frame(A, scene, c, f), frame(B, scene, c, f), f"{root}/gt/{c}/{f:08d}.png"])
        txt.append([f"{bl:.2f} dB", "", f"{pa:.2f} dB", f"{pb:.2f} dB", P.GT_TXT])
        rt.append(lab)
    P.grid(rows, ["Blurred input", "Blurred depth", "RGB", "RGB-K-D", "Ground truth"], txt,
           "qualitative_isaac_c256_dblur", P.FULL * 0.78, row_titles=rt)


if __name__ == "__main__":
    teaser()
    isaac()
    for t in glob.glob(f"{P.OUT}/_tmp_depth_*.png"):
        os.remove(t)
