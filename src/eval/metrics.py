"""Per-frame PSNR / SSIM / LPIPS of restored val frames, full-frame and above the gripper, joined with motion/depth.

Usage (repo root):
    python -m src.eval.metrics results/rgbd_kinfilm_v2_in5_seed13/clean      # one or more run dirs (globs ok)
    python -m src.eval.metrics "results/*/*"                                   # everything not done yet
    python -m src.eval.metrics blur:v2                                         # blurred input as a reference "run"
Each run dir is results/<name>/<tag>/ written by src/test.py; output: <run dir>/per_frame.csv.
variant / dataset / input length / seed are read from the config.yml that src.test saved there, so run names are free-form.
"""
import argparse
import glob
import os
import os.path as osp
from typing import Annotated, Optional

import cv2
import lpips
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from omegaconf import OmegaConf

GRIPPER_ROW = 176  # rows >= this show the Panda hand (see src/dataloader.py docstring)
Images = Annotated[torch.Tensor, "T 3 H W"]  # RGB in [0, 1]


def parse_run(run_dir: str) -> dict:
    """results/<name>/<tag> (or 'blur:<dataset>') -> {run, variant, dataset, in_len, seed, tag}.

    For a model run the fields come from <run dir>/config.yml (saved by src.test); results/blur_input_<dataset>/
    (the per_frame.csv of 'blur:<dataset>') maps back to the blur reference.
    """
    if run_dir.startswith("blur:"):
        return dict(run=f"blur_input_{run_dir[5:]}", variant="blur_input", dataset=run_dir[5:],
                    in_len=0, seed=0, tag="clean")
    run_dir = osp.normpath(run_dir)
    name, tag = osp.basename(osp.dirname(run_dir)), osp.basename(run_dir)
    if name.startswith("blur_input_"):
        return parse_run(f"blur:{name[len('blur_input_'):]}")
    cfg_path = osp.join(run_dir, "config.yml")
    if not osp.isfile(cfg_path):
        raise ValueError(f"{cfg_path} not found: {run_dir} is not a src.test output dir")
    cfg = OmegaConf.load(cfg_path)
    return dict(run=name, variant=str(cfg.variant), dataset=str(cfg.dataset), in_len=int(cfg.in_seq_length),
                seed=int(cfg.manual_seed), tag=tag)


def read_rgb(paths: list[str], device: str) -> Images:
    """Read PNGs as an RGB float tensor in [0, 1]."""
    x = np.stack([cv2.imread(p)[..., ::-1] for p in paths]).astype(np.float32) / 255
    return torch.from_numpy(x).permute(0, 3, 1, 2).to(device)


def psnr(a: Images, b: Images) -> Annotated[torch.Tensor, "T"]:
    """Per-frame PSNR (dB) for images in [0, 1]."""
    return -10 * torch.log10(((a - b) ** 2).mean((1, 2, 3)).clamp_min(1e-10))


def ssim(a: Images, b: Images) -> Annotated[torch.Tensor, "T"]:
    """Per-frame SSIM (11x11 Gaussian, sigma 1.5, valid window, mean over RGB channels; as in basicsr/skimage)."""
    g = torch.exp(-((torch.arange(11, device=a.device) - 5.0) ** 2) / (2 * 1.5 ** 2))
    w = (g[:, None] * g[None, :] / g.sum() ** 2).expand(3, 1, 11, 11)
    blur = lambda x: F.conv2d(x, w, groups=3)  # noqa: E731
    a, b = a * 255, b * 255
    c1, c2 = (0.01 * 255) ** 2, (0.03 * 255) ** 2
    mu_a, mu_b = blur(a), blur(b)
    s_aa, s_bb, s_ab = blur(a * a) - mu_a ** 2, blur(b * b) - mu_b ** 2, blur(a * b) - mu_a * mu_b
    m = ((2 * mu_a * mu_b + c1) * (2 * s_ab + c2)) / ((mu_a ** 2 + mu_b ** 2 + c1) * (s_aa + s_bb + c2))
    return m.mean((1, 2, 3))


def frame_metrics(pred: Images, gt: Images, lpips_net: torch.nn.Module, row: int) -> dict[str, np.ndarray]:
    """PSNR/SSIM/LPIPS on the full frame and on rows [0, row) (above the gripper)."""
    out = {}
    for suffix, (p, g) in {"": (pred, gt), "_masked": (pred[..., :row, :], gt[..., :row, :])}.items():
        out[f"psnr{suffix}"] = psnr(p, g)
        out[f"ssim{suffix}"] = ssim(p, g)
        with torch.no_grad():
            out[f"lpips{suffix}"] = torch.cat([lpips_net(p[i:i + 32] * 2 - 1, g[i:i + 32] * 2 - 1).flatten()
                                               for i in range(0, len(p), 32)])
    return {k: v.float().cpu().numpy() for k, v in out.items()}


def evaluate_run(run_dir: str, data_root: Optional[str], lpips_net: torch.nn.Module, row: int,
                 device: str) -> pd.DataFrame:
    """Metrics for every saved frame of one run, joined with per-frame blur size and scene depth."""
    meta = parse_run(run_dir)
    root = data_root or f"data/libero_blur_{meta['dataset']}/test"
    pred_root = osp.join(root, "blur") if meta["variant"] == "blur_input" else run_dir
    clips = sorted(c for c in os.listdir(pred_root) if osp.isdir(osp.join(pred_root, c)))
    frames = []
    for c in clips:
        names = sorted(f for f in os.listdir(osp.join(pred_root, c)) if f.endswith(".png"))
        pred = read_rgb([osp.join(pred_root, c, f) for f in names], device)
        gt = read_rgb([osp.join(root, "gt", c, f) for f in names], device)
        m = frame_metrics(pred, gt, lpips_net, row)
        idx = np.array([int(f[:-4]) for f in names])
        kin = np.load(osp.join(root, "kinematics", f"{c}.npz"))
        depth = np.array([np.median(cv2.imread(osp.join(root, "depth", c, f), cv2.IMREAD_ANYDEPTH)[:row]) / 1000
                          for f in names])
        rot, trans = kin["blur_px_rot"][idx], kin["blur_px_trans"][idx]
        frames.append(pd.DataFrame(dict(clip=c, frame=idx, **m, blur_px=kin["blur_px"][idx], blur_px_rot=rot,
                                        blur_px_trans=trans, rot_frac=rot / (rot + trans + 1e-8),
                                        depth_median_m=depth)))
    df = pd.concat(frames, ignore_index=True)
    for k, v in reversed(list(meta.items())):
        df.insert(0, k, v)
    return df


def main() -> None:
    """Evaluate each run dir (skipping ones that already have per_frame.csv unless --overwrite)."""
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+", help="results/<name>/<tag> dirs (globs ok) or blur:<dataset>")
    ap.add_argument("--data_root", default=None, help="default: data/libero_blur_<dataset>/test from the run name")
    ap.add_argument("--gripper_row", type=int, default=GRIPPER_ROW)
    ap.add_argument("--overwrite", action="store_true")
    a = ap.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    lpips_net = lpips.LPIPS(net="alex", verbose=False).to(device).eval()

    runs = [r for pat in a.runs for r in (sorted(glob.glob(pat)) if not pat.startswith("blur:") else [pat])]
    # keep only src.test output dirs (they hold config.yml) or evaluated ones; this skips the training
    # folders that share results/ (results/<name>/models, training_states, visualization, results/tb_logger/*)
    runs = [r for r in runs if r.startswith("blur:") or
            any(osp.isfile(osp.join(r, f)) for f in ("config.yml", "per_frame.csv"))]
    for r in runs:
        meta = parse_run(r)
        out_dir = osp.join("results", meta["run"], "clean") if r.startswith("blur:") else r
        out = osp.join(out_dir, "per_frame.csv")
        if osp.exists(out) and not a.overwrite:
            print(f"skip {out} (exists)")
            continue
        df = evaluate_run(r, a.data_root, lpips_net, a.gripper_row, device)
        os.makedirs(out_dir, exist_ok=True)
        df.to_csv(out, index=False)
        s = df[["psnr_masked", "ssim_masked", "lpips_masked", "psnr", "ssim", "lpips"]].mean()
        print(f"{meta['run']}/{meta['tag']}: {len(df)} frames | masked PSNR {s.psnr_masked:.2f} SSIM {s.ssim_masked:.4f} "
              f"LPIPS {s.lpips_masked:.4f} | full PSNR {s.psnr:.2f} -> {out}")


if __name__ == "__main__":
    main()
