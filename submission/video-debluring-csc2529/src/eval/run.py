"""Restore the val clips with a checkpoint and measure PSNR / SSIM / LPIPS, on one or more dataset folders.

Usage (repo root), with the same --opt/--set as training:
    python -m src.eval.run --opt src/config/rgb.yml \
        --ckpt_path results/rgb_v2_in5_seed13/models/net_g_latest.pth --output_dir results/rgb_v2_in5_seed13/eval
    ... --datasets data/libero_blur_v2/test --save_frames   # only v2, and keep the restored PNGs (for src.eval.visualize)
    python -m src.eval.run --compute_baseline_metrics --output_dir results/blur_input/eval    # the blurred input as a "model"
RQ4 perturbations: add e.g. `--set datasets.val.perturb.kinematics.noise_std=1` and pick another --output_dir.

--datasets takes folders holding gt/ blur/ depth/ kinematics/ (default data/libero_blur_v1/test data/libero_blur_v2/test;
also unseen-scene sets such as data/isaac_kitchen_with_orange_v2/test; cross-dataset evaluation is allowed); the clip list
meta_info_test.txt is read from the folder or its parent. `<d>` = dataset name, e.g. libero_blur_v2. Writes
    <output_dir>/per_frame_<d>.csv    per-frame metrics (full frame and above the gripper), joined with blur size / depth
    <output_dir>/results.txt          mean metrics, one line per dataset
    <output_dir>/config_<d>.yml       the exact config + command; <output_dir>/frames_<d>/<clip>/*.png with --save_frames
"""
import argparse
import copy
import os
import os.path as osp
import shlex
import sys
from typing import Annotated

import cv2
import lpips
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

GRIPPER_ROW = 176  # rows >= this show the Panda hand (see src/dataloader.py docstring)
Images = Annotated[torch.Tensor, "T 3 H W"]  # RGB in [0, 1]
METRIC_COLS = ["psnr_masked", "ssim_masked", "lpips_masked", "psnr", "ssim", "lpips"]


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


def read_rgb(paths: list[str], device: str) -> Images:
    """Read PNGs as an RGB float tensor in [0, 1]."""
    x = np.stack([cv2.imread(p)[..., ::-1] for p in paths]).astype(np.float32) / 255
    return torch.from_numpy(x).permute(0, 3, 1, 2).to(device)


def run_name_from_ckpt(ckpt_path: str) -> str:
    """Run name of a checkpoint: results/<name>/models/net_g_<iter>.pth or checkpoints/<name>/net_g_<iter>.pth -> <name>."""
    d = osp.dirname(osp.abspath(ckpt_path))
    return osp.basename(osp.dirname(d)) if osp.basename(d) == "models" else osp.basename(d)


def frame_info(root: str, clip: str, idx: np.ndarray, row: int) -> pd.DataFrame:
    """Per-frame blur size (px, from the kinematics file) and median scene depth (m, above the gripper)."""
    kin = np.load(osp.join(root, "kinematics", f"{clip}.npz"))
    rot, trans = kin["blur_px_rot"][idx], kin["blur_px_trans"][idx]
    depth = np.array([np.median(cv2.imread(osp.join(root, "depth", clip, f"{i:08d}.png"), cv2.IMREAD_ANYDEPTH)[:row])
                      / 1000 for i in idx])
    return pd.DataFrame(dict(blur_px=kin["blur_px"][idx], blur_px_rot=rot, blur_px_trans=trans,
                             rot_frac=rot / (rot + trans + 1e-8), depth_median_m=depth))


DATA_DIRS = ("gt", "blur", "depth", "kinematics")  # needed for inference + metrics (frame_info reads depth / kinematics)


def dataset_root(dataset: str) -> tuple[str, str, str]:
    """(data folder, meta_info file, label) of a `--datasets` entry, e.g. data/libero_blur_v2/test.

    The folder must hold gt/ blur/ depth/ kinematics/ directly; the clip list meta_info_test.txt is taken from the
    folder or its parent. Label = the dataset's name (parent folder for .../test), e.g. libero_blur_v2."""
    root = osp.normpath(dataset)
    missing = [d for d in DATA_DIRS if not osp.isdir(osp.join(root, d))]
    if missing:
        raise SystemExit(f"--datasets {dataset}: missing {', '.join(m + '/' for m in missing)} "
                         f"(pass the folder that holds {' '.join(d + '/' for d in DATA_DIRS)}, e.g. data/libero_blur_v2/test)")
    meta = next((m for m in (osp.join(root, "meta_info_test.txt"), osp.join(osp.dirname(root), "meta_info_test.txt"))
                 if osp.isfile(m)), None)
    if meta is None:
        raise SystemExit(f"--datasets {dataset}: no meta_info_test.txt in {root} or its parent")
    label = osp.basename(osp.dirname(root)) if osp.basename(root) == "test" else osp.basename(root)
    return root, meta, label


def make_model(a: argparse.Namespace, dataset: str, name: str):
    """Build the dataset (full val clips of `dataset`) and the model with the checkpoint weights."""
    import basicsr.data
    import basicsr.models
    import basicsr.models.archs
    from basicsr.data import create_dataset
    from basicsr.models import create_model
    from basicsr.utils.options import parse

    from src import dataloader
    from src.models import arch, model
    from src.options import load_options

    for mods, m in ((basicsr.models.archs._arch_modules, arch), (basicsr.data._dataset_modules, dataloader),
                    (basicsr.models._model_modules, model)):
        if m not in mods:
            mods.append(m)
    root, meta_file, label = dataset_root(dataset)
    resolved = load_options(a.opt, [*a.overrides, f"name={name}"])
    val = resolved["datasets"]["val"]  # point the val paths at the dataset folder (the config's train data is unused)
    # every input is read from <root>/<key>; --depth_dir swaps the depth folder (e.g. depth_blur for blurred depth),
    # since a --set override of datasets.val.dataroots.depth would be replaced here
    val["dataroots"] = {k: osp.join(root, a.depth_dir if k == "depth" else k) for k in val["dataroots"]}
    val["meta_info_file"] = meta_file
    val["name"] = label
    opt = parse(copy.deepcopy(resolved), is_train=False)
    opt.update(dist=False, rank=0, world_size=1)
    opt["path"]["pretrain_network_g"] = a.ckpt_path
    opt["test"] = {"enable_AMP": opt["train"]["enable_AMP"], "use_TLC": False}
    opt["datasets"]["val"]["n_frames_per_video"] = None  # full clips
    net = create_model(opt)
    net.init_testing_settings()
    return create_dataset(opt["datasets"]["val"]), net, resolved


def evaluate_dataset(a: argparse.Namespace, dataset: str, name: str, lpips_net: torch.nn.Module,
                     device: str) -> pd.DataFrame:
    """Per-frame metrics of the model (or of the blurred input) on <dataset root>/test (see dataset_root)."""
    from src.options import save_config

    root, _, label = dataset_root(dataset)
    if a.compute_baseline_metrics:
        clips = sorted(os.listdir(osp.join(root, "gt")))[:a.max_clips]
        meta = dict(run="blur_input", variant="blur_input", dataset=label, in_len=0, seed=0)
    else:
        data, net, resolved = make_model(a, dataset, name)
        save_config(resolved, osp.join(a.output_dir, f"config_{label}.yml"),
                    shlex.join(["python", "-m", "src.eval.run", *sys.argv[1:]]))
        clips = range(len(data) if a.max_clips is None else min(a.max_clips, len(data)))
        meta = dict(run=name, variant=str(resolved["variant"]), dataset=label,
                    in_len=int(resolved["in_seq_length"]), seed=int(resolved["manual_seed"]))
    frames = []
    for n, c in enumerate(clips):
        if a.compute_baseline_metrics:
            names = sorted(f for f in os.listdir(osp.join(root, "gt", c)) if f.endswith(".png"))
            pred = read_rgb([osp.join(root, "blur", c, f) for f in names], device)
            gt = read_rgb([osp.join(root, "gt", c, f) for f in names], device)
            clip = c
        else:
            sample, keys = data[c]
            net.feed_data(({k: v[None] for k, v in sample.items()}, keys))
            net.evaluate_model("val")
            # round to 8 bit so the numbers equal those of the saved PNGs
            pred = (net.output[0].float().clamp(0, 1) * 255).round().div(255).to(device)
            gt = net.gt[0].float().to(device)
            names, clip = [osp.basename(str(p)) for p in keys["gt_path"]], keys["folder"]
            if a.save_frames:
                for t, f in enumerate(names):
                    os.makedirs(osp.join(a.output_dir, f"frames_{label}", clip), exist_ok=True)
                    cv2.imwrite(osp.join(a.output_dir, f"frames_{label}", clip, f),
                                (pred[t].permute(1, 2, 0).cpu().numpy()[..., ::-1] * 255).round().astype(np.uint8))
            net.clean_tensors()
        idx = np.array([int(f[:-4]) for f in names])
        m = frame_metrics(pred, gt, lpips_net, a.gripper_row)
        df = pd.DataFrame(dict(clip=clip, frame=idx, **m))
        frames.append(pd.concat([df, frame_info(root, clip, idx, a.gripper_row)], axis=1))
        print(f"[{label} {n + 1}/{len(clips)}] {clip}: {len(idx)} frames, masked PSNR {m['psnr_masked'].mean():.2f}",
              flush=True)
    df = pd.concat(frames, ignore_index=True)
    for k, v in reversed(list(meta.items())):
        df.insert(0, k, v)
    return df


def main() -> None:
    """Evaluate a checkpoint (or the blurred input) on each dataset; write per_frame_<d>.csv and results.txt."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--opt", action="append", help="config yml(s) used for training (not needed with --compute_baseline_metrics)")
    ap.add_argument("--set", nargs="*", default=[], dest="overrides")
    ap.add_argument("--ckpt_path", help="generator weights, e.g. results/<name>/models/net_g_latest.pth")
    ap.add_argument("--output_dir", required=True, help="e.g. results/<name>/eval")
    ap.add_argument("--datasets", nargs="+", default=["data/libero_blur_v1/test", "data/libero_blur_v2/test"],
                    help="folders holding gt/ blur/ depth/ kinematics/, e.g. data/libero_blur_v2/test "
                         "data/isaac_kitchen_with_orange_v2/test")
    ap.add_argument("--name", default=None, help="run name written to the csv (default: the run folder of --ckpt_path)")
    ap.add_argument("--compute_baseline_metrics", action="store_true", help="evaluate the blurred input instead of a model")
    ap.add_argument("--save_frames", action="store_true", help="also save the restored PNGs (for src.eval.visualize)")
    ap.add_argument("--depth_dir", default="depth",
                    help="depth sub-folder of each dataset: depth (sharp, mid-exposure) or depth_blur (exposure average)")
    ap.add_argument("--gripper_row", type=int, default=GRIPPER_ROW)
    ap.add_argument("--max_clips", type=int, default=None, help="for smoke tests")
    a = ap.parse_args()

    name = None
    if not a.compute_baseline_metrics:
        if not a.opt or not a.ckpt_path:
            raise SystemExit("--opt and --ckpt_path are required (or use --compute_baseline_metrics)")
        if not osp.isfile(a.ckpt_path):
            raise SystemExit(f"checkpoint not found: {a.ckpt_path}")
        name = a.name or run_name_from_ckpt(a.ckpt_path)
    os.makedirs(a.output_dir, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    lpips_net = lpips.LPIPS(net="alex", verbose=False).to(device).eval()

    lines = [f"{'dataset':<30}{'frames':>8}" + "".join(f"{c:>14}" for c in METRIC_COLS)]
    for d in a.datasets:
        df = evaluate_dataset(a, d, name, lpips_net, device)
        d = dataset_root(d)[2]
        df.to_csv(osp.join(a.output_dir, f"per_frame_{d}.csv"), index=False)
        m = df[METRIC_COLS].mean()
        lines.append(f"{d:<30}{len(df):>8}" + "".join(f"{m[c]:>14.4f}" for c in METRIC_COLS))
        with open(osp.join(a.output_dir, "results.txt"), "w") as f:  # rewritten after each dataset
            f.write("\n".join(lines) + "\n")
    print("\n".join(lines), f"\n-> {a.output_dir}")


if __name__ == "__main__":
    main()
