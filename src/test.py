"""Run a trained variant on the full val clips and save every restored frame (+ a quick PSNR).

Usage (repo root), with the same --opt/--set as training:
    python -m src.test --opt src/config/rgbd_kinfilm.yml --ckpt_path results/rgbd_kinfilm_v2_in5_seed13/models/net_g_latest.pth
RQ4 perturbation run (no retraining):
    ... --tag kin_noise0.5 --set datasets.val.perturb.kinematics.noise_std=0.5
The output run name is --name, or by default the run folder of --ckpt_path (results/<name>/models/...).
Writes results/<name>/<tag>/<clip>/<frame>.png, results/<name>/<tag>/psnr_quick.csv and
results/<name>/<tag>/config.yml (the exact config + command of this test run).
Final metrics (PSNR/SSIM/LPIPS, masked) come from src/eval/metrics.py on these images.
"""
import argparse
import copy
import csv
import os
import os.path as osp
import shlex
import sys

import torch

import basicsr.data
import basicsr.models
import basicsr.models.archs
from basicsr.data import create_dataset
from basicsr.models import create_model
from basicsr.utils import imwrite, tensor2img
from basicsr.utils.options import parse

from src.models import arch, model
from src import dataloader
from src.options import load_options, save_config

basicsr.models.archs._arch_modules.append(arch)
basicsr.data._dataset_modules.append(dataloader)
basicsr.models._model_modules.append(model)


def run_name_from_ckpt(ckpt_path: str) -> str:
    """results/<name>/models/net_g_<iter>.pth -> <name>; exits if the path does not have that layout."""
    models_dir = osp.dirname(osp.abspath(ckpt_path))
    if osp.basename(models_dir) != "models":
        raise SystemExit(f"cannot infer the run name from {ckpt_path} (not .../<name>/models/...): pass --name")
    return osp.basename(osp.dirname(models_dir))


def main() -> None:
    """Restore every frame of every val clip with the generator weights at `--ckpt_path`."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--opt", action="append", required=True)
    ap.add_argument("--set", nargs="*", default=[], dest="overrides")
    ap.add_argument("--ckpt_path", required=True, help="generator weights, e.g. results/<name>/models/net_g_latest.pth")
    ap.add_argument("--name", default=None, help="writes results/<name>/<tag>/ (default: the run folder of --ckpt_path)")
    ap.add_argument("--tag", default="clean", help="output subfolder, e.g. one per perturbation")
    ap.add_argument("--max_clips", type=int, default=None, help="for smoke tests")
    a = ap.parse_args()

    if not osp.isfile(a.ckpt_path):
        raise SystemExit(f"checkpoint not found: {a.ckpt_path}")
    name = a.name or run_name_from_ckpt(a.ckpt_path)
    resolved = load_options(a.opt, [*a.overrides, f"name={name}"])
    opt = parse(copy.deepcopy(resolved), is_train=False)
    opt.update(dist=False, rank=0, world_size=1)
    opt["path"]["pretrain_network_g"] = a.ckpt_path
    opt["test"] = {"enable_AMP": opt["train"]["enable_AMP"], "use_TLC": False}
    opt["datasets"]["val"]["n_frames_per_video"] = None  # full clips
    dataset = create_dataset(opt["datasets"]["val"])
    net = create_model(opt)
    net.init_testing_settings()

    out_root = osp.join(opt["path"]["results_root"], a.tag)
    os.makedirs(out_root, exist_ok=True)
    save_config(resolved, osp.join(out_root, "config.yml"), shlex.join(["python", "-m", "src.test", *sys.argv[1:]]))
    rows = []
    n = len(dataset) if a.max_clips is None else min(a.max_clips, len(dataset))
    for i in range(n):
        sample, keys = dataset[i]
        net.feed_data(({k: v[None] for k, v in sample.items()}, keys))
        net.evaluate_model("val")
        out = net.output[0].float().clamp(0, 1)          # (T, 3, H, W), cpu
        gt = net.gt[0].float().cpu()
        for t, p in enumerate(keys["gt_path"]):
            imwrite(tensor2img(out[t], rgb2bgr=True, min_max=(0, 1)),
                    osp.join(out_root, keys["folder"], osp.basename(str(p))))
        psnr = (-10 * torch.log10(((out - gt) ** 2).mean((1, 2, 3)).clamp_min(1e-10))).mean().item()
        rows.append((keys["folder"], len(out), psnr))
        print(f"[{i + 1}/{n}] {keys['folder']}: {len(out)} frames, PSNR {psnr:.2f}", flush=True)
        net.clean_tensors()
    with open(osp.join(out_root, "psnr_quick.csv"), "w", newline="") as f:
        csv.writer(f).writerows([("clip", "frames", "psnr"), *rows])
    print(f"mean PSNR over {n} clips: {sum(r[2] for r in rows) / n:.2f} -> {out_root}")


if __name__ == "__main__":
    main()
