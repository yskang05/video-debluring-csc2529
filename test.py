"""Train-step time / peak GPU memory of KinematicsShiftNetPlus for crop x batch x inputs (AMP, synthetic data).

Run from the repo root:
    python bench_step.py --crop 128 192 256 --batch 1 2 4 8 --aux depth kinematics
"""
import argparse
import itertools
import sys
import time

import torch

sys.path.insert(0, ".")
from src.models.arch import KinematicsShiftNetPlus  # noqa: E402

HP = dict(input_channels=3, num_rgb_processing_features=16, num_rgb_multiframe_features=64,
          num_rgb_mf_encoding_blocks=2, stack_size_rgb_feat_ext=2, num_depth_processing_features=16,
          num_depth_multiframe_features=48, num_depth_mf_encoding_blocks=1, stack_size_depth_feat_ext=1,
          num_depth_fusion_blocks=2, stack_size_restoration=2, fusion_opt="DaT", shift_depth_feat=True)


def bench(aux: list[str], crop: int, bs: int, frames: int, iters: int) -> str:
    """Return a one-line timing/memory report for one setting (or 'OOM')."""
    torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
    net = KinematicsShiftNetPlus(aux_data=aux, out_frames=frames - 2, model_stride=1, **HP).cuda().train()
    opt = torch.optim.AdamW(net.parameters(), 3e-4); scaler = torch.cuda.amp.GradScaler()
    x = torch.rand(bs, frames, 3, crop, crop, device="cuda")
    inp = [x] + ([torch.rand(bs, frames, 1, crop, crop, device="cuda")] if "depth" in aux else []) \
              + ([torch.randn(bs, frames, 54, 1, 1, device="cuda")] if "kinematics" in aux else [])
    try:
        for it in range(iters + 1):
            if it == 1:
                torch.cuda.synchronize(); t0 = time.time()
            with torch.cuda.amp.autocast():
                loss = (net([i.half() for i in inp]) - x[:, 1:-1]).abs().mean()
            opt.zero_grad(); scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
        torch.cuda.synchronize()
        dt = (time.time() - t0) / iters
        return (f"{dt:6.3f} s/it  {bs / dt:6.1f} windows/s  {bs * crop**2 / dt / 1e6:5.2f} Mpx/s  "
                f"peak {torch.cuda.max_memory_allocated() / 2**30:5.1f} GB")
    except torch.cuda.OutOfMemoryError:
        return "OOM"


def main() -> None:
    """Sweep all crop x batch combinations and print one line each."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--crop", type=int, nargs="+", default=[192])
    ap.add_argument("--batch", type=int, nargs="+", default=[4])
    ap.add_argument("--frames", type=int, nargs="+", default=[5], help="input frames (output = frames - 2)")
    ap.add_argument("--aux", nargs="*", default=["depth", "kinematics"], help="e.g. nothing, depth, kinematics")
    ap.add_argument("--iters", type=int, default=10)
    a = ap.parse_args()
    print(f"aux={a.aux} frames={a.frames}")
    for crop, bs, fr in itertools.product(a.crop, a.batch, a.frames):
        print(f"crop {crop:3d}  batch {bs:2d}  frames {fr}: {bench(list(a.aux), crop, bs, fr, a.iters)}", flush=True)


if __name__ == "__main__":
    main()
