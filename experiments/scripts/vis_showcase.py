"""Showcase strips for the Isaac scenes: frames with large blur where the chosen model gains most over the blurred input.

Wraps src.eval.visualize (same strips/videos) and only replaces its clip/frame picker.
Usage (repo root): python outputs/isaac_eval/vis_showcase.py <scene> <ref_model_dir> <out> <run dirs...> --labels ...
"""
import sys

import pandas as pd

import src.eval.visualize as V

scene, ref, out = sys.argv[1:4]
O = "outputs/isaac_eval"


def pick(runs: list[str], n_clips: int, n_frames: int, clips) -> dict[str, list[int]]:
    """Top clips/frames by masked-PSNR gain of `ref` over the blurred input, among the 30% most blurred frames."""
    b = pd.read_csv(f"{O}/blur_input/per_frame_{scene}.csv")[["clip", "frame", "psnr_masked", "blur_px"]]
    m = pd.read_csv(ref)[["clip", "frame", "psnr_masked"]]
    g = b.merge(m, on=["clip", "frame"], suffixes=("_b", "_m"))
    g = g[g.blur_px >= g.blur_px.quantile(0.7)]
    g["gain"] = g.psnr_masked_m - g.psnr_masked_b
    top = g.groupby("clip").gain.max().nlargest(n_clips).index
    return {c: sorted(g[g["clip"] == c].nlargest(n_frames, "gain").frame.astype(int).tolist()) for c in top}


V.pick = pick
sys.argv = ["visualize", *sys.argv[4:], "--out", out, "--data_root", f"data/{scene}/test"]
V.main()
