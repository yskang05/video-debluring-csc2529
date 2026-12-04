"""Qualitative comparisons: blur | run 1 | run 2 | ... | GT strips with |error| maps, and side-by-side mp4s.

Usage (repo root), runs in display order (all on the same dataset):
    python -m src.eval.visualize results/rgb_v2_in5_seed13/eval/frames_libero_blur_v2 results/rgbd_kinfilm_v2_in5_seed13/eval/frames_libero_blur_v2 \
        --n_clips 4 --n_frames 3 --video
Picks the clips/frames where the LAST run beats the FIRST the most (from per_frame_<d>.csv; masked PSNR),
plus one typical frame per clip, unless --clips is given. Output: outputs/vis/<first>_vs_<last>/.
"""
import argparse
import os
import os.path as osp
import shutil
import subprocess
from typing import Annotated, Optional

import cv2
import numpy as np
import pandas as pd

from src.eval.run import GRIPPER_ROW


def parse_run(frames_dir: str) -> dict:
    """results/<name>/eval/frames_<d> (written by src.eval.run --save_frames) -> {run, dataset, csv}."""
    frames_dir = osp.normpath(frames_dir)
    ds = osp.basename(frames_dir).removeprefix("frames_")
    parent = osp.dirname(frames_dir)
    return dict(run=osp.basename(osp.dirname(parent)), dataset=ds, csv=osp.join(parent, f"per_frame_{ds}.csv"))

Img = Annotated[np.ndarray, "H W 3"]  # uint8 BGR


def label(img: Img, text: str, sub: str = "") -> Img:
    """Add a header bar with a title (and optional sub-title) above an image."""
    bar = np.full((34, img.shape[1], 3), 252, np.uint8)
    cv2.putText(bar, text, (4, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (11, 11, 11), 1, cv2.LINE_AA)
    if sub:
        cv2.putText(bar, sub, (4, 29), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (78, 81, 82), 1, cv2.LINE_AA)
    return np.vstack([bar, img])


def err_map(pred: Img, gt: Img, gain: float = 4.0) -> Img:
    """|pred - gt| (mean over RGB) x gain, as a magma heat map."""
    e = np.abs(pred.astype(np.float32) - gt.astype(np.float32)).mean(-1) * gain
    return cv2.applyColorMap(np.clip(e, 0, 255).astype(np.uint8), cv2.COLORMAP_MAGMA)


def psnr(a: Img, b: Img, row: Optional[int] = None) -> float:
    """PSNR (dB) of uint8 images, optionally only rows [0, row)."""
    a, b = a[:row].astype(np.float32), b[:row].astype(np.float32)
    return float(10 * np.log10(255 ** 2 / max(((a - b) ** 2).mean(), 1e-10)))


def gripper_line(img: Img, row: int) -> Img:
    """Dashed line marking the masked-metric boundary."""
    img = img.copy()
    for x in range(0, img.shape[1], 8):
        cv2.line(img, (x, row), (min(x + 4, img.shape[1] - 1), row), (255, 255, 255), 1)
    return img


def pick(runs: list[str], n_clips: int, n_frames: int, clips: Optional[list[str]]) -> dict[str, list[int]]:
    """Clips/frames with the largest masked-PSNR gain of the last run over the first (+1 median frame each)."""
    csvs = [parse_run(r)["csv"] for r in (runs[0], runs[-1])]
    if all(osp.exists(c) for c in csvs) and len(runs) > 1:
        a, b = (pd.read_csv(c)[["clip", "frame", "psnr_masked"]] for c in csvs)
        g = a.merge(b, on=["clip", "frame"], suffixes=("_a", "_b"))
        g["gain"] = g.psnr_masked_b - g.psnr_masked_a
        if clips is None:
            clips = list(g.groupby("clip")["gain"].mean().nlargest(n_clips).index)
        out = {}
        for c in clips:
            gc = g[g["clip"] == c].sort_values("gain")
            top = list(gc["frame"].iloc[::-1][: max(1, n_frames - 1)])
            med = int(gc["frame"].iloc[len(gc) // 2])
            out[c] = sorted(set(top + [med]))
        return out
    clips = clips or sorted(os.listdir(runs[0]))[:n_clips]
    clips = [c for c in clips if osp.isdir(osp.join(runs[0], c))]
    return {c: list(np.linspace(5, len(os.listdir(osp.join(runs[0], c))) - 6, n_frames).astype(int)) for c in clips}


def strip(frames: list[tuple[str, Img]], gt: Img, row: int) -> Img:
    """One frame: each column = image (with masked PSNR) above its |error| map; last column is GT."""
    cols = [np.vstack([label(gripper_line(img, row), name, f"{psnr(img, gt, row):.2f} dB (masked)"),
                       err_map(img, gt)]) for name, img in frames]
    legend = np.full_like(gt, 252)
    cv2.putText(legend, "|error| x4", (4, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (11, 11, 11), 1, cv2.LINE_AA)
    cv2.putText(legend, "dashed line: mask", (4, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (78, 81, 82), 1, cv2.LINE_AA)
    cols.append(np.vstack([label(gripper_line(gt, row), "ground truth", ""), legend]))
    sep = np.full((cols[0].shape[0], 4, 3), 252, np.uint8)
    out = [cols[0]]
    for c in cols[1:]:
        out += [sep, c]
    return np.vstack([np.hstack(out), np.full((6, sum(o.shape[1] for o in out), 3), 252, np.uint8)])


def write_video(path: str, frames: list[Img], fps: int) -> None:
    """mp4 (H.264 via ffmpeg when available, so it plays in browsers; else OpenCV mp4v)."""
    tmp = path + ".tmp.mp4" if shutil.which("ffmpeg") else path
    h, w = frames[0].shape[:2]
    vw = cv2.VideoWriter(tmp, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    for f in frames:
        vw.write(f)
    vw.release()
    if tmp != path:
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", tmp, "-c:v", "libx264", "-pix_fmt", "yuv420p",
                        "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2", path], check=True)
        os.remove(tmp)
    print("wrote", path)


def main() -> None:
    """Write comparison strips (PNG) and, with --video, side-by-side clips (mp4)."""
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+", help="results/<name>/eval/frames_<d> dirs, in display order")
    ap.add_argument("--labels", nargs="*", default=None, help="column names (default: run name)")
    ap.add_argument("--clips", nargs="*", default=None)
    ap.add_argument("--n_clips", type=int, default=4)
    ap.add_argument("--n_frames", type=int, default=3)
    ap.add_argument("--video", action="store_true")
    ap.add_argument("--fps", type=int, default=10)
    ap.add_argument("--data_root", default=None)
    ap.add_argument("--gripper_row", type=int, default=GRIPPER_ROW)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()

    metas = [parse_run(r) for r in a.runs]
    assert len({m["dataset"] for m in metas}) == 1, "all runs must be on the same dataset"
    ds = metas[0]["dataset"]  # folder name from src.eval.run, e.g. libero_blur_v2 (older runs: v2)
    root = a.data_root or next(r for r in (f"data/{ds}/test", f"data/libero_blur_{ds}/test") if osp.isdir(r))
    names = a.labels or [m["run"] for m in metas]
    out = a.out or osp.join("outputs", "vis", f"{metas[0]['run']}_vs_{metas[-1]['run']}")
    os.makedirs(out, exist_ok=True)
    read = lambda *p: cv2.imread(osp.join(*p))  # noqa: E731

    for clip, frames in pick(a.runs, a.n_clips, a.n_frames, a.clips).items():
        rows = []
        for t in frames:
            f = f"{t:08d}.png"
            gt = read(root, "gt", clip, f)
            cols = [("blurred input", read(root, "blur", clip, f))] + [(n, read(r, clip, f)) for n, r in zip(names, a.runs)]
            rows.append(strip(cols, gt, a.gripper_row))
        short = clip.split("__", 1)[-1]  # scene_task__demo_N
        cv2.imwrite(osp.join(out, f"strip_{short}.png"), np.vstack(rows))
        print("wrote", osp.join(out, f"strip_{short}.png"), "frames", frames)
        if a.video:
            files = sorted(os.listdir(osp.join(a.runs[0], clip)))
            vid = []
            for f in files:
                tiles = [("blurred input", read(root, "blur", clip, f))] + \
                        [(n, read(r, clip, f)) for n, r in zip(names, a.runs)] + [("ground truth", read(root, "gt", clip, f))]
                vid.append(np.hstack([label(img, n, f"frame {int(f[:-4])}") for n, img in tiles]))
            write_video(osp.join(out, f"video_{short}.mp4"), vid, a.fps)


if __name__ == "__main__":
    main()
