"""LIBERO blur dataset: DAVIDE data loading + per-frame exposure-time kinematics (+ RQ4 perturbations).

Splits: train = `data/libero_blur_v*/train`, val = `data/libero_blur_v*/test` (unseen scenes; final numbers
are reported on it with the last checkpoint, never a best-val one).

Constants used in the configs (measured once on the data, 2026-11-12):
    depth range [0, 1] m: train depth p0.5 = 0.04 m, p99.5 = 0.90 (v1) / 0.98 (v2) m, so normalised depth
        = metres, clamped to [0, 1] (v2 has a few 65.535 m invalid pixels).
    gripper row 176: the Panda hand occupies rows >= ~197 (fingertips) on v1; the v2 shake moves it up to
        ~16 px higher, so masked metrics use rows [0, 176).
"""
import os.path as osp
import zlib
from typing import Annotated, Optional

import cv2
import numpy as np
import torch

from basicsr.data.davide_dataset import DavideTrainDataset, DavideValDataset

DAVIDE_DATASETS = {"train": DavideTrainDataset, "val": DavideValDataset}
FRAME_KEY = {"train": "in", "val": "blur_path"}  # where each mode lists the loaded input frames


def frame_index(path: str) -> int:
    """'clip/00000012', '.../clip/00000012.png' -> 12."""
    return int(osp.splitext(osp.basename(str(path)))[0])


def clip_of(path: str) -> str:
    """'clip/00000012' or '.../clip/00000012.png' -> 'clip'."""
    return osp.basename(osp.dirname(str(path)))


def frame_rng(seed: int, clip: str, idx: int) -> np.random.Generator:
    """Deterministic RNG per (seed, clip, frame): a frame gets the same perturbation for every variant."""
    return np.random.default_rng([seed, zlib.crc32(clip.encode()), idx])


class KinematicsSource:
    """Loads and caches per-frame kinematics from `<root>/<clip>.npz` and converts them to model inputs.

    Features with a trailing [translation (3), rotation (3)] layout:
        'rel_twist': 9 sub-exposure poses relative to mid-exposure, [m, rad] -> 54-d per frame.
        'cam_vel':   camera twist velocity -> 6-d per frame.
    Fixed physical units instead of dataset statistics: translation * `trans_scale` (default 100: cm),
    rotation * `rot_scale` (default 180/pi: degrees). Same scaling for every dataset version, so equal
    inputs mean equal physical motion.

    Optional RQ4 perturbations (deterministic per frame), in `perturb`:
        scale (float): multiply the motion (1.0 = unchanged, 0.0 = no motion).
        noise_std (float): additive Gaussian noise in the scaled units (cm / deg).
        sync_shift (float): use the kinematics of frame t + shift (linear interpolation for fractions).
        seed (int): RNG seed for the noise.
    """

    def __init__(self, root: str, feature: str = "rel_twist", trans_scale: float = 100.0,
                 rot_scale: float = 180.0 / np.pi, perturb: Optional[dict] = None) -> None:
        self.root, self.feature = root, feature
        self.unit_scale = np.array([trans_scale] * 3 + [rot_scale] * 3, np.float32)
        self.perturb = perturb or {}
        self._cache: dict[str, Annotated[np.ndarray, "T D"]] = {}

    def frames(self, clip: str) -> Annotated[np.ndarray, "T D"]:
        """Scaled per-frame features of a whole clip (cached per worker)."""
        if clip not in self._cache:
            f = np.load(osp.join(self.root, f"{clip}.npz"))[self.feature].astype(np.float32)
            self._cache[clip] = (f * self.unit_scale).reshape(len(f), -1)
        return self._cache[clip]

    def window(self, clip: str, idxs: list[int]) -> Annotated[torch.Tensor, "N D 1 1"]:
        """Features (optionally perturbed) for the given frame indices, shaped for DAVIDE's tensor ops."""
        f, p = self.frames(clip), self.perturb
        T = len(f)
        assert max(idxs) < T, f"{clip}: frame {max(idxs)} >= {T} kinematics rows"
        t = np.clip(np.asarray(idxs, np.float64) + p.get("sync_shift", 0.0), 0, T - 1)
        lo = np.floor(t).astype(int)
        a = (t - lo)[:, None].astype(np.float32)
        x = ((1 - a) * f[lo] + a * f[np.minimum(lo + 1, T - 1)]) * p.get("scale", 1.0)
        if p.get("noise_std", 0.0) > 0:
            x = x + p["noise_std"] * np.stack(
                [frame_rng(p.get("seed", 0), clip, i).standard_normal(x.shape[1]) for i in idxs]).astype(np.float32)
        return torch.from_numpy(np.ascontiguousarray(x, np.float32))[:, :, None, None]


def perturb_depth(depth: Annotated[torch.Tensor, "N 1 H W"], clip: str, idxs: list[int],
                  depth_range: list[float], perturb: dict) -> Annotated[torch.Tensor, "N 1 H W"]:
    """RQ4 depth corruption on `abs_fixed-range`-normalised depth (deterministic per frame).

    Un-normalises to metres, applies multiplicative Gaussian noise (`noise_std`) and blocky holes
    (`hole_frac` of 16x16 blocks set to 0 m, like missing sensor returns), then re-normalises.
    """
    lo, hi = depth_range
    out = depth.clone()
    H, W = depth.shape[-2:]
    for n, i in enumerate(idxs):
        rng = frame_rng(perturb.get("seed", 0), clip, i)
        d = out[n, 0].numpy() * (hi - lo) + lo
        if perturb.get("noise_std", 0.0) > 0:
            d = d * (1 + perturb["noise_std"] * rng.standard_normal(d.shape).astype(np.float32))
        if perturb.get("hole_frac", 0.0) > 0:
            m = rng.random((H // 16, W // 16)) < perturb["hole_frac"]
            d[cv2.resize(m.astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST) > 0] = 0.0
        out[n, 0] = torch.from_numpy((d - lo) / (hi - lo))
    return out


class LiberoDataset(torch.utils.data.Dataset):
    """LIBERO blur dataset for one `mode`, wrapping the matching DAVIDE dataset.

    opt['mode'] (default: basicsr's opt['phase'], i.e. the `datasets:` key name):
        'train': random N-frame windows + crops (DavideTrainDataset). All clips in meta_info_file are used
                 (DAVIDE's version keeps no keys without a val_partition_file, so keys are rebuilt here).
        'val':   whole clips, or their first `n_frames_per_video` frames (DavideValDataset). The model pads
                 clip ends and runs sliding windows (`num_frame_testing`).
    opt['kinematics'] (needed if 'kinematics' in aux_data_model): {feature, trans_scale, rot_scale};
        opt['dataroots']['kinematics'] is the npz folder.
    opt['perturb'] (val only, optional, RQ4): {seed, kinematics: {scale, noise_std, sync_shift},
                                               depth: {noise_std, hole_frac}}.
    Depth must use `abs_fixed-range` normalisation; it is clamped to [0, 1].
    opt['io_backend'] defaults to {type: disk}.
    Returns DAVIDE's (sample, keys) with `sample['kinematics']` (N, D, 1, 1) following the exact frames
    loaded (including random reversal).
    """

    def __init__(self, opt: dict) -> None:
        super().__init__()
        self.opt = opt
        self.mode: str = opt.get("mode", opt["phase"])
        opt.setdefault("io_backend", {"type": "disk"})  # PNGs read from disk (DAVIDE's train dataset requires the key)
        self.base = DAVIDE_DATASETS[self.mode](opt)
        if self.mode == "train":
            self._build_train_keys()
        aux = opt.get("aux_data_model") or []
        self.use_depth = "depth" in aux
        if self.use_depth:
            norm = opt["depth_normalization"]
            assert norm["type"] == "abs_fixed-range", "LiberoDataset expects abs_fixed-range depth"
            self.depth_range: list[float] = list(norm["depth_range"])
        p = (opt.get("perturb") or {}) if self.mode == "val" else {}
        seed = p.get("seed", 0)
        self.depth_perturb: Optional[dict] = {"seed": seed, **p["depth"]} if p.get("depth") else None
        self.kinematics: Optional[KinematicsSource] = None
        if "kinematics" in aux:
            self.kinematics = KinematicsSource(opt["dataroots"]["kinematics"], **(opt.get("kinematics") or {}),
                                               perturb={"seed": seed, **(p.get("kinematics") or {})})

    def _build_train_keys(self) -> None:
        """One key per valid window start, for every clip in meta_info_file."""
        b = self.base
        b.keys, b.intervals = [], []
        for line in open(self.opt["meta_info_file"]):
            if not line.strip():
                continue
            clip, n, _, start, interval = line.split()
            n, start, interval = int(n) - b.in_seq_length + 1, int(start), int(interval)
            b.keys += [f"{clip}/{i:{b.filename_tmpl}}" for i in range(start, start + n * interval, interval)]
            b.intervals += [interval] * n

    @property
    def keys(self) -> list[str]:
        """Train window keys ('clip/00000012'); read by DAVIDE's BalancedClipSampler."""
        return self.base.keys

    def __len__(self) -> int:
        """Number of windows (train) or clips (val)."""
        return len(self.base)

    def __getitem__(self, index: int) -> tuple[dict, dict]:
        """DAVIDE sample (+ clamped / perturbed depth) + `sample['kinematics']`."""
        sample, keys = self.base[index]
        paths = keys[FRAME_KEY[self.mode]]
        clip, idxs = clip_of(paths[0]), [frame_index(p) for p in paths]
        if self.use_depth:
            if self.depth_perturb is not None:
                sample["depth"] = perturb_depth(sample["depth"], clip, idxs, self.depth_range, self.depth_perturb)
            sample["depth"] = sample["depth"].clamp(0.0, 1.0)
        if self.kinematics is not None:
            sample["kinematics"] = self.kinematics.window(clip, idxs)
        return sample, keys
