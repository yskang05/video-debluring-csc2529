"""DavideModel + kinematics input, and an LPIPS validation metric for basicsr."""
from typing import Optional

import lpips
import numpy as np
import torch

import basicsr.metrics
from basicsr.models.davide_model import DavideModel

_lpips_net: Optional[torch.nn.Module] = None


def calculate_lpips(img1: np.ndarray, img2: np.ndarray, crop_border: int = 0) -> float:
    """LPIPS (AlexNet, as in src/eval/metrics.py) between two uint8 HWC BGR images; lower is better.

    basicsr's validation passes BGR images (val.rgb2bgr: true); they are flipped to RGB here.
    Registered as `basicsr.metrics.calculate_lpips`, so `val.metrics` can use `type: calculate_lpips`.
    """
    global _lpips_net
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if _lpips_net is None:
        _lpips_net = lpips.LPIPS(net="alex", verbose=False).to(device).eval()
    if crop_border:
        img1 = img1[crop_border:-crop_border, crop_border:-crop_border]
        img2 = img2[crop_border:-crop_border, crop_border:-crop_border]

    def to_tensor(img: np.ndarray) -> torch.Tensor:
        """uint8 HWC BGR -> float (1, 3, H, W) RGB in [-1, 1]."""
        rgb = np.ascontiguousarray(img[..., ::-1])
        return torch.from_numpy(rgb).permute(2, 0, 1)[None].float().to(device) / 127.5 - 1

    with torch.no_grad():
        return _lpips_net(to_tensor(img1), to_tensor(img2)).item()


basicsr.metrics.calculate_lpips = calculate_lpips  # video_model looks metrics up by name in this module


class KinematicsDavideModel(DavideModel):
    """DavideModel that also feeds `sample['kinematics']` (B, N, D, 1, 1) to the network.

    Network input list: [blur] + [depth if 'depth' in aux_data] + [kinematics if 'kinematics' in aux_data],
    the order KinematicsShiftNetPlus expects. Never contains None (DAVIDE's padding code can't handle it).
    """

    def feed_data(self, data: tuple[dict, dict]) -> None:
        """DAVIDE inputs (+ depth) and, if used, kinematics (half precision under AMP)."""
        super().feed_data(data)
        if "kinematics" in self.aux_data:
            self.kinematics = data[0]["kinematics"].to(self.device)
            if self.enable_AMP:
                self.kinematics = self.kinematics.half()

    def get_inputs(self, float_format: bool = False) -> list[torch.Tensor]:
        """[blur, depth?, kinematics?]."""
        inputs = super().get_inputs(float_format)
        if "kinematics" in self.aux_data:
            inputs.append(self.kinematics.float() if float_format else self.kinematics)
        return inputs

    def clean_tensors(self) -> None:
        """Free per-clip tensors after validation, including depth and kinematics."""
        super().clean_tensors()
        for name in ("depth", "kinematics"):
            if hasattr(self, name):
                delattr(self, name)
