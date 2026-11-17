"""ShiftNet (DAVIDE backbone) + exposure-time camera-motion (kinematics) conditioning."""
from typing import Annotated, Optional

import torch
import torch.nn as nn

from basicsr.models.archs.shiftnet_arch import ShiftNetPlus



class KinematicsEncoder(nn.Module):
    """Per-frame MLP embedding of exposure-time camera motion.

    Input: standardised, flattened kinematics of one frame, e.g. `rel_twist`
    (9 sub-poses x 6 = 54-d) or `cam_vel` (6-d).
    """

    def __init__(self, in_dim: int = 54, emb_dim: int = 128) -> None:
        super().__init__()
        self.net = nn.Sequential(nn.Linear(in_dim, emb_dim), nn.GELU(),
                                 nn.Linear(emb_dim, emb_dim), nn.GELU())

    def forward(self, k: Annotated[torch.Tensor, "BN D"]) -> Annotated[torch.Tensor, "BN E"]:
        """Embed (B*N, D) kinematics into (B*N, E)."""
        return self.net(k)


class KinematicsFiLM(nn.Module):
    """Channel-wise FiLM `x * (1 + gamma) + beta`, (gamma, beta) predicted from the kinematics embedding.

    The projection is zero-initialised, so the block starts as the identity: a
    kinematics-conditioned model starts out behaving exactly like the same model without kinematics.
    """

    def __init__(self, emb_dim: int, n_feat: int) -> None:
        super().__init__()
        self.proj = nn.Linear(emb_dim, 2 * n_feat)
        nn.init.zeros_(self.proj.weight)
        nn.init.zeros_(self.proj.bias)

    def forward(self, x: Annotated[torch.Tensor, "BN C H W"],
                e: Annotated[torch.Tensor, "BN E"]) -> Annotated[torch.Tensor, "BN C H W"]:
        """Modulate features `x` with the per-frame embedding `e`."""
        gamma, beta = self.proj(e).to(x.dtype)[..., None, None].chunk(2, dim=1)
        return x * (1 + gamma) + beta


class KinematicsShiftNetPlus(ShiftNetPlus):
    """ShiftNetPlus with optional exposure-time camera-motion (kinematics) conditioning.

    `aux_data` selects the extra inputs, e.g. `[]`, `['depth']`, `['kinematics']`,
    `['depth', 'kinematics']`. Depth uses DAVIDE's DaT fusion. Kinematics is injected according
    to `kinematics_mode`; with 'film', a per-frame FiLM is applied right after stage0 and stage1
    (the depth-fusion sites, after depth fusion when both are on). Without 'kinematics', this is
    numerically identical to ShiftNetPlus.

    Inputs list: `[x, depth?, kinematics?]` with x (B,N,3,H,W), depth (B,N,1,H,W),
    kinematics (B,N,D,1,1).

    Args:
        aux_data: list of auxiliary inputs.
        kinematics_dim: kinematics feature size per frame (54 for rel_twist, 6 for cam_vel).
        kinematics_emb_dim: embedding size of KinematicsEncoder.
        kinematics_mode: how kinematics are injected. Only 'film' is implemented; new modes
            (e.g. pose->pixel maps) plug in here.
        **kwargs: forwarded to ShiftNetPlus.
    """

    def __init__(self, aux_data: list[str], kinematics_dim: int = 54, kinematics_emb_dim: int = 128,
                 kinematics_mode: str = "film", **kwargs) -> None:
        super().__init__(aux_data=list(aux_data), **kwargs)
        self.use_kinematics = "kinematics" in aux_data
        self.kinematics_mode = kinematics_mode
        if not self.use_kinematics:
            return
        if kinematics_mode != "film":
            raise NotImplementedError(f"kinematics_mode={kinematics_mode!r} not implemented yet (only 'film').")
        c = self.num_rgb_processing_features
        self.kinematics_encoder = KinematicsEncoder(kinematics_dim, kinematics_emb_dim)
        self.kinematics_film_s0 = KinematicsFiLM(kinematics_emb_dim, c)
        self.kinematics_film_s1 = KinematicsFiLM(kinematics_emb_dim, c)

    def _get_inputs(self, inputs: list[torch.Tensor]
                    ) -> tuple[torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor]]:
        """Split `[x, depth?, kinematics?]` according to `aux_data`."""
        assert isinstance(inputs, list)
        x, i, z, kin = inputs[0], 1, None, None
        if self.is_depth_fusion:
            z, i = inputs[i], i + 1
        if self.use_kinematics:
            kin = inputs[i]
        return x, z, kin

    @staticmethod
    def _apply_film(film: KinematicsFiLM, x: Annotated[torch.Tensor, "B N C H W"], e: torch.Tensor) -> Annotated[torch.Tensor, "B N C H W"]:
        """Apply a per-frame FiLM block to (B, N, C, H, W) features."""
        B, N, C, H, W = x.shape
        return film(x.reshape(B * N, C, H, W), e).view(B, N, C, H, W)

    def forward(self, inputs: list[torch.Tensor]) -> Annotated[torch.Tensor, "B M 3 H W"]:
        """Restore the M = N - 2*stride centre frames of the input window."""
        x, z, kin = self._get_inputs(inputs)
        B, N, C, H, W = x.shape
        e = self.kinematics_encoder(kin.reshape(B * N, -1)) if self.use_kinematics else None

        x0, z0 = self.stage0(x, z)                       # (+ DaT depth fusion if depth)
        if e is not None:
            x0 = self._apply_film(self.kinematics_film_s0, x0, e)
        x1, z1 = self.stage1(x0, z0)                     # (+ DaT depth fusion if depth)
        if e is not None:
            x1 = self._apply_film(self.kinematics_film_s1, x1, e)
        x2 = self.stage2(x1, z1)

        if N > 1:
            s = self.model_stride if self.model_stride else (N - self.out_frames) // 2
            sl = slice(s, N - s)
            # .contiguous(): parent's stage3 uses .view, which fails on time-slices when B > 1
            feats = self.stage3(x0[:, sl].contiguous(), x1[:, sl].contiguous(), x2[:, sl].contiguous())
            pred = feats + x[:, sl].reshape(-1, C, H, W)
        else:
            pred = self.stage3(x0, x1, x2) + x.reshape(-1, C, H, W)
        return pred.view(B, -1, C, H, W)
