"""Lightweight FPN Pixel Decoder and physically grounded Stability Response Head."""

from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from lsl_detr.utils.pos_encoding import PositionEmbeddingSine


class StabilityResponseHead(nn.Module):
    """Predict fused 1/4 response map S_stab calibrated by the limit-equilibrium FS prior."""

    def __init__(
        self,
        hidden_dim: int = 256,
        fs_crit: float = 1.0,
        fs_tau: float = 1.0,
        fs_raw_divisor: float = 25.5,
    ) -> None:
        super().__init__()
        self.fs_crit = float(fs_crit)
        self.fs_tau = float(fs_tau)
        self.fs_raw_divisor = float(fs_raw_divisor)
        self.head = nn.Sequential(
            nn.Conv2d(hidden_dim * 2, hidden_dim // 2, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(16, hidden_dim // 2),
            nn.GELU(),
            nn.Conv2d(hidden_dim // 2, 1, kernel_size=1, bias=True),
        )
        self.prior_weight = nn.Parameter(torch.tensor(1.0))

    def prior_logits(self, fs_raw: Tensor, size: Tuple[int, int]) -> Tensor:
        """Compute additive physical FS prior logit map at `size`."""
        fs_p2 = F.adaptive_avg_pool2d(fs_raw.float(), size)
        fs_phys = fs_p2 / self.fs_raw_divisor
        return ((self.fs_crit - fs_phys) / self.fs_tau).clamp(-2.0, 2.0)

    def forward(
        self,
        p2_fused: Tensor,
        p2_fs: Tensor,
        fs_raw: Optional[Tensor] = None,
    ) -> Tuple[Tensor, Tensor]:
        """Return (s_stab_logits [B, 1, H/4, W/4], s_stab [B, 1, H/4, W/4] in [0, 1])."""
        logits = self.head(torch.cat([p2_fused, p2_fs], dim=1))
        if fs_raw is not None:
            prior = self.prior_logits(fs_raw, logits.shape[-2:])
            logits = logits + self.prior_weight * prior.to(logits.dtype)
        s_stab = torch.sigmoid(logits)
        return logits, s_stab


class LightweightFPNPixelDecoder(nn.Module):
    """Top-down FPN building 1/4 mask features, multi-scale decoder memory, and S_stab maps."""

    def __init__(
        self,
        hidden_dim: int = 256,
        stab_prior_fs_crit: float = 1.0,
        stab_prior_fs_tau: float = 1.0,
    ) -> None:
        super().__init__()
        self.hidden_dim = hidden_dim
        self.pos_enc = PositionEmbeddingSine(num_pos_feats=hidden_dim // 2, normalize=True)

        self.lat_convs = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Conv2d(hidden_dim, hidden_dim, kernel_size=3, padding=1, bias=False),
                    nn.GroupNorm(32, hidden_dim),
                    nn.GELU(),
                )
                for _ in range(4)  # P2, P3, P4, P5
            ]
        )
        self.mask_refine = nn.Sequential(
            nn.Conv2d(hidden_dim, hidden_dim, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(32, hidden_dim),
            nn.GELU(),
            nn.Conv2d(hidden_dim, hidden_dim, kernel_size=1, bias=True),
        )
        self.stability_head = StabilityResponseHead(
            hidden_dim=hidden_dim,
            fs_crit=stab_prior_fs_crit,
            fs_tau=stab_prior_fs_tau,
        )

    def forward(
        self,
        fused_feats: List[Tensor],
        p2_fs: Tensor,
        fs_raw: Optional[Tensor] = None,
    ) -> Dict[str, object]:
        """Compute mask_features, decoder memory pyramid [P5, P4, P3], and multi-scale S_stab."""
        p2, p3, p4, p5 = fused_feats

        m5 = self.lat_convs[3](p5)
        m4 = self.lat_convs[2](p4 + F.interpolate(m5, size=p4.shape[-2:], mode="bilinear", align_corners=False))
        m3 = self.lat_convs[1](p3 + F.interpolate(m4, size=p3.shape[-2:], mode="bilinear", align_corners=False))
        m2 = self.lat_convs[0](p2 + F.interpolate(m3, size=p2.shape[-2:], mode="bilinear", align_corners=False))

        mask_features = self.mask_refine(m2) + m2
        s_stab_logits, s_stab_p2 = self.stability_head(m2, p2_fs=p2_fs, fs_raw=fs_raw)

        # Ordered [P5 (1/32), P4 (1/16), P3 (1/8)] for coarse-to-fine decoder attention
        mem_feats = [m5, m4, m3]
        mem_pos = [self.pos_enc(m) for m in mem_feats]
        s_stab_scales = [
            F.adaptive_avg_pool2d(s_stab_p2, m.shape[-2:]) for m in mem_feats
        ]

        return {
            "mask_features": mask_features,
            "mem_feats": mem_feats,
            "mem_pos": mem_pos,
            "s_stab_logits": s_stab_logits,
            "s_stab_p2": s_stab_p2,
            "s_stab_scales": s_stab_scales,
        }
