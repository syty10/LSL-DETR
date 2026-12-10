"""Top-level LSL-DETR model assembling visual backbone, Light-FS, ACFM/GCEM, FPN, and PPQS-DETR."""

from typing import Any, Dict, List, Optional

import torch.nn as nn
from torch import Tensor

from .aux_encoder import LightFSEncoder
from .backbones import DINOv3ConvNeXtBackbone
from .decoder import PPQSMaskedDETRDecoder
from .fusion import ACFM, GCEM, GatedLateralFusion
from .pixel_decoder import LightweightFPNPixelDecoder


class LSLDETR(nn.Module):
    """DINOv3-ConvNeXt + Light-FS + ACFM/GCEM + Lightweight FPN + PPQS Masked-Attention DETR."""

    def __init__(self, cfg: Dict[str, Any]) -> None:
        super().__init__()
        mcfg = cfg["model"]
        self.hidden_dim = int(mcfg.get("hidden_dim", 256))
        self.img_size = int(cfg["data"].get("img_size", 640))

        # 1. Visual backbone (DINOv3-ConvNeXt Tiny / Small)
        self.visual_backbone = DINOv3ConvNeXtBackbone(
            model_name=mcfg.get("backbone_name", "convnext_tiny.dinov3_lvd1689m"),
            pretrained=bool(mcfg.get("pretrained", True)),
            pretrained_path=mcfg.get("pretrained_path"),
            hidden_dim=self.hidden_dim,
            frozen_stages=int(mcfg.get("frozen_stages", 2)),
        )

        # 2. Lightweight Factor-of-Safety (FS) physical prior branch (<1.5M params)
        self.aux_encoder = LightFSEncoder(
            in_channels=1,
            hidden_dim=self.hidden_dim,
            stage_dims=mcfg.get("light_fs_dims", [32, 64, 128, 256]),
        )

        # 3. Feature-level cross-scale fusion (1/4 gated, 1/8 & 1/16 ACFM, 1/32 GCEM)
        self.p2_fusion = GatedLateralFusion(channel=self.hidden_dim)
        self.p3_acfm = ACFM(channel=self.hidden_dim, dct_h=28, dct_w=28)
        self.p4_acfm = ACFM(channel=self.hidden_dim, dct_h=14, dct_w=14)
        self.p5_gcem = GCEM(channel=self.hidden_dim, reduction=4, num_heads=4)

        # 4. Lightweight FPN Pixel Decoder & Stability Response Head
        self.pixel_decoder = LightweightFPNPixelDecoder(
            hidden_dim=self.hidden_dim,
            stab_prior_fs_crit=float(mcfg.get("stab_prior_fs_crit", 1.0)),
            stab_prior_fs_tau=float(mcfg.get("stab_prior_fs_tau", 1.0)),
        )

        # 5. Query-level PPQS + 3-Layer Stability-Biased Masked-Attention Decoder + CDN
        self.decoder = PPQSMaskedDETRDecoder(
            hidden_dim=self.hidden_dim,
            num_queries=int(mcfg.get("num_queries", 100)),
            num_layers=int(mcfg.get("num_decoder_layers", 3)),
            nheads=int(mcfg.get("nheads", 8)),
            dim_feedforward=int(mcfg.get("dim_feedforward", 1024)),
            dropout=float(mcfg.get("dropout", 0.0)),
            cdn_groups=int(mcfg.get("cdn_groups", 5)),
            cdn_max_queries=int(mcfg.get("cdn_max_queries", 100)),
            cdn_box_noise_scale=float(mcfg.get("cdn_box_noise_scale", 0.4)),
        )

    def forward(
        self,
        rgb: Tensor,
        aux: Tensor,
        fs_raw: Optional[Tensor] = None,
        targets: Optional[List[Dict[str, Any]]] = None,
    ) -> Dict[str, Any]:
        vis_feats = self.visual_backbone(rgb)
        aux_feats = self.aux_encoder(aux)

        p2 = self.p2_fusion(vis_feats[0], aux_feats[0])
        p3 = self.p3_acfm(vis_feats[1], aux_feats[1])
        p4 = self.p4_acfm(vis_feats[2], aux_feats[2])
        p5 = self.p5_gcem(vis_feats[3], aux_feats[3])

        pixel_out = self.pixel_decoder([p2, p3, p4, p5], p2_fs=aux_feats[0], fs_raw=fs_raw)
        dec_out = self.decoder(pixel_out, targets=targets)
        dec_out["s_stab_logits"] = pixel_out["s_stab_logits"]
        dec_out["s_stab_p2"] = pixel_out["s_stab_p2"]
        return dec_out


def build_model(cfg: Dict[str, Any]) -> LSLDETR:
    """Build LSLDETR model from configuration dictionary."""
    return LSLDETR(cfg)
