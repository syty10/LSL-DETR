"""Visual backbone wrapper for DINOv3-ConvNeXt (Tiny / Small) with unified 256-d projections."""

from pathlib import Path
from typing import List, Optional

import timm
import torch
import torch.nn as nn
from torch import Tensor


def _load_local_weights(model: nn.Module, weight_path: str) -> None:
    """Load local checkpoint weights flexibly into a timm backbone."""
    path = Path(weight_path)
    if not path.exists():
        raise FileNotFoundError(f"Backbone pretrained_path not found: {path}")
    if path.suffix == ".safetensors":
        from safetensors.torch import load_file

        state = load_file(str(path))
    else:
        state = torch.load(str(path), map_location="cpu", weights_only=True)
    if isinstance(state, dict):
        for k in ("state_dict", "model", "teacher", "backbone"):
            if k in state and isinstance(state[k], dict):
                state = state[k]
                break
    cleaned = {}
    for k, v in state.items():
        nk = k
        for prefix in ("module.", "backbone.", "model."):
            if nk.startswith(prefix):
                nk = nk[len(prefix) :]
        cleaned[nk] = v
    missing, unexpected = model.load_state_dict(cleaned, strict=False)
    if len(missing) > len(state) * 0.5:
        raise RuntimeError(
            f"Too many missing keys ({len(missing)}) when loading {path}; unexpected={len(unexpected)}"
        )


def create_timm_features_backbone(
    model_name: str,
    pretrained: bool = True,
    pretrained_path: Optional[str] = None,
) -> nn.Module:
    """Create a 3-channel timm features_only backbone, supporting optional local weights."""
    if not pretrained:
        return timm.create_model(
            model_name,
            pretrained=False,
            features_only=True,
            in_chans=3,
        )

    if pretrained_path:
        path = Path(pretrained_path)
        if not path.is_file():
            raise FileNotFoundError(f"Backbone pretrained_path not found: {path}")
        try:
            return timm.create_model(
                model_name,
                pretrained=True,
                pretrained_cfg_overlay={"file": str(path)},
                features_only=True,
                in_chans=3,
            )
        except Exception:
            backbone = timm.create_model(
                model_name,
                pretrained=False,
                features_only=True,
                in_chans=3,
            )
            _load_local_weights(backbone, str(path))
            return backbone

    return timm.create_model(
        model_name,
        pretrained=True,
        features_only=True,
        in_chans=3,
    )


def freeze_convnext_stages(backbone: nn.Module, frozen_stages: int) -> bool:
    """Freeze stem and early stages of a timm features_only ConvNeXt; return True iff fully frozen."""
    frozen_stages = int(frozen_stages)
    if frozen_stages <= 0:
        return False

    if frozen_stages >= 4:
        for p in backbone.parameters():
            p.requires_grad = False
        backbone.eval()
        return True

    for stem_name in ("stem", "stem_0", "stem_1"):
        if hasattr(backbone, stem_name):
            mod = getattr(backbone, stem_name)
            for p in mod.parameters():
                p.requires_grad = False
            mod.eval()

    for i in range(min(frozen_stages, 4)):
        stage_name = f"stages_{i}"
        if hasattr(backbone, stage_name):
            mod = getattr(backbone, stage_name)
            for p in mod.parameters():
                p.requires_grad = False
            mod.eval()
    return False


class DINOv3ConvNeXtBackbone(nn.Module):
    """Multi-scale DINOv3-ConvNeXt visual backbone emitting P2(1/4), P3(1/8), P4(1/16), P5(1/32)."""

    def __init__(
        self,
        model_name: str = "convnext_tiny.dinov3_lvd1689m",
        pretrained: bool = True,
        pretrained_path: Optional[str] = None,
        hidden_dim: int = 256,
        frozen_stages: int = 2,
    ) -> None:
        super().__init__()
        self.model_name = model_name
        self.hidden_dim = int(hidden_dim)
        self.frozen_stages = int(frozen_stages)

        self.backbone = create_timm_features_backbone(
            model_name=model_name,
            pretrained=bool(pretrained),
            pretrained_path=pretrained_path,
        )

        self.in_channels: List[int] = list(self.backbone.feature_info.channels())
        self.strides: List[int] = list(self.backbone.feature_info.reduction())

        self.projections = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Conv2d(c, self.hidden_dim, kernel_size=1, bias=False),
                    nn.GroupNorm(32, self.hidden_dim),
                )
                for c in self.in_channels
            ]
        )

        self._fully_frozen = freeze_convnext_stages(self.backbone, frozen_stages=self.frozen_stages)

    def train(self, mode: bool = True) -> "DINOv3ConvNeXtBackbone":
        super().train(mode)
        if self._fully_frozen:
            self.backbone.eval()
        elif self.frozen_stages > 0:
            for stem_name in ("stem", "stem_0", "stem_1"):
                if hasattr(self.backbone, stem_name):
                    getattr(self.backbone, stem_name).eval()
            for i in range(min(self.frozen_stages, 4)):
                stage_name = f"stages_{i}"
                if hasattr(self.backbone, stage_name):
                    getattr(self.backbone, stage_name).eval()
        return self

    def forward(self, x: Tensor) -> List[Tensor]:
        """Extract 4 projected feature maps [P2, P3, P4, P5], each [B, hidden_dim, H/s, W/s]."""
        if self._fully_frozen:
            with torch.no_grad():
                feats = self.backbone(x)
            feats = [f.detach() for f in feats]
        else:
            feats = self.backbone(x)
        return [proj(f) for proj, f in zip(self.projections, feats)]
