"""Lightweight (<1.5M) auxiliary encoder for Factor-of-Safety (FS) physical priors."""

from typing import List, Optional

import torch.nn as nn
from torch import Tensor


def _gn(channels: int, max_groups: int = 16) -> nn.GroupNorm:
    for g in range(min(max_groups, channels), 0, -1):
        if channels % g == 0:
            return nn.GroupNorm(g, channels)
    return nn.GroupNorm(1, channels)


class DepthwiseSeparableResBlock(nn.Module):
    """Lightweight depthwise-separable residual block for smooth physical fields."""

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=3, padding=1, groups=channels, bias=False),
            _gn(channels),
            nn.GELU(),
            nn.Conv2d(channels, channels, kernel_size=1, bias=False),
            _gn(channels),
        )

    def forward(self, x: Tensor) -> Tensor:
        return x + self.block(x)


class LightFSEncoder(nn.Module):
    """4-stage lightweight FS encoder (<1.5M params) aligned to strides [4, 8, 16, 32]."""

    def __init__(
        self,
        in_channels: int = 1,
        hidden_dim: int = 256,
        stage_dims: Optional[List[int]] = None,
    ) -> None:
        super().__init__()
        dims = stage_dims or [32, 64, 128, 256]
        if len(dims) != 4:
            raise ValueError(f"Expected 4 stage dims, got {dims}")

        # Stride 2 stem -> Stride 4 stage 1
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, dims[0], kernel_size=3, stride=2, padding=1, bias=False),
            _gn(dims[0]),
            nn.GELU(),
        )

        self.stages = nn.ModuleList()
        prev_c = dims[0]
        for idx, out_c in enumerate(dims):
            layers = [
                nn.Conv2d(prev_c, prev_c, kernel_size=3, stride=2, padding=1, groups=prev_c, bias=False),
                _gn(prev_c),
                nn.Conv2d(prev_c, out_c, kernel_size=1, bias=False),
                _gn(out_c),
                nn.GELU(),
                DepthwiseSeparableResBlock(out_c),
            ]
            if idx >= 1:
                layers.append(DepthwiseSeparableResBlock(out_c))
            self.stages.append(nn.Sequential(*layers))
            prev_c = out_c

        self.projections = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Conv2d(c, hidden_dim, kernel_size=1, bias=False),
                    nn.GroupNorm(32, hidden_dim),
                )
                for c in dims
            ]
        )

    def forward(self, x: Tensor) -> List[Tensor]:
        """Return projected [P2(1/4), P3(1/8), P4(1/16), P5(1/32)] auxiliary features."""
        x = self.stem(x)
        outs: List[Tensor] = []
        for stage, proj in zip(self.stages, self.projections):
            x = stage(x)
            outs.append(proj(x))
        return outs
