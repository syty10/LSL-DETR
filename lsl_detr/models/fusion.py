"""Feature-level cross-scale multimodal fusion modules: EMFA, SCSG, ACFM, GCEM, and P2 lateral gate."""

import math
from typing import List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor


def _valid_gn_groups(channels: int, max_groups: int = 8) -> int:
    for g in range(min(max_groups, channels), 0, -1):
        if channels % g == 0:
            return g
    return 1


def _residual_fuse_block(channel: int) -> nn.Sequential:
    """concat(2C) -> C fusion block whose output is zero at init (last GroupNorm affine = 0).

    Used as `x_vis + fuse(cat)`, so every fusion point starts as the identity on the pretrained
    visual features instead of overwriting them with randomly initialised convolutions.
    """
    g = _valid_gn_groups(channel, 32)
    block = nn.Sequential(
        nn.Conv2d(2 * channel, channel, kernel_size=1, bias=False),
        nn.GroupNorm(g, channel),
        nn.SiLU(inplace=True),
        nn.Conv2d(channel, channel, kernel_size=3, padding=1, bias=False),
        nn.GroupNorm(g, channel),
    )
    nn.init.zeros_(block[-1].weight)
    nn.init.zeros_(block[-1].bias)
    return block


def get_freq_indices(method: str) -> Tuple[List[int], List[int]]:
    """Return 2D DCT basis frequency coordinates for low/top/bottom frequency bands."""
    assert method in [
        "top1", "top2", "top4", "top8", "top16", "top32",
        "bot1", "bot2", "bot4", "bot8", "bot16", "bot32",
        "low1", "low2", "low4", "low8", "low16", "low32",
    ]
    num_freq = int(method[3:])
    if "top" in method:
        all_x = [0, 0, 6, 0, 0, 1, 1, 4, 5, 1, 3, 0, 0, 0, 3, 2, 4, 6, 3, 5, 5, 2, 6, 5, 5, 3, 3, 4, 2, 2, 6, 1]
        all_y = [0, 1, 0, 5, 2, 0, 2, 0, 0, 6, 0, 4, 6, 3, 5, 2, 6, 3, 3, 3, 5, 1, 1, 2, 4, 2, 1, 1, 3, 0, 5, 3]
    elif "low" in method:
        all_x = [0, 0, 1, 1, 0, 2, 2, 1, 2, 0, 3, 4, 0, 1, 3, 0, 1, 2, 3, 4, 5, 0, 1, 2, 3, 4, 5, 6, 1, 2, 3, 4]
        all_y = [0, 1, 0, 1, 2, 0, 1, 2, 2, 3, 0, 0, 4, 3, 1, 5, 4, 3, 2, 1, 0, 6, 5, 4, 3, 2, 1, 0, 6, 5, 4, 3]
    else:
        all_x = [6, 1, 3, 3, 2, 4, 1, 2, 4, 4, 5, 1, 4, 6, 2, 5, 6, 1, 6, 2, 2, 4, 3, 3, 5, 5, 6, 2, 5, 5, 3, 6]
        all_y = [6, 4, 4, 6, 6, 3, 1, 4, 4, 5, 6, 5, 2, 2, 5, 1, 4, 3, 5, 0, 3, 1, 1, 2, 4, 2, 1, 1, 5, 3, 3, 3]
    return all_x[:num_freq], all_y[:num_freq]


class DCTLayer(nn.Module):
    """Fixed 2D DCT basis bank for multi-frequency channel recalibration."""

    def __init__(self, height: int, width: int, mapper_x: List[int], mapper_y: List[int], channel: int) -> None:
        super().__init__()
        if len(mapper_x) != len(mapper_y):
            raise ValueError("mapper_x and mapper_y length mismatch")
        if channel % len(mapper_x) != 0:
            raise ValueError(f"channel ({channel}) must be divisible by num_freq ({len(mapper_x)})")
        self.num_freq = len(mapper_x)
        self.register_buffer("weight", self._get_dct_filter(height, width, mapper_x, mapper_y, channel))

    @staticmethod
    def _build_filter(pos: int, freq: int, pos_len: int) -> float:
        result = math.cos(math.pi * freq * (pos + 0.5) / pos_len) / math.sqrt(pos_len)
        return result if freq == 0 else result * math.sqrt(2.0)

    def _get_dct_filter(
        self, tile_h: int, tile_w: int, mapper_x: List[int], mapper_y: List[int], channel: int
    ) -> Tensor:
        dct_filter = torch.zeros(channel, tile_h, tile_w)
        c_part = channel // len(mapper_x)
        for i, (u_x, v_y) in enumerate(zip(mapper_x, mapper_y)):
            fx = torch.tensor([self._build_filter(tx, u_x, tile_h) for tx in range(tile_h)])
            fy = torch.tensor([self._build_filter(ty, v_y, tile_w) for ty in range(tile_w)])
            basis = fx[:, None] * fy[None, :]
            dct_filter[i * c_part : (i + 1) * c_part] = basis.unsqueeze(0)
        return dct_filter

    def forward(self, x: Tensor) -> Tensor:
        x = x * self.weight
        return torch.sum(x, dim=[2, 3])


class EMFA(nn.Module):
    """Efficient Multi-Frequency Channel Attention (low/top/bottom DCT branches)."""

    def __init__(
        self,
        channel: int,
        dct_h: int,
        dct_w: int,
        reduction: int = 8,
        freq_methods: Optional[List[str]] = None,
    ) -> None:
        super().__init__()
        methods = freq_methods or ["low16", "top16", "bot16"]
        self.dct_h = dct_h
        self.dct_w = dct_w
        self.freq_methods = list(methods)
        self.num_branches = len(methods)

        self.dct_layers = nn.ModuleList()
        for method in methods:
            mx, my = get_freq_indices(method)
            mx = [x * max(1, dct_h // 7) for x in mx]
            my = [y * max(1, dct_w // 7) for y in my]
            self.dct_layers.append(DCTLayer(dct_h, dct_w, mx, my, channel))

        self.branch_fuse = nn.Conv1d(
            in_channels=channel,
            out_channels=channel,
            kernel_size=self.num_branches,
            groups=channel,
            bias=False,
        )
        nn.init.constant_(self.branch_fuse.weight, 1.0 / self.num_branches)

        hidden = max(8, channel // reduction)
        self.fc = nn.Sequential(
            nn.Linear(channel, hidden, bias=False),
            nn.SiLU(inplace=True),
            nn.Linear(hidden, channel, bias=False),
            nn.Sigmoid(),
        )

    def forward(self, x: Tensor) -> Tensor:
        n, c, _, _ = x.shape
        x_pooled = F.adaptive_avg_pool2d(x, (self.dct_h, self.dct_w))
        branch_feats = [layer(x_pooled) for layer in self.dct_layers]
        z = torch.stack(branch_feats, dim=2)
        z = self.branch_fuse(z).squeeze(-1)
        attn = self.fc(z).view(n, c, 1, 1)
        return x * attn


class SCSG(nn.Module):
    """Spatial Coordinate-Correlation Selective Gating for dual-modal modulation."""

    def __init__(self, channel: int, d_model: Optional[int] = None, gn_groups: int = 8) -> None:
        super().__init__()
        self.c = channel
        self.d = d_model or channel
        self.dr = max(16, self.d // 2)
        self.att_scale = nn.Parameter(torch.tensor(0.1))
        g_in = _valid_gn_groups(2 * channel, gn_groups)
        g_d = _valid_gn_groups(self.d, gn_groups)

        self.in_proj = nn.Sequential(
            nn.Conv2d(2 * channel, 2 * channel, 1, bias=False),
            nn.GroupNorm(g_in, 2 * channel),
            nn.SiLU(inplace=True),
            nn.Conv2d(2 * channel, self.d, 3, padding=1, bias=False),
            nn.GroupNorm(g_d, self.d),
            nn.SiLU(inplace=True),
            nn.Conv2d(self.d, self.d, 1, bias=False),
            nn.GroupNorm(g_d, self.d),
        )
        self.mlp = nn.Sequential(
            nn.Linear(self.d, self.dr),
            nn.LayerNorm(self.dr),
            nn.SiLU(inplace=True),
        )

        self.out_rgb = nn.Conv2d(self.d, channel, 3, padding=1, bias=True)
        self.out_fs = nn.Conv2d(self.d, channel, 3, padding=1, bias=True)
        nn.init.zeros_(self.out_rgb.weight)
        nn.init.zeros_(self.out_rgb.bias)
        nn.init.zeros_(self.out_fs.weight)
        nn.init.zeros_(self.out_fs.bias)

    def forward(self, x: Tensor) -> Tuple[Tensor, Tensor]:
        z = self.in_proj(x)
        x_h = (torch.mean(z, dim=3) + torch.amax(z, dim=3)).permute(0, 2, 1)
        x_w = (torch.mean(z, dim=2) + torch.amax(z, dim=2)).permute(0, 2, 1)

        q = self.mlp(x_h)
        k = self.mlp(x_w).transpose(1, 2)
        att = (q @ k) / math.sqrt(self.dr)
        att = F.relu(att, inplace=False).unsqueeze(1)
        y = z + self.att_scale * z * att

        g1 = torch.sigmoid(self.out_rgb(y))
        g2 = torch.sigmoid(self.out_fs(y))
        return g1, g2


class ACFM(nn.Module):
    """Asymmetric Cross-Frequency & Spatial Fusion Module (EMFA + SCSG)."""

    def __init__(
        self,
        channel: int,
        dct_h: int,
        dct_w: int,
        reduction: int = 8,
    ) -> None:
        super().__init__()
        self.freq_attention_rgb = EMFA(channel, dct_h, dct_w, reduction=reduction)
        self.freq_attention_fs = EMFA(channel, dct_h, dct_w, reduction=reduction)
        self.modal_gate = SCSG(channel)
        self.fuse = _residual_fuse_block(channel)

    def forward(self, rgb: Tensor, fs: Tensor) -> Tensor:
        rgb1 = self.freq_attention_rgb(rgb)
        fs1 = self.freq_attention_fs(fs)
        g1, g2 = self.modal_gate(torch.cat([rgb1, fs1], dim=1))
        # Signed gate (2g - 1) in [-1, 1]: identity at init (g = 0.5) and able to both amplify and
        # suppress a modality, e.g. damp FS where it is unreliable.
        rgb_out = rgb + (2.0 * g1 - 1.0) * rgb1
        fs_out = fs + (2.0 * g2 - 1.0) * fs1
        return rgb + self.fuse(torch.cat([rgb_out, fs_out], dim=1))


class GCEM(nn.Module):
    """Global Cross-Enhancement Module at 1/32: Optical features as Query, FS as Key/Value."""

    def __init__(self, channel: int = 256, reduction: int = 4, num_heads: int = 4) -> None:
        super().__init__()
        self.channel = channel
        self.qk_dim = channel // reduction
        self.num_heads = num_heads
        self.head_dim_qk = self.qk_dim // num_heads
        self.head_dim_v = channel // num_heads

        self.query_conv = nn.Conv2d(channel, self.qk_dim, kernel_size=1, bias=False)
        self.key_conv = nn.Conv2d(channel, self.qk_dim, kernel_size=1, bias=False)
        self.value_conv = nn.Conv2d(channel, channel, kernel_size=1, bias=False)
        self.output_conv = nn.Conv2d(channel, channel, kernel_size=1, bias=False)
        nn.init.zeros_(self.output_conv.weight)  # start as identity on x_rgb
        self.norm_rgb = nn.GroupNorm(1, channel)
        self.norm_aux = nn.GroupNorm(1, channel)

    def forward(self, x_rgb: Tensor, x_aux: Tensor) -> Tensor:
        b, c, h, w = x_rgb.shape
        n = h * w
        heads = self.num_heads

        nr = self.norm_rgb(x_rgb)
        na = self.norm_aux(x_aux)
        q = self.query_conv(nr).view(b, heads, self.head_dim_qk, n).permute(0, 1, 3, 2)
        k = self.key_conv(na).view(b, heads, self.head_dim_qk, n)
        v = self.value_conv(na).view(b, heads, self.head_dim_v, n).permute(0, 1, 3, 2)

        attn_logits = torch.matmul(q.float(), k.float()) / math.sqrt(self.head_dim_qk)
        attn = torch.softmax(attn_logits, dim=-1).to(v.dtype)
        out = torch.matmul(attn, v).permute(0, 1, 3, 2).contiguous().view(b, c, h, w)
        return self.output_conv(out) + x_rgb


class GatedLateralFusion(nn.Module):
    """Lightweight gated fusion at 1/4 scale preserving fine optical edges."""

    def __init__(self, channel: int = 256) -> None:
        super().__init__()
        self.gate = nn.Sequential(
            nn.Conv2d(2 * channel, channel // 4, kernel_size=1, bias=False),
            nn.GroupNorm(_valid_gn_groups(channel // 4, 8), channel // 4),
            nn.SiLU(inplace=True),
            nn.Conv2d(channel // 4, channel, kernel_size=3, padding=1, bias=True),
            nn.Sigmoid(),
        )

    def forward(self, p2_vis: Tensor, p2_fs: Tensor) -> Tensor:
        g = self.gate(torch.cat([p2_vis, p2_fs], dim=1))
        return p2_vis + g * p2_fs
