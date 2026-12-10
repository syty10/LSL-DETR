"""Query-level PPQS, 3-layer Stability-Biased Masked-Attention Decoder, and Contrastive Denoising."""

import math
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from lsl_detr.utils.box_ops import box_cxcywh_to_xyxy, box_iou, box_xyxy_to_cxcywh
from lsl_detr.utils.misc import inverse_sigmoid


def gen_sineembed_for_boxes(pos_tensor: Tensor, dim: int = 256) -> Tensor:
    """Generate sinusoidal positional embedding from 4D normalized boxes [B, Q, 4]."""
    half = dim // 4
    scale = 2.0 * math.pi
    dim_t = torch.arange(half, dtype=torch.float32, device=pos_tensor.device)
    dim_t = 10000 ** (2 * (dim_t // 2) / half)

    embeds = []
    for i in range(4):
        coord = pos_tensor[..., i].float() * scale
        pos = coord.unsqueeze(-1) / dim_t
        pos = torch.stack((pos[..., 0::2].sin(), pos[..., 1::2].cos()), dim=-1).flatten(-2)
        embeds.append(pos)
    return torch.cat(embeds, dim=-1).to(dtype=pos_tensor.dtype)


class MLP(nn.Module):
    """Simple multi-layer perceptron."""

    def __init__(self, input_dim: int, hidden_dim: int, output_dim: int, num_layers: int) -> None:
        super().__init__()
        dims = [input_dim] + [hidden_dim] * (num_layers - 1) + [output_dim]
        self.layers = nn.ModuleList([nn.Linear(dims[i], dims[i + 1]) for i in range(num_layers)])

    def forward(self, x: Tensor) -> Tensor:
        for i, layer in enumerate(self.layers):
            x = F.gelu(layer(x)) if i < len(self.layers) - 1 else layer(x)
        return x


class MultiHeadAttentionFloat32(nn.Module):
    """Multi-head attention computing logits & softmax in float32 with optional spatial bias & masks."""

    def __init__(self, d_model: int = 256, nheads: int = 8, dropout: float = 0.0) -> None:
        super().__init__()
        if d_model % nheads != 0:
            raise ValueError(f"d_model ({d_model}) must be divisible by nheads ({nheads})")
        self.d_model = d_model
        self.nheads = nheads
        self.head_dim = d_model // nheads

        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        self.out_proj = nn.Linear(d_model, d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        q: Tensor,
        k: Tensor,
        v: Tensor,
        attn_mask: Optional[Tensor] = None,
        attn_bias: Optional[Tensor] = None,
    ) -> Tensor:
        bsz, q_len, _ = q.shape
        k_len = k.shape[1]

        qh = self.q_proj(q).view(bsz, q_len, self.nheads, self.head_dim).transpose(1, 2)
        kh = self.k_proj(k).view(bsz, k_len, self.nheads, self.head_dim).transpose(1, 2)
        vh = self.v_proj(v).view(bsz, k_len, self.nheads, self.head_dim).transpose(1, 2)

        logits = torch.matmul(qh.float(), kh.float().transpose(-2, -1)) / math.sqrt(self.head_dim)
        if attn_bias is not None:
            logits = logits + attn_bias.float()
        if attn_mask is not None:
            if attn_mask.ndim == 2:
                mask = attn_mask.unsqueeze(0).unsqueeze(0)
            elif attn_mask.ndim == 3:
                mask = attn_mask.unsqueeze(1)
            else:
                mask = attn_mask
            logits = logits.masked_fill(mask, -1e9)

        attn = torch.softmax(logits, dim=-1)
        attn = self.dropout(attn)
        out = torch.matmul(attn, vh.float()).to(q.dtype)
        out = out.transpose(1, 2).contiguous().view(bsz, q_len, self.d_model)
        return self.out_proj(out)


class MaskedStabilityDecoderLayer(nn.Module):
    """One Masked-Attention + Stability Spatial Bias + Self-Attention + FFN decoder layer."""

    def __init__(
        self,
        d_model: int = 256,
        nheads: int = 8,
        dim_feedforward: int = 1024,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.nheads = nheads

        self.cross_attn = MultiHeadAttentionFloat32(d_model, nheads, dropout=dropout)
        self.norm1 = nn.LayerNorm(d_model)

        self.self_attn = MultiHeadAttentionFloat32(d_model, nheads, dropout=dropout)
        self.norm2 = nn.LayerNorm(d_model)

        self.ffn = nn.Sequential(
            nn.Linear(d_model, dim_feedforward),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim_feedforward, d_model),
            nn.Dropout(dropout),
        )
        self.norm3 = nn.LayerNorm(d_model)

        self.stab_gate = nn.Linear(d_model, nheads)
        self.beta_heads = nn.Parameter(torch.full((nheads,), 1.0))

    def forward(
        self,
        query: Tensor,
        query_pos: Tensor,
        memory: Tensor,
        memory_pos: Tensor,
        prev_masks: Tensor,
        s_stab_map: Tensor,
        self_attn_mask: Optional[Tensor] = None,
    ) -> Tensor:
        _, _, h, w = memory.shape
        mem_flat = memory.flatten(2).transpose(1, 2)
        pos_flat = memory_pos.flatten(2).transpose(1, 2)

        resized = F.interpolate(prev_masks.float(), size=(h, w), mode="bilinear", align_corners=False)
        cross_mask = resized.sigmoid().flatten(2) < 0.5
        all_masked = cross_mask.all(dim=-1, keepdim=True)
        cross_mask = cross_mask.masked_fill(all_masked, False)

        gate = torch.sigmoid(self.stab_gate(query))  # [B, Q, nheads]
        stab_flat = s_stab_map.flatten(2).unsqueeze(1)  # [B, 1, 1, HW]
        cross_bias = (
            self.beta_heads.view(1, self.nheads, 1, 1)
            * gate.permute(0, 2, 1).unsqueeze(-1)
            * stab_flat
        )

        q_cross = query + query_pos
        k_cross = mem_flat + pos_flat
        query = self.norm1(
            query + self.cross_attn(q_cross, k_cross, mem_flat, attn_mask=cross_mask, attn_bias=cross_bias)
        )

        q_self = query + query_pos
        query = self.norm2(query + self.self_attn(q_self, q_self, query, attn_mask=self_attn_mask))
        query = self.norm3(query + self.ffn(query))
        return query


class PPQSMaskedDETRDecoder(nn.Module):
    """PPQS Query Selection + 3-Layer Stability-Biased Masked-Attention Decoder + CDN."""

    def __init__(
        self,
        hidden_dim: int = 256,
        num_queries: int = 100,
        num_layers: int = 3,
        nheads: int = 8,
        dim_feedforward: int = 1024,
        dropout: float = 0.0,
        cdn_groups: int = 5,
        cdn_max_queries: int = 100,
        cdn_box_noise_scale: float = 0.4,
    ) -> None:
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_queries = num_queries
        self.num_layers = num_layers
        self.cdn_groups = cdn_groups
        self.cdn_max_queries = cdn_max_queries
        self.cdn_box_noise_scale = cdn_box_noise_scale

        # Encoder proposal heads for PPQS
        self.enc_norm = nn.LayerNorm(hidden_dim)
        self.enc_cls_head = nn.Linear(hidden_dim, 1)
        self.enc_box_head = MLP(hidden_dim, hidden_dim, 4, num_layers=3)
        self.query_proj = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
        )
        nn.init.constant_(self.enc_cls_head.bias, -math.log((1.0 - 0.01) / 0.01))
        nn.init.zeros_(self.enc_box_head.layers[-1].weight)
        nn.init.zeros_(self.enc_box_head.layers[-1].bias)

        # Learnable positive prior weight: lambda = softplus(raw) > 0, initialised to 0.5
        self.ppqs_weight_raw = nn.Parameter(torch.tensor(math.log(math.expm1(0.5))))

        # Query positional embedding from 4D reference boxes
        self.ref_point_head = MLP(hidden_dim, hidden_dim, hidden_dim, num_layers=2)

        # Contrastive denoising query embeddings
        self.dn_label_embed = nn.Embedding(2, hidden_dim)

        # 3-layer decoder attending to P5(1/32), P4(1/16), P3(1/8)
        self.layers = nn.ModuleList(
            [
                MaskedStabilityDecoderLayer(
                    d_model=hidden_dim,
                    nheads=nheads,
                    dim_feedforward=dim_feedforward,
                    dropout=dropout,
                )
                for _ in range(num_layers)
            ]
        )

        # Prediction heads (per-layer independent box_heads for Look-Forward-Twice refinement)
        self.class_head = nn.Linear(hidden_dim, 1)
        nn.init.constant_(self.class_head.bias, -math.log((1.0 - 0.01) / 0.01))
        self.box_heads = nn.ModuleList(
            [MLP(hidden_dim, hidden_dim, 4, num_layers=3) for _ in range(num_layers)]
        )
        for bh in self.box_heads:
            nn.init.zeros_(bh.layers[-1].weight)
            nn.init.zeros_(bh.layers[-1].bias)
        self.mask_head = MLP(hidden_dim, hidden_dim, hidden_dim, num_layers=3)

    def ppqs_weight(self) -> Tensor:
        """Effective positive PPQS prior weight lambda = softplus(raw)."""
        return F.softplus(self.ppqs_weight_raw.float())

    @staticmethod
    def _boxes_to_mask_logits(boxes_cxcywh: Tensor, height: int, width: int) -> Tensor:
        """Rasterise normalized cxcywh boxes into +10 (inside) / -10 (outside) mask logits [B, Q, H, W]."""
        boxes = box_cxcywh_to_xyxy(boxes_cxcywh.float())
        ys = (torch.arange(height, device=boxes.device, dtype=torch.float32) + 0.5) / float(height)
        xs = (torch.arange(width, device=boxes.device, dtype=torch.float32) + 0.5) / float(width)
        x1, y1, x2, y2 = (boxes[..., i, None, None] for i in range(4))
        inside = (xs.view(1, 1, 1, -1) >= x1) & (xs.view(1, 1, 1, -1) <= x2)
        inside = inside & (ys.view(1, 1, -1, 1) >= y1) & (ys.view(1, 1, -1, 1) <= y2)
        return torch.where(inside, 10.0, -10.0)

    @staticmethod
    def _build_anchors(mem_feats: List[Tensor]) -> Tensor:
        """Build normalized [cx, cy, w, h] anchor grid for [P5, P4, P3]."""
        anchors = []
        base_sizes = [0.20, 0.10, 0.05]
        for lvl, feat in enumerate(mem_feats):
            _, _, h, w = feat.shape
            gy, gx = torch.meshgrid(
                torch.arange(h, dtype=torch.float32, device=feat.device),
                torch.arange(w, dtype=torch.float32, device=feat.device),
                indexing="ij",
            )
            cx = (gx + 0.5) / float(w)
            cy = (gy + 0.5) / float(h)
            size = base_sizes[min(lvl, len(base_sizes) - 1)]
            wh = torch.full_like(cx, size)
            anc = torch.stack([cx, cy, wh, wh], dim=-1).view(1, h * w, 4)
            anchors.append(anc)
        return torch.cat(anchors, dim=1)

    def _prepare_cdn(
        self,
        targets: List[Dict[str, Any]],
        device: torch.device,
        dtype: torch.dtype,
    ) -> Optional[Tuple[Tensor, Tensor, Tensor, Dict[str, Any]]]:
        """Construct positive & negative noisy queries and block-diagonal self-attention mask."""
        gt_counts = [int(t["boxes"].shape[0]) for t in targets]
        max_gt = max(gt_counts) if gt_counts else 0
        if max_gt == 0:
            return None

        num_groups = min(self.cdn_groups, max(1, self.cdn_max_queries // (2 * max_gt)))
        num_dn = num_groups * 2 * max_gt
        bsz = len(targets)

        dn_boxes = torch.zeros((bsz, num_dn, 4), dtype=torch.float32, device=device)
        dn_labels = torch.ones((bsz, num_dn), dtype=torch.long, device=device)

        pos_idx_list: List[int] = []
        neg_idx_list: List[int] = []
        valid_mask = torch.zeros((bsz, num_dn), dtype=torch.bool, device=device)

        for b, t in enumerate(targets):
            k = int(t["boxes"].shape[0])
            if k == 0:
                continue
            gt_b = t["boxes"].to(device=device, dtype=torch.float32)  # [k, 4] cxcywh
            gt_xyxy = box_cxcywh_to_xyxy(gt_b)
            wh2 = gt_b[:, 2:].repeat(1, 2)
            for g in range(num_groups):
                base = g * 2 * max_gt
                # Positive noisy copies
                diff_pos = (torch.rand((k, 4), device=device) * 2.0 - 1.0) * (0.5 * self.cdn_box_noise_scale) * wh2
                pos_xyxy = (gt_xyxy + diff_pos).clamp(0.0, 1.0)
                valid_pos_geom = (pos_xyxy[:, 2] - pos_xyxy[:, 0] > 1e-3) & (pos_xyxy[:, 3] - pos_xyxy[:, 1] > 1e-3)
                pos_xyxy = torch.where(valid_pos_geom.unsqueeze(1), pos_xyxy, gt_xyxy)
                pos_boxes = box_xyxy_to_cxcywh(pos_xyxy).clamp(1e-3, 1.0 - 1e-3)
                dn_boxes[b, base : base + k] = pos_boxes
                dn_labels[b, base : base + k] = 0
                valid_mask[b, base : base + k] = True

                # Negative noisy copies
                sign_xy = torch.where(torch.rand((k, 2), device=device) > 0.5, 1.0, -1.0)
                shift_mag = (0.8 + torch.rand((k, 2), device=device) * 0.8) * max(self.cdn_box_noise_scale / 0.4, 0.5)
                scale_wh = 0.6 + torch.rand((k, 2), device=device) * 0.8

                def _make_neg_xyxy(s_xy: Tensor) -> Tensor:
                    c_neg = gt_b[:, :2] + s_xy * shift_mag * gt_b[:, 2:]
                    wh_neg = (gt_b[:, 2:] * scale_wh).clamp(min=0.02, max=0.95)
                    return box_cxcywh_to_xyxy(torch.cat([c_neg, wh_neg], dim=-1)).clamp(0.0, 1.0)

                neg_xyxy = _make_neg_xyxy(sign_xy)
                neg_ok = (
                    (neg_xyxy[:, 2] - neg_xyxy[:, 0] >= 0.01)
                    & (neg_xyxy[:, 3] - neg_xyxy[:, 1] >= 0.01)
                    & (box_iou(neg_xyxy, gt_xyxy)[0].amax(dim=1) < 0.3)
                )
                if not bool(neg_ok.all()):
                    alt_xyxy = _make_neg_xyxy(-sign_xy)
                    alt_ok = (
                        (alt_xyxy[:, 2] - alt_xyxy[:, 0] >= 0.01)
                        & (alt_xyxy[:, 3] - alt_xyxy[:, 1] >= 0.01)
                        & (box_iou(alt_xyxy, gt_xyxy)[0].amax(dim=1) < 0.3)
                    )
                    use_alt = (~neg_ok) & alt_ok
                    neg_xyxy = torch.where(use_alt.unsqueeze(1), alt_xyxy, neg_xyxy)
                    neg_ok = neg_ok | alt_ok

                neg_boxes = box_xyxy_to_cxcywh(neg_xyxy).clamp(1e-3, 1.0 - 1e-3)
                dn_boxes[b, base + max_gt : base + max_gt + k] = neg_boxes
                dn_labels[b, base + max_gt : base + max_gt + k] = 0
                valid_mask[b, base + max_gt : base + max_gt + k] = neg_ok

        for g in range(num_groups):
            base = g * 2 * max_gt
            for i in range(max_gt):
                pos_idx_list.append(base + i)
                neg_idx_list.append(base + max_gt + i)

        dn_query = self.dn_label_embed(dn_labels).to(dtype=dtype)

        total_q = num_dn + self.num_queries
        attn_mask = torch.zeros((total_q, total_q), dtype=torch.bool, device=device)
        attn_mask[num_dn:, :num_dn] = True
        attn_mask[:num_dn, num_dn:] = True
        for g in range(num_groups):
            s = g * 2 * max_gt
            e = (g + 1) * 2 * max_gt
            attn_mask[s:e, :s] = True
            attn_mask[s:e, e:num_dn] = True

        attn_mask = attn_mask.unsqueeze(0).repeat(bsz, 1, 1)
        pad_cols = torch.zeros((bsz, total_q), dtype=torch.bool, device=device)
        pad_cols[:, :num_dn] = ~valid_mask
        attn_mask = attn_mask | pad_cols.unsqueeze(1)
        diag = torch.arange(total_q, device=device)
        attn_mask[:, diag, diag] = False

        dn_meta = {
            "num_dn": num_dn,
            "num_groups": num_groups,
            "max_gt": max_gt,
            "gt_counts": gt_counts,
            "pos_indices": pos_idx_list,
            "neg_indices": neg_idx_list,
            "valid_mask": valid_mask,
        }
        return dn_query, dn_boxes.to(dtype=dtype), attn_mask, dn_meta

    def _predict_heads(
        self, query: Tensor, ref_boxes: Tensor, mask_features: Tensor, layer_idx: int
    ) -> Tuple[Tensor, Tensor, Tensor]:
        logits = self.class_head(query)
        delta_box = self.box_heads[layer_idx](query)
        boxes = torch.sigmoid(inverse_sigmoid(ref_boxes.float()) + delta_box.float())
        mask_embed = self.mask_head(query)
        masks = torch.einsum("bqc,bchw->bqhw", mask_embed.float(), mask_features.float())
        return logits, boxes, masks

    def forward(
        self,
        pixel_out: Dict[str, Any],
        targets: Optional[List[Dict[str, Any]]] = None,
    ) -> Dict[str, Any]:
        mem_feats: List[Tensor] = pixel_out["mem_feats"]
        mem_pos: List[Tensor] = pixel_out["mem_pos"]
        s_stab_scales: List[Tensor] = pixel_out["s_stab_scales"]
        mask_features: Tensor = pixel_out["mask_features"]

        bsz = mask_features.shape[0]
        mem_flat = torch.cat([m.flatten(2).transpose(1, 2) for m in mem_feats], dim=1)
        mem_norm = self.enc_norm(mem_flat)

        anchors = self._build_anchors(mem_feats).expand(bsz, -1, -1)
        enc_logits = self.enc_cls_head(mem_norm)
        enc_boxes = torch.sigmoid(inverse_sigmoid(anchors) + self.enc_box_head(mem_norm).float())

        s_stab_flat = torch.cat([s.flatten(2).transpose(1, 2) for s in s_stab_scales], dim=1)
        stab_prob = s_stab_flat.detach().float().clamp(1e-4, 1.0 - 1e-4)
        stab_logit = torch.log(stab_prob) - torch.log1p(-stab_prob)
        enc_logits = enc_logits.float() + self.ppqs_weight() * stab_logit
        sel_score = enc_logits.squeeze(-1).float()

        topk = min(self.num_queries, mem_norm.shape[1])
        _, topk_idx = torch.topk(sel_score, topk, dim=1)

        idx_feat = topk_idx.unsqueeze(-1).expand(-1, -1, self.hidden_dim)
        idx_box = topk_idx.unsqueeze(-1).expand(-1, -1, 4)
        idx_cls = topk_idx.unsqueeze(-1)

        query = self.query_proj(torch.gather(mem_norm, 1, idx_feat))
        enc_top_logits = torch.gather(enc_logits, 1, idx_cls)
        enc_top_boxes = torch.gather(enc_boxes, 1, idx_box)
        ref_boxes_undetached = enc_top_boxes
        ref_boxes = enc_top_boxes.detach()

        enc_mask_embed = self.mask_head(query)
        enc_top_masks = torch.einsum("bqc,bchw->bqhw", enc_mask_embed.float(), mask_features.float())

        dn_meta: Optional[Dict[str, Any]] = None
        self_attn_mask: Optional[Tensor] = None
        num_dn = 0
        if self.training and targets is not None:
            cdn = self._prepare_cdn(targets, device=query.device, dtype=query.dtype)
            if cdn is not None:
                dn_query, dn_boxes, self_attn_mask, dn_meta = cdn
                num_dn = int(dn_meta["num_dn"])
                query = torch.cat([dn_query, query], dim=1)
                ref_boxes = torch.cat([dn_boxes, ref_boxes], dim=1)
                ref_boxes_undetached = torch.cat([dn_boxes, ref_boxes_undetached], dim=1)

        prev_masks = self._boxes_to_mask_logits(
            ref_boxes, mask_features.shape[-2], mask_features.shape[-1]
        )

        aux_outputs: List[Dict[str, Tensor]] = []
        dn_outputs: List[Dict[str, Tensor]] = []

        for l, layer in enumerate(self.layers):
            scale_idx = l % len(mem_feats)
            query_pos = self.ref_point_head(gen_sineembed_for_boxes(ref_boxes, self.hidden_dim))
            query = layer(
                query=query,
                query_pos=query_pos,
                memory=mem_feats[scale_idx],
                memory_pos=mem_pos[scale_idx],
                prev_masks=prev_masks,
                s_stab_map=s_stab_scales[scale_idx],
                self_attn_mask=self_attn_mask,
            )

            logits, boxes, masks = self._predict_heads(
                query, ref_boxes_undetached, mask_features, layer_idx=l
            )
            ref_boxes_undetached = boxes
            ref_boxes = boxes.detach()
            prev_masks = masks.detach()

            if num_dn > 0:
                dn_outputs.append(
                    {
                        "pred_logits": logits[:, :num_dn],
                        "pred_boxes": boxes[:, :num_dn],
                        "pred_masks": masks[:, :num_dn],
                    }
                )
                aux_outputs.append(
                    {
                        "pred_logits": logits[:, num_dn:],
                        "pred_boxes": boxes[:, num_dn:],
                        "pred_masks": masks[:, num_dn:],
                    }
                )
            else:
                aux_outputs.append(
                    {
                        "pred_logits": logits,
                        "pred_boxes": boxes,
                        "pred_masks": masks,
                    }
                )

        final_out = aux_outputs[-1]
        return {
            "pred_logits": final_out["pred_logits"],
            "pred_boxes": final_out["pred_boxes"],
            "pred_masks": final_out["pred_masks"],
            "aux_outputs": aux_outputs[:-1],
            "enc_outputs": {
                "pred_logits": enc_top_logits,
                "pred_boxes": enc_top_boxes,
                "pred_masks": enc_top_masks,
            },
            "dn_outputs": dn_outputs,
            "dn_meta": dn_meta,
        }
