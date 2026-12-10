"""SetCriterion computing Focal, Box L1/GIoU, Point-Sampled Mask BCE/Dice, CDN, and Stability losses."""

from typing import Any, Dict, List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from lsl_detr.utils.box_ops import box_cxcywh_to_xyxy, generalized_box_iou

from .matcher import HungarianMatcher, _sample_points_on_masks


def sigmoid_focal_loss(
    inputs: Tensor,
    targets: Tensor,
    num_boxes: float,
    alpha: float = 0.25,
    gamma: float = 2.0,
) -> Tensor:
    """Compute sigmoid focal loss summed and normalized by num_boxes."""
    inputs = inputs.float()
    targets = targets.float()
    prob = inputs.sigmoid()
    ce_loss = F.binary_cross_entropy_with_logits(inputs, targets, reduction="none")
    p_t = prob * targets + (1.0 - prob) * (1.0 - targets)
    loss = ce_loss * ((1.0 - p_t) ** gamma)
    if alpha >= 0:
        alpha_t = alpha * targets + (1.0 - alpha) * (1.0 - targets)
        loss = alpha_t * loss
    return loss.sum() / max(float(num_boxes), 1.0)


def _get_src_permutation_idx(indices: List[Tuple[Tensor, Tensor]]) -> Tuple[Tensor, Tensor]:
    batch_idx = torch.cat([torch.full_like(src, i) for i, (src, _) in enumerate(indices)])
    src_idx = torch.cat([src for (src, _) in indices])
    return batch_idx, src_idx


class SetCriterion(nn.Module):
    """Multi-layer DETR + Mask2Former + CDN + Stability supervision criterion."""

    def __init__(
        self,
        matcher: HungarianMatcher,
        weight_dict: Dict[str, float],
        focal_alpha: float = 0.25,
        focal_gamma: float = 2.0,
        num_points: int = 8192,
    ) -> None:
        super().__init__()
        self.matcher = matcher
        self.weight_dict = weight_dict
        self.focal_alpha = focal_alpha
        self.focal_gamma = focal_gamma
        self.num_points = num_points
        self.register_buffer("ema_num_boxes", torch.tensor(6.0, dtype=torch.float32), persistent=False)

    def _loss_labels(
        self,
        outputs: Dict[str, Tensor],
        indices: List[Tuple[Tensor, Tensor]],
        num_boxes: float,
    ) -> Tensor:
        src_logits = outputs["pred_logits"].float()  # [B, Q, 1]
        idx = _get_src_permutation_idx(indices)
        target_classes = torch.zeros_like(src_logits)
        if idx[0].numel() > 0:
            target_classes[idx] = 1.0
        return sigmoid_focal_loss(
            src_logits, target_classes, num_boxes=num_boxes, alpha=self.focal_alpha, gamma=self.focal_gamma
        )

    def _loss_boxes(
        self,
        outputs: Dict[str, Tensor],
        targets: List[Dict[str, Any]],
        indices: List[Tuple[Tensor, Tensor]],
        num_boxes: float,
    ) -> Tuple[Tensor, Tensor]:
        idx = _get_src_permutation_idx(indices)
        device = outputs["pred_boxes"].device
        if idx[0].numel() == 0:
            zero = torch.zeros((), dtype=torch.float32, device=device)
            return zero, zero

        src_boxes = outputs["pred_boxes"][idx].float()
        target_boxes = torch.cat(
            [t["boxes"][i.to(t["boxes"].device)] for t, (_, i) in zip(targets, indices)], dim=0
        ).to(device=device, dtype=torch.float32)
        loss_bbox = F.l1_loss(src_boxes, target_boxes, reduction="sum") / max(float(num_boxes), 1.0)
        giou_diag = torch.diag(
            generalized_box_iou(box_cxcywh_to_xyxy(src_boxes), box_cxcywh_to_xyxy(target_boxes))
        )
        loss_giou = (1.0 - giou_diag).sum() / max(float(num_boxes), 1.0)
        return loss_bbox, loss_giou

    def _loss_masks(
        self,
        outputs: Dict[str, Tensor],
        targets: List[Dict[str, Any]],
        indices: List[Tuple[Tensor, Tensor]],
        num_boxes: float,
    ) -> Tuple[Tensor, Tensor]:
        idx = _get_src_permutation_idx(indices)
        device = outputs["pred_masks"].device
        if idx[0].numel() == 0:
            zero = torch.zeros((), dtype=torch.float32, device=device)
            return zero, zero

        src_masks = outputs["pred_masks"][idx].float()  # [M, Hm, Wm]
        tgt_masks = torch.cat(
            [t["masks"][i.to(t["masks"].device)] for t, (_, i) in zip(targets, indices)], dim=0
        ).to(device=device, dtype=torch.float32)

        pts = torch.rand((1, self.num_points, 1, 2), device=device, dtype=torch.float32) * 2.0 - 1.0
        p_pts = _sample_points_on_masks(src_masks, pts, mode="bilinear")
        g_pts = _sample_points_on_masks(tgt_masks, pts, mode="nearest")

        loss_bce = F.binary_cross_entropy_with_logits(p_pts, g_pts, reduction="none").mean(dim=1).sum()
        p_prob = p_pts.sigmoid()
        num = 2.0 * (p_prob * g_pts).sum(dim=1)
        den = p_prob.sum(dim=1) + g_pts.sum(dim=1)
        loss_dice = (1.0 - (num + 1.0) / (den + 1.0)).sum()

        denom = max(float(num_boxes), 1.0)
        return loss_bce / denom, loss_dice / denom

    def _loss_cdn(
        self,
        dn_out: Dict[str, Tensor],
        targets: List[Dict[str, Any]],
        dn_meta: Dict[str, Any],
    ) -> Dict[str, Tensor]:
        pred_logits = dn_out["pred_logits"].float()
        pred_boxes = dn_out["pred_boxes"].float()
        pred_masks = dn_out["pred_masks"].float()
        device = pred_logits.device

        valid_mask: Tensor = dn_meta["valid_mask"].to(device=device)
        max_gt: int = dn_meta["max_gt"]
        num_groups: int = dn_meta["num_groups"]
        gt_counts: List[int] = dn_meta["gt_counts"]

        target_cls = torch.zeros_like(pred_logits)
        pos_batch_idx = []
        pos_q_idx = []
        pos_gt_boxes = []
        pos_gt_masks = []

        for b, k in enumerate(gt_counts):
            if k == 0:
                continue
            gt_b = targets[b]["boxes"].to(device=device, dtype=torch.float32)
            gt_m = targets[b]["masks"].to(device=device, dtype=torch.float32)
            for g in range(num_groups):
                base = g * 2 * max_gt
                for j in range(k):
                    q_pos = base + j
                    target_cls[b, q_pos, 0] = 1.0
                    pos_batch_idx.append(b)
                    pos_q_idx.append(q_pos)
                    pos_gt_boxes.append(gt_b[j])
                    pos_gt_masks.append(gt_m[j])

        num_pos = max(len(pos_q_idx), 1)
        valid_logits = pred_logits[valid_mask]
        valid_targets = target_cls[valid_mask]
        loss_ce = sigmoid_focal_loss(
            valid_logits, valid_targets, num_boxes=float(num_pos), alpha=self.focal_alpha, gamma=self.focal_gamma
        )

        if not pos_q_idx:
            zero = torch.zeros((), dtype=torch.float32, device=device)
            return {"loss_ce": loss_ce, "loss_bbox": zero, "loss_giou": zero, "loss_mask": zero, "loss_dice": zero}

        b_idx = torch.tensor(pos_batch_idx, dtype=torch.long, device=device)
        q_idx = torch.tensor(pos_q_idx, dtype=torch.long, device=device)
        src_boxes = pred_boxes[b_idx, q_idx]
        tgt_boxes = torch.stack(pos_gt_boxes, dim=0)
        loss_bbox = F.l1_loss(src_boxes, tgt_boxes, reduction="sum") / float(num_pos)
        giou = torch.diag(generalized_box_iou(box_cxcywh_to_xyxy(src_boxes), box_cxcywh_to_xyxy(tgt_boxes)))
        loss_giou = (1.0 - giou).sum() / float(num_pos)

        src_masks = pred_masks[b_idx, q_idx]
        tgt_masks = torch.stack(pos_gt_masks, dim=0)
        pts = torch.rand((1, self.num_points, 1, 2), device=device, dtype=torch.float32) * 2.0 - 1.0
        p_pts = _sample_points_on_masks(src_masks, pts, mode="bilinear")
        g_pts = _sample_points_on_masks(tgt_masks, pts, mode="nearest")
        loss_mask = F.binary_cross_entropy_with_logits(p_pts, g_pts, reduction="none").mean(dim=1).sum() / float(
            num_pos
        )
        p_prob = p_pts.sigmoid()
        num = 2.0 * (p_prob * g_pts).sum(dim=1)
        den = p_prob.sum(dim=1) + g_pts.sum(dim=1)
        loss_dice = (1.0 - (num + 1.0) / (den + 1.0)).sum() / float(num_pos)

        return {
            "loss_ce": loss_ce,
            "loss_bbox": loss_bbox,
            "loss_giou": loss_giou,
            "loss_mask": loss_mask,
            "loss_dice": loss_dice,
        }

    def _loss_stability_map(self, s_stab_logits: Tensor, targets: List[Dict[str, Any]]) -> Tensor:
        """Mildly supervise pixel-level stability response S_stab with union foreground landslide masks."""
        bsz, _, h_s, w_s = s_stab_logits.shape
        device = s_stab_logits.device
        union_fg = torch.zeros((bsz, 1, h_s, w_s), dtype=torch.float32, device=device)
        for b, t in enumerate(targets):
            if t["masks"].shape[0] > 0:
                fg = (t["masks"].to(device=device, dtype=torch.float32).amax(dim=0, keepdim=True) > 0.5).float()
                fg_ds = F.interpolate(fg.unsqueeze(0), size=(h_s, w_s), mode="nearest")
                union_fg[b] = fg_ds[0]

        logits = s_stab_logits.float()
        bce = F.binary_cross_entropy_with_logits(logits, union_fg)
        prob = logits.sigmoid()
        num = 2.0 * (prob * union_fg).sum(dim=(1, 2, 3))
        den = prob.sum(dim=(1, 2, 3)) + union_fg.sum(dim=(1, 2, 3))
        dice = (1.0 - (num + 1.0) / (den + 1.0)).mean()
        return 0.5 * bce + 0.5 * dice

    def forward(self, outputs: Dict[str, Any], targets: List[Dict[str, Any]]) -> Dict[str, Tensor]:
        device = outputs["pred_logits"].device
        num_boxes = float(sum(int(t["boxes"].shape[0]) for t in targets))
        if self.training:
            self.ema_num_boxes.mul_(0.95).add_(0.05 * max(num_boxes, 1.0))
        # Prevent all-negative or 1-instance batches from inflating background focal gradients ~8-10x
        cls_num_boxes = max(num_boxes, float(self.ema_num_boxes.item()), 1.0)

        losses: Dict[str, Tensor] = {}

        # 1. Final decoder layer
        indices = self.matcher(outputs, targets)
        losses["loss_ce"] = self._loss_labels(outputs, indices, cls_num_boxes)
        lb, lg = self._loss_boxes(outputs, targets, indices, num_boxes)
        lm, ld = self._loss_masks(outputs, targets, indices, num_boxes)
        losses["loss_bbox"] = lb
        losses["loss_giou"] = lg
        losses["loss_mask"] = lm
        losses["loss_dice"] = ld

        # 2. Intermediate decoder layers
        for idx_l, aux_out in enumerate(outputs.get("aux_outputs", [])):
            idx_m = self.matcher(aux_out, targets)
            losses[f"loss_ce_{idx_l}"] = self._loss_labels(aux_out, idx_m, cls_num_boxes)
            ab, ag = self._loss_boxes(aux_out, targets, idx_m, num_boxes)
            am, ad = self._loss_masks(aux_out, targets, idx_m, num_boxes)
            losses[f"loss_bbox_{idx_l}"] = ab
            losses[f"loss_giou_{idx_l}"] = ag
            losses[f"loss_mask_{idx_l}"] = am
            losses[f"loss_dice_{idx_l}"] = ad

        # 3. Encoder PPQS / proposal layer
        if "enc_outputs" in outputs and outputs["enc_outputs"] is not None:
            enc_out = outputs["enc_outputs"]
            idx_e = self.matcher(enc_out, targets)
            losses["loss_ce_enc"] = self._loss_labels(enc_out, idx_e, cls_num_boxes)
            eb, eg = self._loss_boxes(enc_out, targets, idx_e, num_boxes)
            em, ed = self._loss_masks(enc_out, targets, idx_e, num_boxes)
            losses["loss_bbox_enc"] = eb
            losses["loss_giou_enc"] = eg
            losses["loss_mask_enc"] = em
            losses["loss_dice_enc"] = ed

        # 4. Contrastive Denoising layers
        dn_meta = outputs.get("dn_meta")
        dn_outputs = outputs.get("dn_outputs", [])
        if dn_meta is not None and dn_outputs:
            for idx_d, dn_out in enumerate(dn_outputs):
                dn_losses = self._loss_cdn(dn_out, targets, dn_meta)
                for k, v in dn_losses.items():
                    losses[f"{k}_dn_{idx_d}"] = v

        # 5. Stability response alignment
        if "s_stab_logits" in outputs and self.weight_dict.get("loss_stab", 0.0) > 0:
            losses["loss_stab"] = self._loss_stability_map(outputs["s_stab_logits"], targets)

        # Compute weighted total loss
        total_loss = torch.zeros((), dtype=torch.float32, device=device)
        for k, v in losses.items():
            base_k = k
            for suffix_prefix in ("_dn_", "_enc"):
                if suffix_prefix in k:
                    base_k = k.split(suffix_prefix)[0]
                    break
            else:
                parts = k.rsplit("_", 1)
                if len(parts) == 2 and parts[1].isdigit():
                    base_k = parts[0]
            w = self.weight_dict.get(k, self.weight_dict.get(base_k, 1.0))
            total_loss = total_loss + w * v

        losses["total_loss"] = total_loss
        return losses


def build_criterion(cfg: Dict[str, Any]) -> SetCriterion:
    """Build matcher and criterion from experiment config."""
    lcfg = cfg["loss"]
    matcher = HungarianMatcher(
        cost_class=float(lcfg.get("cost_class", 2.0)),
        cost_bbox=float(lcfg.get("cost_bbox", 5.0)),
        cost_giou=float(lcfg.get("cost_giou", 2.0)),
        cost_mask=float(lcfg.get("cost_mask", 2.0)),
        cost_dice=float(lcfg.get("cost_dice", 2.0)),
        focal_alpha=float(lcfg.get("focal_alpha", 0.25)),
        focal_gamma=float(lcfg.get("focal_gamma", 2.0)),
        num_points=int(lcfg.get("matcher_points", 4096)),
    )
    weight_dict = {
        "loss_ce": float(lcfg.get("weight_ce", 2.0)),
        "loss_bbox": float(lcfg.get("weight_bbox", 5.0)),
        "loss_giou": float(lcfg.get("weight_giou", 2.0)),
        "loss_mask": float(lcfg.get("weight_mask", 5.0)),
        "loss_dice": float(lcfg.get("weight_dice", 5.0)),
        "loss_stab": float(lcfg.get("weight_stab", 0.5)),
    }
    return SetCriterion(
        matcher=matcher,
        weight_dict=weight_dict,
        focal_alpha=float(lcfg.get("focal_alpha", 0.25)),
        focal_gamma=float(lcfg.get("focal_gamma", 2.0)),
        num_points=int(lcfg.get("loss_points", 8192)),
    )
