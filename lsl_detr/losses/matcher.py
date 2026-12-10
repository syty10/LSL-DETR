"""Hungarian bipartite matcher combining focal classification, box L1/GIoU, and sampled mask costs."""

from typing import Any, Dict, List, Tuple

from scipy.optimize import linear_sum_assignment
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from lsl_detr.utils.box_ops import box_cxcywh_to_xyxy, generalized_box_iou


def _sample_points_on_masks(masks: Tensor, coords: Tensor, mode: str = "bilinear") -> Tensor:
    """Sample [N, H, W] masks at normalized [-1, 1] coordinates [1, P, 1, 2] -> [N, P]."""
    n = masks.shape[0]
    grid = coords.expand(n, -1, -1, -1)
    sampled = F.grid_sample(masks.unsqueeze(1).float(), grid, mode=mode, align_corners=False)
    return sampled[:, 0, :, 0]


class HungarianMatcher(nn.Module):
    """Computes optimal 1-to-1 assignment between Q predictions and K ground-truth instances."""

    def __init__(
        self,
        cost_class: float = 2.0,
        cost_bbox: float = 5.0,
        cost_giou: float = 2.0,
        cost_mask: float = 2.0,
        cost_dice: float = 2.0,
        focal_alpha: float = 0.25,
        focal_gamma: float = 2.0,
        num_points: int = 4096,
    ) -> None:
        super().__init__()
        self.cost_class = cost_class
        self.cost_bbox = cost_bbox
        self.cost_giou = cost_giou
        self.cost_mask = cost_mask
        self.cost_dice = cost_dice
        self.focal_alpha = focal_alpha
        self.focal_gamma = focal_gamma
        self.num_points = num_points

    @torch.no_grad()
    def forward(
        self,
        outputs: Dict[str, Tensor],
        targets: List[Dict[str, Any]],
    ) -> List[Tuple[Tensor, Tensor]]:
        bsz, num_queries, _ = outputs["pred_logits"].shape
        pred_logits = outputs["pred_logits"].float()
        pred_boxes = outputs["pred_boxes"].float()
        pred_masks = outputs["pred_masks"].float()

        indices: List[Tuple[Tensor, Tensor]] = []
        eps = 1e-6

        for b in range(bsz):
            tgt_boxes = targets[b]["boxes"].to(device=pred_boxes.device, dtype=torch.float32)
            tgt_masks = targets[b]["masks"].to(device=pred_masks.device, dtype=torch.float32)
            k = tgt_boxes.shape[0]
            if k == 0:
                empty = torch.empty((0,), dtype=torch.int64, device=pred_boxes.device)
                indices.append((empty, empty))
                continue

            # 1. Focal classification cost (single foreground class)
            prob = pred_logits[b, :, 0].sigmoid().clamp(min=eps, max=1.0 - eps)
            neg_cost = (1.0 - self.focal_alpha) * (prob ** self.focal_gamma) * (-torch.log(1.0 - prob))
            pos_cost = self.focal_alpha * ((1.0 - prob) ** self.focal_gamma) * (-torch.log(prob))
            cost_cls = (pos_cost - neg_cost).unsqueeze(1).expand(num_queries, k)

            # 2. Box L1 + GIoU cost
            cost_bbox = torch.cdist(pred_boxes[b], tgt_boxes, p=1)
            cost_giou = -generalized_box_iou(box_cxcywh_to_xyxy(pred_boxes[b]), box_cxcywh_to_xyxy(tgt_boxes))

            # 3. Point-sampled mask BCE + Dice cost via fast matrix multiplication
            pts = torch.rand((1, self.num_points, 1, 2), device=pred_masks.device, dtype=torch.float32) * 2.0 - 1.0
            p_pts = _sample_points_on_masks(pred_masks[b], pts, mode="bilinear")
            g_pts = _sample_points_on_masks(tgt_masks, pts, mode="nearest")

            pos_bce = F.binary_cross_entropy_with_logits(p_pts, torch.ones_like(p_pts), reduction="none")
            neg_bce = F.binary_cross_entropy_with_logits(p_pts, torch.zeros_like(p_pts), reduction="none")
            cost_mask = (torch.einsum("qp,kp->qk", pos_bce, g_pts) + torch.einsum("qp,kp->qk", neg_bce, 1.0 - g_pts)) / float(
                self.num_points
            )

            p_prob = p_pts.sigmoid()
            numerator = 2.0 * torch.einsum("qp,kp->qk", p_prob, g_pts)
            denominator = p_prob.sum(dim=1, keepdim=True) + g_pts.sum(dim=1).unsqueeze(0)
            cost_dice = 1.0 - (numerator + 1.0) / (denominator + 1.0)

            cost_matrix = (
                self.cost_class * cost_cls
                + self.cost_bbox * cost_bbox
                + self.cost_giou * cost_giou
                + self.cost_mask * cost_mask
                + self.cost_dice * cost_dice
            )
            cost_np = torch.nan_to_num(cost_matrix, nan=1e6, posinf=1e6, neginf=-1e6).cpu().numpy()
            row_ind, col_ind = linear_sum_assignment(cost_np)
            indices.append(
                (
                    torch.as_tensor(row_ind, dtype=torch.int64, device=pred_boxes.device),
                    torch.as_tensor(col_ind, dtype=torch.int64, device=pred_boxes.device),
                )
            )
        return indices
