"""Bounding box utilities in normalized and pixel coordinates."""

from typing import Tuple

import torch
from torch import Tensor


def box_cxcywh_to_xyxy(x: Tensor) -> Tensor:
    """Convert [cx, cy, w, h] boxes to [x1, y1, x2, y2]."""
    x_c, y_c, w, h = x.unbind(-1)
    half_w = 0.5 * w
    half_h = 0.5 * h
    return torch.stack((x_c - half_w, y_c - half_h, x_c + half_w, y_c + half_h), dim=-1)


def box_xyxy_to_cxcywh(x: Tensor) -> Tensor:
    """Convert [x1, y1, x2, y2] boxes to [cx, cy, w, h]."""
    x0, y0, x1, y1 = x.unbind(-1)
    return torch.stack((0.5 * (x0 + x1), 0.5 * (y0 + y1), x1 - x0, y1 - y0), dim=-1)


def box_area(boxes: Tensor) -> Tensor:
    """Compute area of [x1, y1, x2, y2] boxes."""
    return (boxes[:, 2] - boxes[:, 0]).clamp(min=0) * (boxes[:, 3] - boxes[:, 1]).clamp(min=0)


def box_iou(boxes1: Tensor, boxes2: Tensor) -> Tuple[Tensor, Tensor]:
    """Compute pairwise IoU and union between two [N, 4] and [M, 4] xyxy box sets."""
    area1 = box_area(boxes1)
    area2 = box_area(boxes2)

    lt = torch.max(boxes1[:, None, :2], boxes2[:, :2])
    rb = torch.min(boxes1[:, None, 2:], boxes2[:, 2:])
    wh = (rb - lt).clamp(min=0)
    inter = wh[:, :, 0] * wh[:, :, 1]

    union = area1[:, None] + area2 - inter
    iou = inter / union.clamp(min=1e-7)
    return iou, union


def generalized_box_iou(boxes1: Tensor, boxes2: Tensor) -> Tensor:
    """Compute generalized IoU between [N, 4] and [M, 4] xyxy boxes."""
    iou, union = box_iou(boxes1, boxes2)

    lt = torch.min(boxes1[:, None, :2], boxes2[:, :2])
    rb = torch.max(boxes1[:, None, 2:], boxes2[:, 2:])
    wh = (rb - lt).clamp(min=0)
    area = wh[:, :, 0] * wh[:, :, 1]

    return iou - (area - union) / area.clamp(min=1e-7)


def masks_to_boxes(masks: Tensor) -> Tensor:
    """Compute tight [x1, y1, x2, y2] bounding boxes from binary masks [N, H, W]."""
    if masks.numel() == 0:
        return torch.zeros((0, 4), dtype=torch.float32, device=masks.device)

    n, h, w = masks.shape
    ys = torch.arange(0, h, dtype=torch.float32, device=masks.device)
    xs = torch.arange(0, w, dtype=torch.float32, device=masks.device)
    y_grid, x_grid = torch.meshgrid(ys, xs, indexing="ij")

    x_mask = masks > 0.5
    x_max = (x_grid.unsqueeze(0) * x_mask).flatten(1).max(dim=1).values
    x_min = torch.where(x_mask, x_grid.unsqueeze(0), torch.full_like(x_grid.unsqueeze(0), float(w))).flatten(1).min(dim=1).values
    y_max = (y_grid.unsqueeze(0) * x_mask).flatten(1).max(dim=1).values
    y_min = torch.where(x_mask, y_grid.unsqueeze(0), torch.full_like(y_grid.unsqueeze(0), float(h))).flatten(1).min(dim=1).values

    boxes = torch.stack([x_min, y_min, x_max + 1.0, y_max + 1.0], dim=1)
    empty = ~x_mask.flatten(1).any(dim=1)
    boxes[empty] = 0.0
    return boxes
