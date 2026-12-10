"""Unified COCO (bbox & segm AP) + YOLO-style confidence-sweep P/R/F1 evaluator and profiler."""

from contextlib import contextmanager
import io
import time
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
from pycocotools import mask as mask_utils
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
import torch
import torch.nn.functional as F

from lsl_detr.utils.box_ops import box_cxcywh_to_xyxy


@contextmanager
def _suppress_stdout():
    """Suppress verbose pycocotools prints during training loops."""
    buf = io.StringIO()
    import sys

    old = sys.stdout
    sys.stdout = buf
    try:
        yield
    finally:
        sys.stdout = old


def _bbox_iou_matrix(dets_xyxy: np.ndarray, gts_xyxy: np.ndarray) -> np.ndarray:
    if len(dets_xyxy) == 0 or len(gts_xyxy) == 0:
        return np.zeros((len(dets_xyxy), len(gts_xyxy)), dtype=np.float32)
    dets = dets_xyxy[:, None, :]
    gts = gts_xyxy[None, :, :]
    ix1 = np.maximum(dets[..., 0], gts[..., 0])
    iy1 = np.maximum(dets[..., 1], gts[..., 1])
    ix2 = np.minimum(dets[..., 2], gts[..., 2])
    iy2 = np.minimum(dets[..., 3], gts[..., 3])
    inter = np.maximum(0.0, ix2 - ix1) * np.maximum(0.0, iy2 - iy1)
    area_d = np.maximum(0.0, dets[..., 2] - dets[..., 0]) * np.maximum(0.0, dets[..., 3] - dets[..., 1])
    area_g = np.maximum(0.0, gts[..., 2] - gts[..., 0]) * np.maximum(0.0, gts[..., 3] - gts[..., 1])
    return inter / (area_d + area_g - inter + 1e-9)


def _match_at_iou(iou_matrix: np.ndarray, scores: np.ndarray, iou_thr: float = 0.5) -> np.ndarray:
    """Greedy matching in descending score order (matching YOLO/COCO 1-to-1 protocol)."""
    n_det, n_gt = iou_matrix.shape
    tp = np.zeros(n_det, dtype=bool)
    if n_det == 0 or n_gt == 0:
        return tp
    order = np.argsort(-scores)
    used_gt = np.zeros(n_gt, dtype=bool)
    for d in order:
        ious = iou_matrix[d].copy()
        ious[used_gt] = -1.0
        best_g = int(np.argmax(ious))
        if ious[best_g] >= iou_thr:
            tp[d] = True
            used_gt[best_g] = True
    return tp


def _prf1_at(scores_cat: np.ndarray, tps_cat: np.ndarray, total_gt: int, thr: float) -> Tuple[float, float, float]:
    keep = scores_cat >= thr
    n_pred = int(keep.sum())
    n_tp = int(tps_cat[keep].sum()) if n_pred > 0 else 0
    p = n_tp / n_pred if n_pred > 0 else 0.0
    r = n_tp / total_gt
    f1 = (2.0 * p * r / (p + r)) if (p + r) > 0 else 0.0
    return float(p), float(r), float(f1)


def _compute_yolo_prf1(
    per_image_matches: List[Tuple[np.ndarray, np.ndarray, int]],
    fixed_thr: float = 0.25,
) -> Tuple[float, float, float, float, float]:
    """Return (P, R, F1) at fixed_thr, plus (max-F1 over sweep, best conf)."""
    total_gt = sum(n_gt for _, _, n_gt in per_image_matches)
    all_scores = [s for s, _, _ in per_image_matches if len(s) > 0]
    if total_gt == 0 or not all_scores:
        return 0.0, 0.0, 0.0, 0.0, float(fixed_thr)

    scores_cat = np.concatenate(all_scores)
    tps_cat = np.concatenate([tp for _, tp, _ in per_image_matches if len(tp) > 0])

    p, r, f1 = _prf1_at(scores_cat, tps_cat, total_gt, float(fixed_thr))

    best_f1, best_t = -1.0, float(fixed_thr)
    for t in np.linspace(0.05, 0.95, 91):
        _, _, f = _prf1_at(scores_cat, tps_cat, total_gt, float(t))
        if f > best_f1:
            best_f1, best_t = f, float(t)

    return p, r, f1, float(best_f1), best_t


def _encode_binary_mask(mask_u8: np.ndarray) -> Dict[str, Any]:
    rle = mask_utils.encode(np.asfortranarray(mask_u8))
    rle["counts"] = rle["counts"].decode("ascii")
    return rle


def _denoise_mask_and_box(
    mask_u8: np.ndarray,
    min_area: int = 4,
    min_ratio: float = 0.05,
) -> Tuple[np.ndarray, Optional[Tuple[float, float, float, float]]]:
    """Remove tiny isolated noisy connected components using O(HW) LUT and return (clean_mask, tight_xyxy)."""
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask_u8, connectivity=8)
    if num_labels <= 1:
        return mask_u8, None
    areas = stats[1:, cv2.CC_STAT_AREA]
    max_area = int(areas.max())
    thr = max(int(min_area), int(round(max_area * float(min_ratio))))
    keep_ids = np.where(areas >= thr)[0] + 1
    if keep_ids.size == 0:
        keep_ids = np.array([int(np.argmax(areas)) + 1], dtype=np.int32)

    if keep_ids.size == num_labels - 1:
        clean = mask_u8
    else:
        lut = np.zeros(num_labels, dtype=np.uint8)
        lut[keep_ids] = 1
        clean = lut[labels]

    x1 = float(stats[keep_ids, cv2.CC_STAT_LEFT].min())
    y1 = float(stats[keep_ids, cv2.CC_STAT_TOP].min())
    x2 = float((stats[keep_ids, cv2.CC_STAT_LEFT] + stats[keep_ids, cv2.CC_STAT_WIDTH]).max())
    y2 = float((stats[keep_ids, cv2.CC_STAT_TOP] + stats[keep_ids, cv2.CC_STAT_HEIGHT]).max())
    return clean, (x1, y1, x2, y2)


def _build_coco_gt(dataset) -> Tuple[COCO, Dict[int, Dict[str, Any]]]:
    """Construct in-memory pycocotools COCO GT object from original-resolution dataset labels."""
    images = []
    annotations = []
    gt_cache: Dict[int, Dict[str, Any]] = {}
    ann_id = 1

    base_ds = dataset.dataset if hasattr(dataset, "dataset") else dataset
    indices = dataset.indices if hasattr(dataset, "indices") else range(len(base_ds))

    for idx in indices:
        gt = base_ds.get_orig_gt(idx)
        img_id = gt["image_id"]
        h, w = gt["height"], gt["width"]
        images.append({"id": img_id, "width": w, "height": h, "file_name": f"{gt['stem']}.png"})

        masks = gt["masks"]
        gt_rles = []
        gt_boxes_xyxy = []
        for m in masks:
            m_u8 = (m > 0.5).astype(np.uint8)
            ys, xs = np.where(m_u8 > 0)
            if ys.size == 0:
                continue
            x1, y1, x2, y2 = float(xs.min()), float(ys.min()), float(xs.max() + 1), float(ys.max() + 1)
            bw, bh = x2 - x1, y2 - y1
            area = float(m_u8.sum())
            rle = _encode_binary_mask(m_u8)
            annotations.append(
                {
                    "id": ann_id,
                    "image_id": img_id,
                    "category_id": 1,
                    "bbox": [x1, y1, bw, bh],
                    "area": area,
                    "segmentation": rle,
                    "iscrowd": 0,
                }
            )
            gt_rles.append(rle)
            gt_boxes_xyxy.append([x1, y1, x2, y2])
            ann_id += 1

        gt_cache[img_id] = {
            "stem": gt["stem"],
            "height": h,
            "width": w,
            "rles": gt_rles,
            "boxes_xyxy": np.array(gt_boxes_xyxy, dtype=np.float32)
            if gt_boxes_xyxy
            else np.zeros((0, 4), dtype=np.float32),
        }

    coco_gt = COCO()
    coco_gt.dataset = {
        "info": {},
        "licenses": [],
        "images": images,
        "annotations": annotations,
        "categories": [{"id": 1, "name": "landslide"}],
    }
    with _suppress_stdout():
        coco_gt.createIndex()
    return coco_gt, gt_cache


@torch.no_grad()
def evaluate_model(
    model: torch.nn.Module,
    dataloader,
    device: torch.device,
    amp_dtype: Optional[torch.dtype] = None,
    score_thr: float = 0.01,
    f1_conf_thr: float = 0.25,
    return_per_image: bool = False,
    box_from_mask: bool = True,
    mask_denoise_min_area: int = 64,
    mask_denoise_min_ratio: float = 0.05,
) -> Dict[str, Any]:
    """Evaluate model returning COCO bbox/segm APs and YOLO-style P/R/F1."""
    model.eval()
    coco_gt, gt_cache = _build_coco_gt(dataloader.dataset)

    coco_dt_list: List[Dict[str, Any]] = []
    box_matches: List[Tuple[np.ndarray, np.ndarray, int]] = []
    seg_matches: List[Tuple[np.ndarray, np.ndarray, int]] = []
    per_image_records: List[Dict[str, Any]] = []

    for batch in dataloader:
        rgb = batch["rgb"].to(device, non_blocking=True)
        aux = batch["aux"].to(device, non_blocking=True)
        fs_raw = batch["fs_raw"].to(device, non_blocking=True)
        targets = batch["targets"]

        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=(amp_dtype is not None)):
            outputs = model(rgb, aux=aux, fs_raw=fs_raw)

        pred_logits = outputs["pred_logits"].float()
        pred_boxes = outputs["pred_boxes"].float()
        pred_masks = outputs["pred_masks"].float()

        for b, tgt in enumerate(targets):
            img_id = int(tgt["image_id"])
            orig_h, orig_w = tgt["orig_size"]
            gt_info = gt_cache[img_id]
            n_gt = len(gt_info["rles"])

            scores = pred_logits[b, :, 0].sigmoid()
            has_fg_pixels = (pred_masks[b] > 0.0).flatten(1).any(dim=1)
            keep = (scores >= score_thr) & has_fg_pixels
            keep_idx = torch.where(keep)[0]

            det_rles = []
            det_boxes_xyxy = []
            valid_indices = []
            if keep_idx.numel() > 0:
                sel_scores = scores[keep_idx].cpu().numpy()
                sel_boxes_norm = box_cxcywh_to_xyxy(pred_boxes[b, keep_idx]).clamp(0.0, 1.0)
                scale = torch.tensor(
                    [orig_w, orig_h, orig_w, orig_h], device=sel_boxes_norm.device, dtype=torch.float32
                )
                sel_boxes_xyxy = (sel_boxes_norm * scale).cpu().numpy()

                sel_masks_logits = pred_masks[b, keep_idx].unsqueeze(1)
                if box_from_mask:
                    low_masks_u8 = (sel_masks_logits.squeeze(1) > 0.0).cpu().numpy().astype(np.uint8)
                    hm, wm = low_masks_u8.shape[-2:]
                    sx, sy = float(orig_w) / float(wm), float(orig_h) / float(hm)
                    min_area_low = max(2, int(round(mask_denoise_min_area * (hm * wm) / max(float(orig_h * orig_w), 1.0))))
                    clean_low_list = []
                    m2b_boxes: List[Optional[Tuple[float, float, float, float]]] = []
                    for j in range(len(keep_idx)):
                        c_low, box_low = _denoise_mask_and_box(
                            low_masks_u8[j],
                            min_area=min_area_low,
                            min_ratio=mask_denoise_min_ratio,
                        )
                        clean_low_list.append(c_low)
                        if box_low is None:
                            m2b_boxes.append(None)
                        else:
                            m2b_boxes.append((box_low[0] * sx, box_low[1] * sy, box_low[2] * sx, box_low[3] * sy))
                    keep_gate = (
                        torch.from_numpy(np.stack(clean_low_list, axis=0))
                        .to(device=sel_masks_logits.device, dtype=torch.bool)
                        .unsqueeze(1)
                    )
                    sel_masks_logits = torch.where(keep_gate, sel_masks_logits, torch.full_like(sel_masks_logits, -10.0))

                sel_masks_full = (
                    F.interpolate(sel_masks_logits, size=(orig_h, orig_w), mode="bilinear", align_corners=False)
                    .squeeze(1)
                    > 0.0
                ).cpu().numpy().astype(np.uint8)

                for j in range(len(keep_idx)):
                    mask_j = sel_masks_full[j]
                    if not mask_j.any():
                        continue
                    if box_from_mask:
                        m_box = m2b_boxes[j]
                        if m_box is None:
                            continue
                        x1, y1, x2, y2 = m_box
                    else:
                        x1, y1, x2, y2 = (float(v) for v in sel_boxes_xyxy[j])
                    bw, bh = float(x2 - x1), float(y2 - y1)
                    if bw < 1.0 or bh < 1.0:
                        continue
                    rle = _encode_binary_mask(mask_j)
                    det_rles.append(rle)
                    det_boxes_xyxy.append([float(x1), float(y1), float(x2), float(y2)])
                    valid_indices.append(j)
                    coco_dt_list.append(
                        {
                            "image_id": img_id,
                            "category_id": 1,
                            "bbox": [float(x1), float(y1), bw, bh],
                            "score": float(sel_scores[j]),
                            "segmentation": rle,
                        }
                    )

            if valid_indices:
                v_scores = sel_scores[valid_indices]
                v_boxes = np.array(det_boxes_xyxy, dtype=np.float32)
                box_iou_mat = _bbox_iou_matrix(v_boxes, gt_info["boxes_xyxy"])
                box_tp = _match_at_iou(box_iou_mat, v_scores, iou_thr=0.5)

                if n_gt > 0:
                    seg_iou_mat = np.asarray(mask_utils.iou(det_rles, gt_info["rles"], [0] * n_gt), dtype=np.float32)
                else:
                    seg_iou_mat = np.zeros((len(det_rles), 0), dtype=np.float32)
                seg_tp = _match_at_iou(seg_iou_mat, v_scores, iou_thr=0.5)
            else:
                v_scores = np.zeros((0,), dtype=np.float32)
                box_tp = np.zeros((0,), dtype=bool)
                seg_tp = np.zeros((0,), dtype=bool)

            box_matches.append((v_scores, box_tp, n_gt))
            seg_matches.append((v_scores, seg_tp, n_gt))

            if return_per_image:
                keep_f1 = v_scores >= f1_conf_thr
                n_p = int(keep_f1.sum())
                n_tp_seg = int(seg_tp[keep_f1].sum()) if n_p > 0 else 0
                img_p = n_tp_seg / n_p if n_p > 0 else (1.0 if n_gt == 0 else 0.0)
                img_r = n_tp_seg / n_gt if n_gt > 0 else (1.0 if n_p == 0 else 0.0)
                img_f1 = (2 * img_p * img_r / (img_p + img_r)) if (img_p + img_r) > 0 else 0.0
                per_image_records.append(
                    {
                        "image_id": img_id,
                        "stem": gt_info["stem"],
                        "n_gt": n_gt,
                        "n_pred_at_thr": n_p,
                        "seg_tp": n_tp_seg,
                        "seg_precision": round(img_p, 4),
                        "seg_recall": round(img_r, 4),
                        "seg_f1": round(img_f1, 4),
                    }
                )

    metrics: Dict[str, Any] = {
        "box_AP": 0.0,
        "box_AP50": 0.0,
        "box_AP75": 0.0,
        "box_AP_s": 0.0,
        "box_AP_m": 0.0,
        "box_AP_l": 0.0,
        "mask_AP": 0.0,
        "mask_AP50": 0.0,
        "mask_AP75": 0.0,
        "mask_AP_s": 0.0,
        "mask_AP_m": 0.0,
        "mask_AP_l": 0.0,
    }

    if coco_dt_list and len(coco_gt.dataset["annotations"]) > 0:
        with _suppress_stdout():
            coco_dt = coco_gt.loadRes(coco_dt_list)
            for iou_type, prefix in (("bbox", "box"), ("segm", "mask")):
                ev = COCOeval(coco_gt, coco_dt, iou_type)
                ev.evaluate()
                ev.accumulate()
                ev.summarize()
                s = ev.stats
                metrics[f"{prefix}_AP"] = float(s[0])
                metrics[f"{prefix}_AP50"] = float(s[1])
                metrics[f"{prefix}_AP75"] = float(s[2])
                metrics[f"{prefix}_AP_s"] = float(s[3])
                metrics[f"{prefix}_AP_m"] = float(s[4])
                metrics[f"{prefix}_AP_l"] = float(s[5])

    bp, br, bf1, bf1_max, bthr = _compute_yolo_prf1(box_matches, fixed_thr=f1_conf_thr)
    sp, sr, sf1, sf1_max, sthr = _compute_yolo_prf1(seg_matches, fixed_thr=f1_conf_thr)
    metrics.update(
        {
            "box_P": bp,
            "box_R": br,
            "box_F1": bf1,
            "box_F1_max": bf1_max,
            "box_best_conf": bthr,
            "mask_P": sp,
            "mask_R": sr,
            "mask_F1": sf1,
            "mask_F1_max": sf1_max,
            "mask_best_conf": sthr,
            "f1_conf_thr": float(f1_conf_thr),
        }
    )

    if return_per_image:
        metrics["per_image"] = per_image_records
    return metrics


@torch.no_grad()
def profile_model(
    model: torch.nn.Module,
    img_size: int = 640,
    device: Optional[torch.device] = None,
    warmup: int = 5,
    iters: int = 20,
) -> Dict[str, float]:
    """Measure Total/Trainable/Aux Params (M), FLOPs (G), and inference FPS."""
    dev = device or next(model.parameters()).device
    model.eval()

    total_params = sum(p.numel() for p in model.parameters()) / 1e6
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad) / 1e6
    aux_params = sum(p.numel() for p in model.aux_encoder.parameters()) / 1e6

    rgb = torch.randn((1, 3, img_size, img_size), device=dev)
    aux = torch.randn((1, 1, img_size, img_size), device=dev)
    fs_raw = torch.rand((1, 1, img_size, img_size), device=dev) * 255.0

    flops_g = 0.0
    try:
        from torch.utils.flop_counter import FlopCounterMode

        with FlopCounterMode(display=False) as fc:
            _ = model(rgb, aux=aux, fs_raw=fs_raw)
        flops_g = float(fc.get_total_flops()) / 1e9
    except Exception:
        flops_g = -1.0

    for _ in range(warmup):
        _ = model(rgb, aux=aux, fs_raw=fs_raw)
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)

    t0 = time.perf_counter()
    for _ in range(iters):
        _ = model(rgb, aux=aux, fs_raw=fs_raw)
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
    dt = time.perf_counter() - t0
    fps = iters / max(dt, 1e-6)

    return {
        "total_params_M": round(total_params, 3),
        "trainable_params_M": round(trainable_params, 3),
        "aux_params_M": round(aux_params, 3),
        "flops_G": round(flops_g, 2),
        "fps": round(fps, 2),
    }
