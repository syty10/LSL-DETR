"""Synchronized multimodal augmentations for RGB, Factor-of-Safety (FS) maps, and instance masks."""

import random
from typing import Optional, Tuple

import cv2
import numpy as np
import torch
from torch import Tensor

from lsl_detr.utils.box_ops import box_xyxy_to_cxcywh, masks_to_boxes

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

# Default training-split FS statistics on the decoded [0, 255] scale (physical FS * 25.5)
DEFAULT_FS_MEAN = 84.654798
DEFAULT_FS_STD = 69.815087


def _normalize_tensors(
    rgb: np.ndarray,
    fs: np.ndarray,
    fs_raw: np.ndarray,
    fs_mean: np.ndarray,
    fs_std: np.ndarray,
) -> Tuple[Tensor, Tensor, Tensor]:
    """Convert numpy HWC images to normalized PyTorch CHW tensors."""
    rgb_t = torch.from_numpy(rgb.astype(np.float32) / 255.0)
    rgb_t = (rgb_t - torch.from_numpy(IMAGENET_MEAN)) / torch.from_numpy(IMAGENET_STD)
    rgb_t = rgb_t.permute(2, 0, 1).contiguous()

    if fs.ndim == 2:
        fs = fs[..., None]
    mean = fs_mean.reshape(1, 1, -1)
    std = np.maximum(fs_std.reshape(1, 1, -1), 1e-6)
    fs_norm = (fs.astype(np.float32) - mean) / std
    fs_t = torch.from_numpy(fs_norm).permute(2, 0, 1).contiguous()

    if fs_raw.ndim == 2:
        fs_raw = fs_raw[..., None]
    fs_raw_t = torch.from_numpy(fs_raw.astype(np.float32)).permute(2, 0, 1).contiguous()

    return rgb_t, fs_t, fs_raw_t


def _resize_sample(
    rgb: np.ndarray,
    fs: np.ndarray,
    fs_raw: np.ndarray,
    masks: np.ndarray,
    target_hw: Tuple[int, int],
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Resize RGB, normalized FS input, raw FS, and binary instance masks synchronously."""
    th, tw = target_hw
    rgb_r = cv2.resize(rgb, (tw, th), interpolation=cv2.INTER_LINEAR)

    fs_r = cv2.resize(fs, (tw, th), interpolation=cv2.INTER_LINEAR)
    if fs_r.ndim == 2:
        fs_r = fs_r[..., None]

    fs_raw_r = cv2.resize(fs_raw, (tw, th), interpolation=cv2.INTER_LINEAR)
    if fs_raw_r.ndim == 2:
        fs_raw_r = fs_raw_r[..., None]

    if masks.shape[0] > 0:
        resized_masks = np.stack(
            [cv2.resize(m, (tw, th), interpolation=cv2.INTER_NEAREST) for m in masks],
            axis=0,
        )
        resized_masks = (resized_masks > 0.5).astype(np.float32)
    else:
        resized_masks = np.zeros((0, th, tw), dtype=np.float32)

    return rgb_r, fs_r, fs_raw_r, resized_masks


def _masks_to_targets(masks_np: np.ndarray, img_size: int) -> Tuple[Tensor, Tensor, Tensor]:
    """Filter empty masks after crop/resize and return (boxes_cxcywh, labels, masks_tensor)."""
    if masks_np.shape[0] == 0:
        return (
            torch.zeros((0, 4), dtype=torch.float32),
            torch.zeros((0,), dtype=torch.int64),
            torch.zeros((0, img_size, img_size), dtype=torch.float32),
        )

    keep = masks_np.reshape(masks_np.shape[0], -1).sum(axis=1) >= 4.0
    masks_np = masks_np[keep]
    if masks_np.shape[0] == 0:
        return (
            torch.zeros((0, 4), dtype=torch.float32),
            torch.zeros((0,), dtype=torch.int64),
            torch.zeros((0, img_size, img_size), dtype=torch.float32),
        )

    masks_t = torch.from_numpy(masks_np.astype(np.float32))
    boxes_xyxy = masks_to_boxes(masks_t) / float(img_size)
    boxes_cxcywh = box_xyxy_to_cxcywh(boxes_xyxy).clamp(0.0, 1.0)
    valid = (boxes_cxcywh[:, 2] > 1e-4) & (boxes_cxcywh[:, 3] > 1e-4)
    boxes_cxcywh = boxes_cxcywh[valid]
    masks_t = masks_t[valid]
    labels_t = torch.zeros((boxes_cxcywh.shape[0],), dtype=torch.int64)
    return boxes_cxcywh, labels_t, masks_t


def _photometric_jitter_rgb(rgb: np.ndarray) -> np.ndarray:
    """Apply mild brightness, contrast, and saturation jitter to RGB only."""
    out = rgb.astype(np.float32)
    if random.random() < 0.7:
        alpha = random.uniform(0.85, 1.15)
        beta = random.uniform(-16.0, 16.0)
        out = out * alpha + beta
    if random.random() < 0.5:
        hsv = cv2.cvtColor(np.clip(out, 0, 255).astype(np.uint8), cv2.COLOR_RGB2HSV).astype(np.float32)
        hsv[..., 1] *= random.uniform(0.85, 1.15)
        hsv[..., 0] = (hsv[..., 0] + random.uniform(-6.0, 6.0)) % 180.0
        hsv[..., 1] = np.clip(hsv[..., 1], 0, 255)
        out = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2RGB).astype(np.float32)
    return np.clip(out, 0, 255).astype(np.uint8)


class MultimodalTrainTransform:
    """Synchronized geometric augmentation (640x640) + RGB-only photometric jitter."""

    def __init__(
        self,
        img_size: int = 640,
        fs_mean: Optional[np.ndarray] = None,
        fs_std: Optional[np.ndarray] = None,
        scale_min: float = 0.85,
        scale_max: float = 1.15,
    ) -> None:
        self.img_size = int(img_size)
        self.fs_mean = fs_mean if fs_mean is not None else np.array([DEFAULT_FS_MEAN], dtype=np.float32)
        self.fs_std = fs_std if fs_std is not None else np.array([DEFAULT_FS_STD], dtype=np.float32)
        self.scale_min = scale_min
        self.scale_max = scale_max

    def __call__(
        self,
        rgb: np.ndarray,
        fs: np.ndarray,
        fs_raw: np.ndarray,
        masks: np.ndarray,
    ):
        # 1. Random horizontal & vertical flips
        if random.random() < 0.5:
            rgb = np.ascontiguousarray(rgb[:, ::-1])
            fs = np.ascontiguousarray(fs[:, ::-1])
            fs_raw = np.ascontiguousarray(fs_raw[:, ::-1])
            if masks.shape[0] > 0:
                masks = np.ascontiguousarray(masks[:, :, ::-1])

        if random.random() < 0.5:
            rgb = np.ascontiguousarray(rgb[::-1, :])
            fs = np.ascontiguousarray(fs[::-1, :])
            fs_raw = np.ascontiguousarray(fs_raw[::-1, :])
            if masks.shape[0] > 0:
                masks = np.ascontiguousarray(masks[:, ::-1, :])

        # 2. Random 90-degree rotation
        k = random.randint(0, 3)
        if k > 0:
            rgb = np.ascontiguousarray(np.rot90(rgb, k, axes=(0, 1)))
            fs = np.ascontiguousarray(np.rot90(fs, k, axes=(0, 1)))
            fs_raw = np.ascontiguousarray(np.rot90(fs_raw, k, axes=(0, 1)))
            if masks.shape[0] > 0:
                masks = np.ascontiguousarray(np.rot90(masks, k, axes=(1, 2)))

        # 3. Mild random scale + crop/pad to target size
        scale = random.uniform(self.scale_min, self.scale_max)
        sh = max(32, int(round(self.img_size * scale)))
        sw = max(32, int(round(self.img_size * scale)))
        rgb, fs, fs_raw, masks = _resize_sample(rgb, fs, fs_raw, masks, (sh, sw))

        if sh > self.img_size or sw > self.img_size:
            top = random.randint(0, max(0, sh - self.img_size))
            left = random.randint(0, max(0, sw - self.img_size))
            ch = min(self.img_size, sh)
            cw = min(self.img_size, sw)
            rgb = rgb[top : top + ch, left : left + cw]
            fs = fs[top : top + ch, left : left + cw]
            fs_raw = fs_raw[top : top + ch, left : left + cw]
            if masks.shape[0] > 0:
                masks = masks[:, top : top + ch, left : left + cw]

        if rgb.shape[0] != self.img_size or rgb.shape[1] != self.img_size:
            rgb, fs, fs_raw, masks = _resize_sample(rgb, fs, fs_raw, masks, (self.img_size, self.img_size))

        # 4. Photometric jitter on RGB only (never perturb physical FS)
        rgb = _photometric_jitter_rgb(rgb)

        rgb_t, fs_t, fs_raw_t = _normalize_tensors(rgb, fs, fs_raw, self.fs_mean, self.fs_std)
        boxes_t, labels_t, masks_t = _masks_to_targets(masks, self.img_size)
        return rgb_t, fs_t, fs_raw_t, boxes_t, labels_t, masks_t


class MultimodalEvalTransform:
    """Deterministic resize to unified 640x640 resolution for val/test."""

    def __init__(
        self,
        img_size: int = 640,
        fs_mean: Optional[np.ndarray] = None,
        fs_std: Optional[np.ndarray] = None,
    ) -> None:
        self.img_size = int(img_size)
        self.fs_mean = fs_mean if fs_mean is not None else np.array([DEFAULT_FS_MEAN], dtype=np.float32)
        self.fs_std = fs_std if fs_std is not None else np.array([DEFAULT_FS_STD], dtype=np.float32)

    def __call__(
        self,
        rgb: np.ndarray,
        fs: np.ndarray,
        fs_raw: np.ndarray,
        masks: np.ndarray,
    ):
        rgb, fs, fs_raw, masks = _resize_sample(rgb, fs, fs_raw, masks, (self.img_size, self.img_size))
        rgb_t, fs_t, fs_raw_t = _normalize_tensors(rgb, fs, fs_raw, self.fs_mean, self.fs_std)
        boxes_t, labels_t, masks_t = _masks_to_targets(masks, self.img_size)
        return rgb_t, fs_t, fs_raw_t, boxes_t, labels_t, masks_t
