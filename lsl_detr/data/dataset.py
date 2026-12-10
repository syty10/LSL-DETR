"""Multimodal dataset loader for RGB PNG, 16-bit Factor-of-Safety (FS) PNG, and YOLO polygon labels."""

from __future__ import annotations

from pathlib import Path
import random
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, Subset

from .transforms import (
    DEFAULT_FS_MEAN,
    DEFAULT_FS_STD,
    MultimodalEvalTransform,
    MultimodalTrainTransform,
)

FS_UINT16_SCALE = 256.0


def _imdecode_unicode(path: Path, flags: int) -> np.ndarray:
    """Safely decode PNG/image files including non-ASCII Windows paths."""
    raw = np.fromfile(str(path), dtype=np.uint8)
    img = cv2.imdecode(raw, flags)
    if img is None:
        raise FileNotFoundError(f"Failed to decode image: {path}")
    return img


def load_yolo_segmentation_masks(label_path: Path, height: int, width: int) -> np.ndarray:
    """Rasterize YOLO segmentation polygon txt into binary instance masks [K, H, W]."""
    if not label_path.exists() or label_path.stat().st_size == 0:
        return np.zeros((0, height, width), dtype=np.float32)

    masks: List[np.ndarray] = []
    with open(label_path, "r", encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) < 7:
                continue
            coords = np.array([float(x) for x in parts[1:]], dtype=np.float32)
            if coords.size < 6 or coords.size % 2 != 0:
                continue
            pts = coords.reshape(-1, 2).copy()
            pts[:, 0] *= float(width)
            pts[:, 1] *= float(height)
            poly = np.round(pts).astype(np.int32)
            canvas = np.zeros((height, width), dtype=np.uint8)
            cv2.fillPoly(canvas, [poly], 1)
            if canvas.any():
                masks.append(canvas.astype(np.float32))

    if not masks:
        return np.zeros((0, height, width), dtype=np.float32)
    return np.stack(masks, axis=0)


class LandslideInstanceDataset(Dataset):
    """Dataset loading paired RGB PNG, 16-bit FS PNG, and YOLO polygon labels."""

    def __init__(
        self,
        data_root: str | Path,
        split: str = "train",
        img_size: int = 640,
        fs_mean: Optional[Sequence[float] | float] = None,
        fs_std: Optional[Sequence[float] | float] = None,
        is_train: bool = True,
    ) -> None:
        self.data_root = Path(data_root)
        self.split = split
        self.img_size = int(img_size)
        self.is_train = is_train

        img_dir = self.data_root / "images" / split
        all_imgs = sorted(img_dir.glob("*.png"))
        if not all_imgs:
            raise RuntimeError(f"No PNG images found in {img_dir}")

        self.samples: List[Dict[str, Any]] = []
        for idx, rgb_path in enumerate(all_imgs):
            stem = rgb_path.stem
            self.samples.append(
                {
                    "image_id": idx + 1,
                    "stem": stem,
                    "rgb_path": rgb_path,
                    "fs_path": self.data_root / "fs" / split / f"{stem}.png",
                    "label_path": self.data_root / "labels" / split / f"{stem}.txt",
                }
            )

        if fs_mean is not None and fs_std is not None:
            mean_arr = np.atleast_1d(np.asarray(fs_mean, dtype=np.float32))
            std_arr = np.atleast_1d(np.asarray(fs_std, dtype=np.float32))
        else:
            mean_arr = np.array([DEFAULT_FS_MEAN], dtype=np.float32)
            std_arr = np.array([DEFAULT_FS_STD], dtype=np.float32)

        if is_train:
            self.transform = MultimodalTrainTransform(
                img_size=self.img_size, fs_mean=mean_arr, fs_std=std_arr
            )
        else:
            self.transform = MultimodalEvalTransform(
                img_size=self.img_size, fs_mean=mean_arr, fs_std=std_arr
            )

    def __len__(self) -> int:
        return len(self.samples)

    @staticmethod
    def _load_raw_fs(fs_path: Path) -> np.ndarray:
        """Load 16-bit FS PNG and restore [0, 255] float32 scale."""
        u16 = _imdecode_unicode(fs_path, cv2.IMREAD_UNCHANGED)
        fs = u16.astype(np.float32) / np.float32(FS_UINT16_SCALE)
        if fs.ndim == 2:
            fs = fs[..., None]
        return fs

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        info = self.samples[idx]
        bgr = _imdecode_unicode(info["rgb_path"], cv2.IMREAD_COLOR)
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        orig_h, orig_w = rgb.shape[:2]

        masks = load_yolo_segmentation_masks(info["label_path"], orig_h, orig_w)
        fs_raw = self._load_raw_fs(info["fs_path"])
        if fs_raw.shape[:2] != (orig_h, orig_w):
            fs_raw = cv2.resize(fs_raw, (orig_w, orig_h), interpolation=cv2.INTER_LINEAR)[..., None]

        rgb_t, fs_t, fs_raw_t, boxes_t, labels_t, masks_t = self.transform(
            rgb, fs_raw.copy(), fs_raw, masks
        )

        target: Dict[str, Any] = {
            "boxes": boxes_t,
            "labels": labels_t,
            "masks": masks_t,
            "image_id": info["image_id"],
            "stem": info["stem"],
            "orig_size": (orig_h, orig_w),
            "size": (self.img_size, self.img_size),
        }
        return {
            "rgb": rgb_t,
            "aux": fs_t,
            "fs_raw": fs_raw_t,
            "target": target,
        }

    def get_orig_gt(self, idx: int) -> Dict[str, Any]:
        """Load ground-truth masks at original image resolution for COCOeval."""
        info = self.samples[idx]
        bgr = _imdecode_unicode(info["rgb_path"], cv2.IMREAD_COLOR)
        h, w = bgr.shape[:2]
        masks = load_yolo_segmentation_masks(info["label_path"], h, w)
        return {
            "image_id": info["image_id"],
            "stem": info["stem"],
            "height": h,
            "width": w,
            "masks": masks,
        }


def collate_fn(batch: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Collate multimodal samples with variable instance counts per image."""
    return {
        "rgb": torch.stack([item["rgb"] for item in batch], dim=0),
        "aux": torch.stack([item["aux"] for item in batch], dim=0),
        "fs_raw": torch.stack([item["fs_raw"] for item in batch], dim=0),
        "targets": [item["target"] for item in batch],
    }


def _seed_worker(worker_id: int) -> None:
    """Deterministically seed Python `random` and `numpy` inside each DataLoader worker."""
    worker_seed = torch.initial_seed() % (2**32)
    random.seed(worker_seed)
    np.random.seed(worker_seed)


def build_dataloader(
    cfg: Dict[str, Any],
    split: str,
    is_train: bool,
    max_samples: Optional[int] = None,
    seed: int = 42,
) -> Tuple[LandslideInstanceDataset, DataLoader]:
    """Construct dataset and DataLoader from experiment config."""
    data_cfg = cfg["data"]
    ds = LandslideInstanceDataset(
        data_root=data_cfg["root"],
        split=split,
        img_size=data_cfg.get("img_size", 640),
        fs_mean=data_cfg.get("fs_mean"),
        fs_std=data_cfg.get("fs_std"),
        is_train=is_train,
    )

    loader_ds: Dataset = ds
    if max_samples is not None and max_samples < len(ds):
        loader_ds = Subset(ds, list(range(max_samples)))

    batch_size = int(cfg["train"]["batch_size"] if is_train else cfg["eval"].get("batch_size", 8))
    num_workers = int(data_cfg.get("num_workers", 4))
    gen = torch.Generator()
    gen.manual_seed(int(seed))
    loader = DataLoader(
        loader_ds,
        batch_size=batch_size,
        shuffle=is_train,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        drop_last=is_train and len(loader_ds) >= batch_size,
        collate_fn=collate_fn,
        persistent_workers=num_workers > 0,
        worker_init_fn=_seed_worker,
        generator=gen,
    )
    return ds, loader
