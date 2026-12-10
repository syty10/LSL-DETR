"""Self-contained smoke test using synthetic RGB + 16-bit FS + YOLO polygon data."""

from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time

import cv2
import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from lsl_detr.data import LandslideInstanceDataset, collate_fn
from lsl_detr.losses import build_criterion
from lsl_detr.models import LightFSEncoder, build_model
from lsl_detr.utils import load_config


def _imwrite_unicode(path: Path, img: np.ndarray) -> None:
    """Safely encode and write PNG files even on non-ASCII Windows paths."""
    ok, buf = cv2.imencode(".png", img)
    if not ok:
        raise RuntimeError(f"Failed to encode PNG for {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(buf.tobytes())


def _create_synthetic_dataset(root: Path, img_size: int = 256) -> None:
    """Create a tiny synthetic train/val/test dataset with positive and negative samples."""
    rng = np.random.default_rng(42)
    split_counts = {"train": 6, "val": 4, "test": 4}

    for split, count in split_counts.items():
        for i in range(count):
            stem = f"sample_{i:02d}"
            rgb = rng.integers(40, 200, size=(img_size, img_size, 3), dtype=np.uint8)
            fs_phys = rng.uniform(1.5, 4.0, size=(img_size, img_size)).astype(np.float32)

            is_positive = (i % 2 == 0)
            label_lines = []
            if is_positive:
                # Place an unstable landslide patch with lower FS (< 1.0) and distinct RGB texture
                cx = 0.35 + 0.1 * (i % 3)
                cy = 0.45 + 0.08 * (i % 2)
                w, h = 0.24, 0.20
                x1, x2 = cx - w / 2, cx + w / 2
                y1, y2 = cy - h / 2, cy + h / 2
                px1, px2 = int(x1 * img_size), int(x2 * img_size)
                py1, py2 = int(y1 * img_size), int(y2 * img_size)
                rgb[py1:py2, px1:px2] = np.array([170, 120, 80], dtype=np.uint8)
                fs_phys[py1:py2, px1:px2] = 0.75
                poly = f"0 {x1:.4f} {y1:.4f} {x2:.4f} {y1:.4f} {x2:.4f} {y2:.4f} {x1:.4f} {y2:.4f}"
                label_lines.append(poly)

            # Encode physical FS [0, 10] -> raw [0, 255] -> 16-bit PNG (raw * 256)
            fs_raw = np.clip(fs_phys * 25.5, 0.0, 255.0)
            fs_u16 = np.round(fs_raw * 256.0).astype(np.uint16)

            _imwrite_unicode(root / "images" / split / f"{stem}.png", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
            _imwrite_unicode(root / "fs" / split / f"{stem}.png", fs_u16)

            lbl_path = root / "labels" / split / f"{stem}.txt"
            lbl_path.parent.mkdir(parents=True, exist_ok=True)
            lbl_path.write_text("\n".join(label_lines) + ("\n" if label_lines else ""), encoding="utf-8")


def test_light_fs_budget() -> None:
    enc = LightFSEncoder(in_channels=1, hidden_dim=256)
    n_params = sum(p.numel() for p in enc.parameters())
    print(f"[Check 1] LightFSEncoder params: {n_params / 1e6:.4f}M (< 1.5M required)")
    assert n_params < 1_500_000, f"LightFSEncoder too large: {n_params}"


def test_main_models_forward_backward(device: torch.device, data_root: Path) -> None:
    config_paths = [
        "configs/lsl_detr_tiny.yaml",
        "configs/lsl_detr_small.yaml",
    ]
    amp_dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else None

    ds = LandslideInstanceDataset(
        data_root=data_root,
        split="train",
        img_size=640,
        is_train=True,
    )
    batch_mixed = collate_fn([ds[0], ds[1]])  # sample_00 (positive) + sample_01 (negative)
    batch_neg = collate_fn([ds[1], ds[3]])    # all-negative

    for rel_cfg in config_paths:
        t0 = time.time()
        cfg = load_config(
            PROJECT_ROOT / rel_cfg,
            overrides=["model.pretrained=false", f"data.root={data_root}"],
        )
        model = build_model(cfg).to(device)
        criterion = build_criterion(cfg).to(device)
        model.train()

        for tag, batch in (("mixed_pos_neg", batch_mixed), ("all_neg", batch_neg)):
            model.zero_grad(set_to_none=True)
            rgb = batch["rgb"].to(device)
            aux = batch["aux"].to(device)
            fs_raw = batch["fs_raw"].to(device)
            targets = batch["targets"]

            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=(amp_dtype is not None)):
                out = model(rgb, aux=aux, fs_raw=fs_raw, targets=targets)
                losses = criterion(out, targets)
                loss = losses["total_loss"]

            assert torch.isfinite(loss), f"Non-finite loss for {rel_cfg} ({tag}): {losses}"
            loss.backward()

            for mod_name, mod in (
                ("visual_backbone", model.visual_backbone),
                ("aux_encoder", model.aux_encoder),
                ("decoder", model.decoder),
            ):
                grad_sum = sum(p.grad.abs().sum().item() for p in mod.parameters() if p.grad is not None)
                assert grad_sum > 0, f"Zero grad in {mod_name} for {rel_cfg} ({tag})"

        del model, criterion
        if device.type == "cuda":
            torch.cuda.empty_cache()
        print(f"[Check 2] PASS {rel_cfg:32s} ({time.time() - t0:.2f}s)")


def test_cli_end_to_end(data_root: Path, out_dir: Path) -> None:
    py = sys.executable
    train_cmd = [
        py,
        str(PROJECT_ROOT / "tools" / "train.py"),
        "--config",
        str(PROJECT_ROOT / "configs" / "lsl_detr_tiny.yaml"),
        "--override",
        f"data.root={data_root}",
        f"output_dir={out_dir}",
        "experiment_name=smoke_tiny",
        "model.pretrained=false",
        "train.epochs=1",
        "train.batch_size=2",
        "train.warmup_epochs=1",
        "data.num_workers=0",
        "eval.batch_size=2",
        "--seeds",
        "42",
    ]
    subprocess.run(train_cmd, check=True)

    run_dir = out_dir / "smoke_tiny" / "seed_42"
    ckpt = run_dir / "best.pth"
    assert ckpt.exists(), "best.pth was not created"
    assert (run_dir / "metrics_history.csv").exists(), "metrics_history.csv missing"
    assert (run_dir / "test_metrics.json").exists(), "test_metrics.json missing"
    assert (run_dir / "test_per_image.csv").exists(), "test_per_image.csv missing"

    eval_json = run_dir / "eval_test.json"
    eval_cmd = [
        py,
        str(PROJECT_ROOT / "tools" / "eval.py"),
        "--config",
        str(PROJECT_ROOT / "configs" / "lsl_detr_tiny.yaml"),
        "--override",
        f"data.root={data_root}",
        "model.pretrained=false",
        "data.num_workers=0",
        "eval.batch_size=2",
        "--checkpoint",
        str(ckpt),
        "--split",
        "test",
        "--out-json",
        str(eval_json),
    ]
    subprocess.run(eval_cmd, check=True)
    assert eval_json.exists(), "eval_test.json missing"
    print("[Check 3] PASS end-to-end train.py + eval.py on synthetic dataset")


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Running LSL-DETR smoke tests on device={device}")
    tmp_dir = Path(tempfile.mkdtemp(prefix="lsl_detr_smoke_"))
    try:
        data_root = tmp_dir / "data"
        out_dir = tmp_dir / "runs"
        _create_synthetic_dataset(data_root)
        test_light_fs_budget()
        test_main_models_forward_backward(device, data_root)
        test_cli_end_to_end(data_root, out_dir)
        print("ALL SMOKE TESTS PASSED SUCCESSFULLY.")
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


if __name__ == "__main__":
    main()
