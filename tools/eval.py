"""Evaluation CLI for LSL-DETR checkpoints on train/val/test splits."""

import argparse
import csv
import json
from pathlib import Path
import sys
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from lsl_detr.data import build_dataloader
from lsl_detr.evaluation import evaluate_model, profile_model
from lsl_detr.models import build_model
from lsl_detr.utils import load_config


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate LSL-DETR checkpoint.")
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--split", default="test", choices=["train", "val", "test"])
    parser.add_argument("--override", nargs="*", default=[])
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--out-json", type=str, default=None)
    parser.add_argument("--out-per-image-csv", type=str, default=None)
    args = parser.parse_args()

    cfg = load_config(args.config, args.override)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else None

    _, loader = build_dataloader(
        cfg,
        split=args.split,
        is_train=False,
        max_samples=args.max_samples,
    )

    model = build_model(cfg).to(device)
    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
    state = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt
    model.load_state_dict(state, strict=True)

    metrics = evaluate_model(
        model,
        loader,
        device=device,
        amp_dtype=amp_dtype,
        score_thr=float(cfg["eval"].get("score_thr", 0.01)),
        f1_conf_thr=float(cfg["eval"].get("f1_conf_thr", 0.25)),
        return_per_image=bool(args.out_per_image_csv),
        box_from_mask=bool(cfg["eval"].get("box_from_mask", True)),
        mask_denoise_min_area=int(cfg["eval"].get("mask_denoise_min_area", 64)),
        mask_denoise_min_ratio=float(cfg["eval"].get("mask_denoise_min_ratio", 0.05)),
    )
    per_image = metrics.pop("per_image", None)
    metrics["profile"] = profile_model(
        model,
        img_size=int(cfg["data"].get("img_size", 640)),
        device=device,
    )

    print(json.dumps(metrics, indent=2))
    if args.out_json:
        out_p = Path(args.out_json)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    if args.out_per_image_csv and per_image:
        csv_p = Path(args.out_per_image_csv)
        csv_p.parent.mkdir(parents=True, exist_ok=True)
        with open(csv_p, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(per_image[0].keys()))
            writer.writeheader()
            writer.writerows(per_image)


if __name__ == "__main__":
    main()
