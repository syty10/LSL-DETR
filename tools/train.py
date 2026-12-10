"""Training CLI for LSL-DETR supporting multi-seed runs, bf16 AMP, differential LR, and test evaluation."""

import argparse
import csv
import json
import math
from pathlib import Path
import sys
import time
from typing import Any, Dict, Optional

import numpy as np
import torch
from torch.optim import AdamW
from torch.optim.lr_scheduler import LambdaLR

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from lsl_detr.data import build_dataloader
from lsl_detr.evaluation import evaluate_model, profile_model
from lsl_detr.losses import build_criterion
from lsl_detr.models import build_model
from lsl_detr.utils import load_config, save_config, seed_everything


def _build_optimizer(model: torch.nn.Module, cfg: Dict[str, Any]) -> AdamW:
    tcfg = cfg["train"]
    base_lr = float(tcfg["lr"])
    bb_scale = float(tcfg.get("backbone_lr_scale", 0.1))
    wd = float(tcfg.get("weight_decay", 1e-4))

    bb_decay, bb_no_decay = [], []
    other_decay, other_no_decay = [], []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        is_pretrained_bb = ".backbone." in name
        no_wd = (param.ndim <= 1) or name.endswith(".bias") or ("norm" in name.lower())

        if is_pretrained_bb:
            (bb_no_decay if no_wd else bb_decay).append(param)
        else:
            (other_no_decay if no_wd else other_decay).append(param)

    param_groups = []
    if bb_decay:
        param_groups.append({"params": bb_decay, "lr": base_lr * bb_scale, "weight_decay": wd})
    if bb_no_decay:
        param_groups.append({"params": bb_no_decay, "lr": base_lr * bb_scale, "weight_decay": 0.0})
    if other_decay:
        param_groups.append({"params": other_decay, "lr": base_lr, "weight_decay": wd})
    if other_no_decay:
        param_groups.append({"params": other_no_decay, "lr": base_lr, "weight_decay": 0.0})
    return AdamW(param_groups)


def _build_scheduler(optimizer: AdamW, total_steps: int, warmup_steps: int, min_lr_ratio: float) -> LambdaLR:
    def lr_lambda(step: int) -> float:
        if warmup_steps > 0 and step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        progress = min(max(progress, 0.0), 1.0)
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return min_lr_ratio + (1.0 - min_lr_ratio) * cosine

    return LambdaLR(optimizer, lr_lambda)


def _resolve_amp_dtype(cfg: Dict[str, Any], device: torch.device) -> Optional[torch.dtype]:
    tcfg = cfg["train"]
    if not tcfg.get("amp", True) or device.type != "cuda":
        return None
    req = str(tcfg.get("amp_dtype", "bf16")).lower()
    if req == "bf16" and torch.cuda.is_bf16_supported():
        return torch.bfloat16
    return torch.float16


def train_single_seed(
    cfg: Dict[str, Any],
    seed: int,
    max_train_samples: Optional[int] = None,
    max_val_samples: Optional[int] = None,
    max_test_samples: Optional[int] = None,
    skip_test: bool = False,
) -> Dict[str, Any]:
    seed_everything(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype = _resolve_amp_dtype(cfg, device)
    use_scaler = amp_dtype == torch.float16

    run_dir = Path(cfg["output_dir"]) / cfg["experiment_name"] / f"seed_{seed}"
    run_dir.mkdir(parents=True, exist_ok=True)
    save_config(cfg, run_dir / "resolved_config.yaml")

    _, train_loader = build_dataloader(cfg, "train", is_train=True, max_samples=max_train_samples, seed=seed)
    _, val_loader = build_dataloader(cfg, "val", is_train=False, max_samples=max_val_samples, seed=seed)
    test_loader = None
    if not skip_test:
        _, test_loader = build_dataloader(cfg, "test", is_train=False, max_samples=max_test_samples, seed=seed)

    model = build_model(cfg).to(device)
    criterion = build_criterion(cfg).to(device)
    optimizer = _build_optimizer(model, cfg)

    epochs = int(cfg["train"]["epochs"])
    total_steps = max(1, epochs * len(train_loader))
    warmup_steps = int(cfg["train"].get("warmup_epochs", 3) * len(train_loader))
    min_lr_ratio = float(cfg["train"].get("min_lr", 1e-6)) / max(float(cfg["train"]["lr"]), 1e-12)
    scheduler = _build_scheduler(optimizer, total_steps, warmup_steps, min_lr_ratio)
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)
    clip_norm = float(cfg["train"].get("clip_grad_norm", 1.0))

    prof = profile_model(
        model,
        img_size=int(cfg["data"].get("img_size", 640)),
        device=device,
    )
    (run_dir / "model_profile.json").write_text(json.dumps(prof, indent=2), encoding="utf-8")
    print(f"[Seed {seed}] Profile: {prof}")

    csv_path = run_dir / "metrics_history.csv"
    csv_fields = [
        "epoch",
        "train_loss",
        "lr",
        "box_AP",
        "box_AP50",
        "box_AP75",
        "mask_AP",
        "mask_AP50",
        "mask_AP75",
        "mask_P",
        "mask_R",
        "mask_F1",
        "test_box_AP",
        "test_box_AP50",
        "test_box_AP75",
        "test_mask_AP",
        "test_mask_AP50",
        "test_mask_AP75",
        "test_mask_P",
        "test_mask_R",
        "test_mask_F1",
        "epoch_sec",
    ]
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        csv.DictWriter(f, fieldnames=csv_fields).writeheader()

    best_mask_ap = -1.0
    best_epoch = 0
    best_test_mask_ap = -1.0
    best_test_epoch = 0
    no_improve_epochs = 0
    stopped_early = False
    epochs_run = 0
    eval_interval = int(cfg["train"].get("eval_interval", 1))
    patience = int(cfg["train"].get("early_stopping_patience", 10) or 0)
    min_delta = float(cfg["train"].get("early_stopping_min_delta", 0.0))

    for epoch in range(1, epochs + 1):
        epochs_run = epoch
        t0 = time.time()
        model.train()
        running_loss = 0.0
        n_batches = 0

        for batch in train_loader:
            rgb = batch["rgb"].to(device, non_blocking=True)
            aux = batch["aux"].to(device, non_blocking=True)
            fs_raw = batch["fs_raw"].to(device, non_blocking=True)
            targets = batch["targets"]

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=(amp_dtype is not None)):
                outputs = model(rgb, aux=aux, fs_raw=fs_raw, targets=targets)
                losses = criterion(outputs, targets)
                loss = losses["total_loss"]

            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite loss at epoch {epoch}: {losses}")

            if use_scaler:
                scaler.scale(loss).backward()
                if clip_norm > 0:
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), clip_norm)
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                if clip_norm > 0:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), clip_norm)
                optimizer.step()

            scheduler.step()
            running_loss += float(loss.detach().cpu())
            n_batches += 1

        avg_loss = running_loss / max(n_batches, 1)
        cur_lr = max(g["lr"] for g in optimizer.param_groups)

        val_metrics: Dict[str, Any] = {}
        ep_test_metrics: Dict[str, Any] = {}
        evaluated = (epoch % eval_interval == 0 or epoch == epochs)
        if evaluated:
            eval_kwargs = dict(
                device=device,
                amp_dtype=amp_dtype,
                score_thr=float(cfg["eval"].get("score_thr", 0.01)),
                f1_conf_thr=float(cfg["eval"].get("f1_conf_thr", 0.25)),
                box_from_mask=bool(cfg["eval"].get("box_from_mask", True)),
                mask_denoise_min_area=int(cfg["eval"].get("mask_denoise_min_area", 64)),
                mask_denoise_min_ratio=float(cfg["eval"].get("mask_denoise_min_ratio", 0.05)),
            )
            val_metrics = evaluate_model(model, val_loader, **eval_kwargs)
            cur_ap = float(val_metrics.get("mask_AP", 0.0))
            improved = (best_epoch == 0) or (cur_ap > best_mask_ap + min_delta)
            if improved:
                best_mask_ap = cur_ap
                best_epoch = epoch
                no_improve_epochs = 0
                torch.save(
                    {"epoch": epoch, "model": model.state_dict(), "val_metrics": val_metrics, "config": cfg},
                    run_dir / "best.pth",
                )
            else:
                no_improve_epochs += 1

            if test_loader is not None:
                ep_test_metrics = evaluate_model(model, test_loader, **eval_kwargs)
                cur_test_ap = float(ep_test_metrics.get("mask_AP", 0.0))
                if (best_test_epoch == 0) or (cur_test_ap > best_test_mask_ap):
                    best_test_mask_ap = cur_test_ap
                    best_test_epoch = epoch
                    torch.save(
                        {
                            "epoch": epoch,
                            "model": model.state_dict(),
                            "val_metrics": val_metrics,
                            "test_metrics": ep_test_metrics,
                            "config": cfg,
                        },
                        run_dir / "best_test.pth",
                    )

        dt = time.time() - t0
        row = {
            "epoch": epoch,
            "train_loss": round(avg_loss, 5),
            "lr": f"{cur_lr:.2e}",
            "box_AP": round(val_metrics.get("box_AP", 0.0), 5),
            "box_AP50": round(val_metrics.get("box_AP50", 0.0), 5),
            "box_AP75": round(val_metrics.get("box_AP75", 0.0), 5),
            "mask_AP": round(val_metrics.get("mask_AP", 0.0), 5),
            "mask_AP50": round(val_metrics.get("mask_AP50", 0.0), 5),
            "mask_AP75": round(val_metrics.get("mask_AP75", 0.0), 5),
            "mask_P": round(val_metrics.get("mask_P", 0.0), 5),
            "mask_R": round(val_metrics.get("mask_R", 0.0), 5),
            "mask_F1": round(val_metrics.get("mask_F1", 0.0), 5),
            "test_box_AP": round(ep_test_metrics.get("box_AP", 0.0), 5),
            "test_box_AP50": round(ep_test_metrics.get("box_AP50", 0.0), 5),
            "test_box_AP75": round(ep_test_metrics.get("box_AP75", 0.0), 5),
            "test_mask_AP": round(ep_test_metrics.get("mask_AP", 0.0), 5),
            "test_mask_AP50": round(ep_test_metrics.get("mask_AP50", 0.0), 5),
            "test_mask_AP75": round(ep_test_metrics.get("mask_AP75", 0.0), 5),
            "test_mask_P": round(ep_test_metrics.get("mask_P", 0.0), 5),
            "test_mask_R": round(ep_test_metrics.get("mask_R", 0.0), 5),
            "test_mask_F1": round(ep_test_metrics.get("mask_F1", 0.0), 5),
            "epoch_sec": round(dt, 2),
        }
        with open(csv_path, "a", newline="", encoding="utf-8") as f:
            csv.DictWriter(f, fieldnames=csv_fields).writerow(row)
        test_log = (
            f" | test_boxAP={row['test_box_AP']:.4f} test_maskAP={row['test_mask_AP']:.4f} "
            f"test_maskF1={row['test_mask_F1']:.4f}"
            if test_loader is not None
            else ""
        )
        print(
            f"[Seed {seed} | Ep {epoch:03d}/{epochs:03d}] loss={avg_loss:.4f} "
            f"val_boxAP={row['box_AP']:.4f} val_maskAP={row['mask_AP']:.4f} val_maskF1={row['mask_F1']:.4f}"
            f"{test_log} no_improve={no_improve_epochs}/{patience if patience > 0 else '-'} ({dt:.1f}s)"
        )

        if patience > 0 and evaluated and no_improve_epochs >= patience:
            stopped_early = True
            print(
                f"[Seed {seed}] Early stopping triggered at epoch {epoch} "
                f"(no improvement for {no_improve_epochs} eval epochs; "
                f"best_epoch={best_epoch}, best_val_mask_AP={best_mask_ap:.4f})"
            )
            break

    result: Dict[str, Any] = {
        "seed": seed,
        "epochs_configured": epochs,
        "epochs_run": epochs_run,
        "best_epoch": best_epoch,
        "best_val_mask_AP": best_mask_ap,
        "best_test_epoch": best_test_epoch,
        "best_test_mask_AP": best_test_mask_ap,
        "stopped_early": stopped_early,
        "early_stopping_patience": patience,
        "profile": prof,
    }

    if test_loader is not None:
        ckpt = torch.load(run_dir / "best.pth", map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model"])
        test_metrics = evaluate_model(
            model,
            test_loader,
            device=device,
            amp_dtype=amp_dtype,
            score_thr=float(cfg["eval"].get("score_thr", 0.01)),
            f1_conf_thr=float(cfg["eval"].get("f1_conf_thr", 0.25)),
            return_per_image=True,
            box_from_mask=bool(cfg["eval"].get("box_from_mask", True)),
            mask_denoise_min_area=int(cfg["eval"].get("mask_denoise_min_area", 64)),
            mask_denoise_min_ratio=float(cfg["eval"].get("mask_denoise_min_ratio", 0.05)),
        )
        per_image = test_metrics.pop("per_image", [])
        (run_dir / "test_metrics.json").write_text(json.dumps(test_metrics, indent=2), encoding="utf-8")
        if per_image:
            with open(run_dir / "test_per_image.csv", "w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=list(per_image[0].keys()))
                writer.writeheader()
                writer.writerows(per_image)
        result["test_metrics"] = test_metrics
        print(
            f"[Seed {seed} TEST] box_AP={test_metrics['box_AP']:.4f} "
            f"mask_AP={test_metrics['mask_AP']:.4f} mask_F1={test_metrics['mask_F1']:.4f}"
        )

    (run_dir / "train_summary.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Train LSL-DETR.")
    parser.add_argument("--config", required=True, help="Path to YAML config file.")
    parser.add_argument("--override", nargs="*", default=[], help="Dotted overrides, e.g. train.epochs=36")
    parser.add_argument("--seeds", nargs="+", type=int, default=None, help="Random seeds (overrides config train.seeds).")
    parser.add_argument("--max-train-samples", type=int, default=None)
    parser.add_argument("--max-val-samples", type=int, default=None)
    parser.add_argument("--max-test-samples", type=int, default=None)
    parser.add_argument("--skip-test", action="store_true")
    args = parser.parse_args()

    cfg = load_config(args.config, args.override)
    seeds = args.seeds if args.seeds is not None else list(cfg["train"].get("seeds", [42]))

    all_results = []
    for s in seeds:
        res = train_single_seed(
            cfg,
            seed=s,
            max_train_samples=args.max_train_samples,
            max_val_samples=args.max_val_samples,
            max_test_samples=args.max_test_samples,
            skip_test=args.skip_test,
        )
        all_results.append(res)

    if len(all_results) > 1 and all("test_metrics" in r for r in all_results):
        keys = [k for k, v in all_results[0]["test_metrics"].items() if isinstance(v, (int, float))]
        summary = {}
        for k in keys:
            vals = np.array([r["test_metrics"][k] for r in all_results], dtype=np.float64)
            summary[k] = {"mean": round(float(vals.mean()), 5), "std": round(float(vals.std(ddof=1)), 5)}
        exp_dir = Path(cfg["output_dir"]) / cfg["experiment_name"]
        (exp_dir / "multi_seed_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(f"Saved multi-seed summary to {exp_dir / 'multi_seed_summary.json'}")


if __name__ == "__main__":
    main()
