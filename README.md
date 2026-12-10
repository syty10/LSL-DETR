# LSL-DETR

**Stability-Prior-Assisted Landslide Instance Segmentation via Cross-Scale Fusion and Physics-Guided Query Reasoning**

LSL-DETR is a dual-stream multimodal PyTorch framework for landslide instance segmentation that fuses high-resolution optical imagery (RGB) with physical Factor-of-Safety (FS) stability priors.

## Architecture Overview

1. **Visual Backbone (`DINOv3ConvNeXtBackbone`)**: `timm` DINOv3-ConvNeXt (`convnext_tiny.dinov3_lvd1689m` by default, `convnext_small.dinov3_lvd1689m` optional) emitting multi-scale features at `1/4, 1/8, 1/16, 1/32` strides projected to `d = 256`.
2. **Lightweight Physical Prior Branch (`LightFSEncoder`)**: A depthwise-separable residual encoder (`< 1.5M` parameters) extracting four-scale FS features aligned with the visual pyramid.
3. **Cross-Scale Multimodal Fusion**:
   - `1/4` (`GatedLateralFusion`): Lightweight spatial gating preserving sharp optical boundaries.
   - `1/8, 1/16` (`ACFM`): Asymmetric Cross-Frequency & Spatial Fusion combining multi-branch 2D DCT frequency recalibration (`EMFA`) and coordinate-correlation spatial gating (`SCSG`).
   - `1/32` (`GCEM`): Global cross-attention with optical features as Query and physical features as Key/Value.
4. **Pixel Decoder & Stability Response Head (`LightweightFPNPixelDecoder` & `StabilityResponseHead`)**: Top-down FPN producing `1/4` `mask_features` alongside a physically anchored stability response map `S_stab` (`FS_crit = 1.0`).
5. **Physics-Guided Query Reasoning (`PPQSMaskedDETRDecoder`)**: Physics-Prior-Guided Query Selection (`PPQS`), a 3-layer stability-biased masked-attention DETR decoder, and training-time Contrastive Denoising (`CDN`).

## Repository Structure

```text
LSL-DETR/
├── configs/
│   ├── base.yaml              # Default model, loss, training, and evaluation settings
│   ├── lsl_detr_tiny.yaml     # LSL-DETR-Tiny config (default)
│   └── lsl_detr_small.yaml    # LSL-DETR-Small config
├── lsl_detr/
│   ├── data/                  # Multimodal dataset loader and synchronized augmentations
│   ├── evaluation/            # COCO bbox/segm AP and P/R/F1 evaluator & profiler
│   ├── losses/                # HungarianMatcher and SetCriterion
│   ├── models/                # Backbone, Light-FS, ACFM/GCEM, FPN, PPQS-Decoder
│   └── utils/                 # Box ops, positional encoding, YAML config, and seeding
├── tools/
│   ├── train.py               # Training CLI (multi-seed, bf16 AMP, early stopping, test eval)
│   └── eval.py                # Checkpoint evaluation CLI
├── tests/
│   └── smoke_test.py          # Self-contained smoke test on synthetic data
├── requirements.txt
├── LICENSE
└── README.md
```

## Installation

Python >= 3.10 and CUDA-enabled PyTorch (>= 2.1.0) are recommended:

```bash
pip install -r requirements.txt
```

## Dataset

The dataset used in this study is publicly available on Zenodo: [https://zenodo.org/records/20781465](https://zenodo.org/records/20781465).

After downloading, organize the dataset under `data/` (or pass a custom path via `--override data.root=...`):

```text
data/
├── images/
│   ├── train/*.png    # uint8, 3-channel RGB images
│   ├── val/*.png
│   └── test/*.png
├── fs/
│   ├── train/*.png    # uint16 single-channel 16-bit PNGs (aligned with images)
│   ├── val/*.png
│   └── test/*.png
└── labels/
    ├── train/*.txt    # YOLO instance segmentation polygons (normalized coordinates)
    ├── val/*.txt
    └── test/*.txt
```

### 16-bit FS Encoding & Normalization

- **Encoding**: Physical Factor of Safety $FS \in [0, 10]$ is linearly mapped to $[0, 255]$ (`raw = FS * 25.5`) and scaled by `256.0` for lossless `uint16` PNG storage.
- **Decoding**: The dataloader divides the `uint16` PNG by `256.0` to restore the `[0, 255]` scale; `StabilityResponseHead` then divides by `25.5` to recover physical `FS` values for the `FS_crit = 1.0` threshold prior.
- **Custom Normalization Stats**: Built-in training-split statistics (`DEFAULT_FS_MEAN = 84.654798`, `DEFAULT_FS_STD = 69.815087`) are used by default. For a new dataset, override `data.fs_mean` and `data.fs_std` via CLI:

```bash
python tools/train.py --config configs/lsl_detr_tiny.yaml --override data.fs_mean=80.0 data.fs_std=65.0
```

## Pretrained Weights

- By default (`model.pretrained: true`, `model.pretrained_path: null`), `timm` automatically downloads the corresponding `DINOv3-ConvNeXt` weights online.
- In offline environments, place a local `.safetensors` or `.pth` checkpoint and pass its path via `--override`:

```bash
python tools/train.py --config configs/lsl_detr_tiny.yaml --override model.pretrained_path=weights/convnext_tiny_dinov3.safetensors
```

## Quick Start

### 1. Smoke Test (No Local Dataset or Pretrained Weights Required)

```bash
python tests/smoke_test.py
```

This script generates a temporary synthetic RGB + 16-bit FS + YOLO polygon dataset and verifies the `LightFSEncoder` parameter budget, Tiny/Small forward-backward passes, and end-to-end `train.py` + `eval.py` execution.

### 2. Training

```bash
# Train LSL-DETR-Tiny (single seed 42)
python tools/train.py --config configs/lsl_detr_tiny.yaml

# Train LSL-DETR-Tiny across multiple seeds (writes multi_seed_summary.json)
python tools/train.py --config configs/lsl_detr_tiny.yaml --seeds 42 43 44

# Train LSL-DETR-Small
python tools/train.py --config configs/lsl_detr_small.yaml --seeds 42 43 44

# Override data root or training hyperparameters
python tools/train.py --config configs/lsl_detr_tiny.yaml --override data.root=/path/to/data train.epochs=50 train.batch_size=8
```

### 3. Evaluation

```bash
python tools/eval.py --config configs/lsl_detr_tiny.yaml --checkpoint runs/lsl_detr_tiny/seed_42/best.pth --split test --out-json runs/lsl_detr_tiny/seed_42/eval_test.json
```

## License

This project is released under the [MIT License](LICENSE).
