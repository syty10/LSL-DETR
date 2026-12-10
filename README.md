# LSL-DETR

**Stability-Prior-Assisted Landslide Instance Segmentation via Cross-Scale Fusion and Physics-Guided Query Reasoning**

LSL-DETR 是一个面向滑坡实例分割的双流多模态 PyTorch 模型，融合高分辨率光学影像（RGB）与物理稳定系数先验（Factor of Safety, FS）。

## 核心架构

1. **视觉主干网络 (`DINOv3ConvNeXtBackbone`)**：基于 `timm` 的 `convnext_tiny.dinov3_lvd1689m`（默认）或 `convnext_small.dinov3_lvd1689m`（可选），输出 `1/4, 1/8, 1/16, 1/32` 四尺度特征并投影至 `d=256`。
2. **轻量级物理先验分支 (`LightFSEncoder`)**：小于 `1.5M` 参数的深度可分离残差网络，提取与视觉分支对齐的四尺度 FS 特征。
3. **跨尺度多模态特征融合**：
   - `1/4` (`GatedLateralFusion`)：轻量空间门控，保留清晰光学边界。
   - `1/8, 1/16` (`ACFM`)：结合多分支 2D DCT 频域注意力 (`EMFA`) 与坐标关联空间门控 (`SCSG`)。
   - `1/32` (`GCEM`)：视觉特征作 Query、物理特征作 Key/Value 的全局交叉注意力。
4. **像素解码器与稳定性响应头 (`LightweightFPNPixelDecoder` & `StabilityResponseHead`)**：自顶向下 FPN 生成 `1/4` `mask_features`，并结合极限平衡阈值先验（`FS_crit = 1.0`）输出稳定性响应图 `S_stab`。
5. **物理引导查询推理 (`PPQSMaskedDETRDecoder`)**：`PPQS` 物理先验查询选择 + 3 层稳定性空间偏置 Masked-Attention 解码器 + 训练期对比去噪 (`CDN`)。

## 目录结构

```text
pub_code/
├── configs/
│   ├── base.yaml              # 默认超参数与训练/评估配置
│   ├── lsl_detr_tiny.yaml     # LSL-DETR-Tiny 主模型配置（默认）
│   └── lsl_detr_small.yaml    # LSL-DETR-Small 主模型配置
├── lsl_detr/
│   ├── data/                  # 多模态数据集与同步增强
│   ├── evaluation/            # COCO bbox/segm AP 与 P/R/F1 评测
│   ├── losses/                # HungarianMatcher 与 SetCriterion
│   ├── models/                # Backbone、Light-FS、ACFM/GCEM、FPN、PPQS-Decoder
│   └── utils/                 # 框变换、位置编码、YAML 配置与随机种子工具
├── tools/
│   ├── train.py               # 训练脚本（支持多种子、AMP bf16、早停、测试评估）
│   └── eval.py                # 检查点评估脚本
├── tests/
│   └── smoke_test.py          # 基于合成数据的端到端冒烟自检
├── requirements.txt
├── LICENSE
└── README.md
```

## 环境安装

建议使用 Python >= 3.10 与支持 CUDA 的 PyTorch（>= 2.1.0）：

```bash
pip install -r requirements.txt
```

## 数据集格式说明

请将数据集按以下目录结构放置于 `data/`（或通过 `--override data.root=...` 指定自定义路径）：

```text
data/
├── images/
│   ├── train/*.png    # uint8, 3 通道 RGB 图像
│   ├── val/*.png
│   └── test/*.png
├── fs/
│   ├── train/*.png    # uint16 单通道 16-bit PNG（与 images 同名同尺寸）
│   ├── val/*.png
│   └── test/*.png
└── labels/
    ├── train/*.txt    # YOLO 实例分割多边形标注（归一化坐标）
    ├── val/*.txt
    └── test/*.txt
```

### 16-bit FS 编码与统计量规范

- **编码方式**：原始物理安全系数 $FS \in [0, 10]$ 线性映射至 $[0, 255]$（`raw = FS * 25.5`），再乘以 `256.0` 保存为无损 `uint16` PNG。
- **读取还原**：DataLoader 读取 `uint16` PNG 后自动除以 `256.0` 还原到 `[0, 255]` 尺度；模型内部 `StabilityResponseHead` 再除以 `25.5` 还原物理 `FS` 值以计算 `FS_crit = 1.0` 先验。
- **自定义标准化参数**：默认使用内置训练集统计量（`DEFAULT_FS_MEAN = 84.654798`, `DEFAULT_FS_STD = 69.815087`）。若使用新数据集，可在命令行覆盖 `data.fs_mean` 与 `data.fs_std`：

```bash
python tools/train.py --config configs/lsl_detr_tiny.yaml --override data.fs_mean=80.0 data.fs_std=65.0
```

## 预训练权重

- 默认配置 `model.pretrained: true`、`model.pretrained_path: null`，将自动通过 `timm` 在线下载对应的 `DINOv3-ConvNeXt` 预训练权重。
- 若处于离线环境，可预先下载 `.safetensors` 或 `.pth` 权重文件并通过 `--override` 指定路径：

```bash
python tools/train.py --config configs/lsl_detr_tiny.yaml --override model.pretrained_path=weights/convnext_tiny_dinov3.safetensors
```

## 快速开始

### 1. 冒烟自检（无需本地数据集与预训练权重）

```bash
python tests/smoke_test.py
```

该脚本会在临时目录自动构造合成 RGB + 16-bit FS + YOLO 多边形数据集，依次验证 `LightFSEncoder` 参数预算、Tiny/Small 前向反向传播以及 `train.py` + `eval.py` 端到端流程。

### 2. 训练模型

```bash
# 训练 LSL-DETR-Tiny（单种子 42）
python tools/train.py --config configs/lsl_detr_tiny.yaml

# 训练 LSL-DETR-Tiny（多种子并自动输出 multi_seed_summary.json）
python tools/train.py --config configs/lsl_detr_tiny.yaml --seeds 42 43 44

# 训练 LSL-DETR-Small
python tools/train.py --config configs/lsl_detr_small.yaml --seeds 42 43 44

# 自定义数据目录或训练超参数示例
python tools/train.py --config configs/lsl_detr_tiny.yaml --override data.root=/path/to/data train.epochs=50 train.batch_size=8
```

### 3. 评估模型

```bash
python tools/eval.py --config configs/lsl_detr_tiny.yaml --checkpoint runs/lsl_detr_tiny/seed_42/best.pth --split test --out-json runs/lsl_detr_tiny/seed_42/eval_test.json
```

## Citation

如果本代码对您的研究有所帮助，欢迎引用我们的工作：

```bibtex
@article{lsldetr2026,
  title={LSL-DETR: Stability-Prior-Assisted Landslide Instance Segmentation via Cross-Scale Fusion and Physics-Guided Query Reasoning},
  author={Authors},
  journal={IEEE Transactions on Geoscience and Remote Sensing},
  year={2026}
}
```

## License

本项目采用 [MIT License](LICENSE) 开源。
