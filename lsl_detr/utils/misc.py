"""Miscellaneous numerical, seeding, and tensor helpers."""

import random
from typing import Any, Dict

import numpy as np
import torch
from torch import Tensor


def seed_everything(seed: int) -> None:
    """Seed Python, NumPy, and PyTorch RNGs deterministically where possible."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def inverse_sigmoid(x: Tensor, eps: float = 1e-5) -> Tensor:
    """Numerically safe logit transform for reference box refinement."""
    x = x.clamp(min=eps, max=1.0 - eps)
    return torch.log(x / (1.0 - x))


def set_nested_dict(d: Dict[str, Any], key_path: str, value: Any) -> None:
    """Set a dotted path value inside a nested dictionary."""
    parts = key_path.split(".")
    cur = d
    for p in parts[:-1]:
        if p not in cur or not isinstance(cur[p], dict):
            cur[p] = {}
        cur = cur[p]
    cur[parts[-1]] = value
