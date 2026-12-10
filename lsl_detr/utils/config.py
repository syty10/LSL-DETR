"""Recursive YAML configuration loader with CLI override support."""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from typing import Any, Dict, Iterable, Optional

import yaml


def _deep_merge(base: Dict[str, Any], override: Dict[str, Any]) -> Dict[str, Any]:
    """Recursively merge override dictionary into base dictionary."""
    result = deepcopy(base)
    for key, val in override.items():
        if isinstance(val, dict) and isinstance(result.get(key), dict):
            result[key] = _deep_merge(result[key], val)
        else:
            result[key] = deepcopy(val)
    return result


def _load_yaml_recursive(path: Path) -> Dict[str, Any]:
    """Load a YAML file and resolve optional `_base_` inheritance."""
    with open(path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}

    base_ref = cfg.pop("_base_", None)
    if base_ref is None:
        return cfg

    base_refs = [base_ref] if isinstance(base_ref, (str, Path)) else list(base_ref)
    merged: Dict[str, Any] = {}
    for ref in base_refs:
        ref_path = Path(ref)
        if not ref_path.is_absolute():
            ref_path = (path.parent / ref_path).resolve()
        merged = _deep_merge(merged, _load_yaml_recursive(ref_path))
    return _deep_merge(merged, cfg)


def _parse_override_value(raw: str) -> Any:
    """Parse a scalar or YAML literal from CLI `--override key=val`."""
    try:
        return yaml.safe_load(raw)
    except Exception:
        return raw


def apply_overrides(cfg: Dict[str, Any], overrides: Optional[Iterable[str]]) -> Dict[str, Any]:
    """Apply dotted `a.b.c=val` overrides to a nested config dict."""
    if not overrides:
        return cfg
    out = deepcopy(cfg)
    for item in overrides:
        if "=" not in item:
            raise ValueError(f"Invalid override '{item}'; expected key=value")
        key_path, raw_val = item.split("=", 1)
        keys = key_path.strip().split(".")
        cur = out
        for k in keys[:-1]:
            if k not in cur or not isinstance(cur[k], dict):
                cur[k] = {}
            cur = cur[k]
        cur[keys[-1]] = _parse_override_value(raw_val.strip())
    return out


PROJECT_ROOT = Path(__file__).resolve().parents[2]


def _resolve_rel_path(val: Any) -> Any:
    """Resolve a non-empty relative path string against PROJECT_ROOT."""
    if not isinstance(val, str) or not val.strip():
        return val
    p = Path(val)
    if p.is_absolute():
        return val
    return str((PROJECT_ROOT / p).resolve())


def _resolve_project_paths(cfg: Dict[str, Any]) -> Dict[str, Any]:
    """Ensure relative paths in config resolve consistently against PROJECT_ROOT."""
    if "output_dir" in cfg:
        cfg["output_dir"] = _resolve_rel_path(cfg["output_dir"])
    data_cfg = cfg.get("data")
    if isinstance(data_cfg, dict) and "root" in data_cfg:
        data_cfg["root"] = _resolve_rel_path(data_cfg["root"])
    model_cfg = cfg.get("model")
    if isinstance(model_cfg, dict) and "pretrained_path" in model_cfg:
        model_cfg["pretrained_path"] = _resolve_rel_path(model_cfg["pretrained_path"])
    return cfg


def load_config(path: str | Path, overrides: Optional[Iterable[str]] = None) -> Dict[str, Any]:
    """Load config YAML with `_base_` merging, CLI overrides, and relative path resolution."""
    cfg = _load_yaml_recursive(Path(path).resolve())
    cfg = apply_overrides(cfg, overrides)
    return _resolve_project_paths(cfg)


def save_config(cfg: Dict[str, Any], path: str | Path) -> None:
    """Persist resolved configuration to YAML."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f, sort_keys=False, allow_unicode=True)
