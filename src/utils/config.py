from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from typing import Any, Dict

import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[2]


def load_yaml(path: str | Path) -> Dict[str, Any]:
    path = Path(path)
    with path.open('r', encoding='utf-8') as f:
        data = yaml.safe_load(f)
    return data or {}


def dump_yaml(data: Dict[str, Any], path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', encoding='utf-8') as f:
        yaml.safe_dump(data, f, sort_keys=False, allow_unicode=True)


def deep_update(base: Dict[str, Any], updates: Dict[str, Any]) -> Dict[str, Any]:
    for key, value in updates.items():
        if isinstance(value, dict) and isinstance(base.get(key), dict):
            deep_update(base[key], value)
        else:
            base[key] = deepcopy(value)
    return base


def _resolve_path(path: str | Path, base_dir: Path | None = None) -> Path:
    path = Path(path)
    if path.is_absolute():
        return path
    if base_dir is not None:
        candidate = (base_dir / path).resolve()
        if candidate.exists():
            return candidate
    return (PROJECT_ROOT / path).resolve()


def resolve_experiment_config(
    model_config_path: str | Path,
    data_config_override: str | Path | None = None,
) -> dict[str, Any]:
    """
    Merge `configs/model/*.yaml` with the referenced data config.
    Model config overrides data config on overlapping keys.
    """
    model_config_path = _resolve_path(model_config_path)
    model_cfg = load_yaml(model_config_path)

    exp_cfg = model_cfg.get('experiment', {})
    if data_config_override is not None:
        data_config_path = _resolve_path(data_config_override, base_dir=PROJECT_ROOT)
    else:
        referenced = exp_cfg.get('data_config')
        if not referenced:
            raise KeyError(f'Missing experiment.data_config in {model_config_path}')
        data_config_path = _resolve_path(referenced, base_dir=model_config_path.parent)

    data_cfg = load_yaml(data_config_path)
    merged: dict[str, Any] = deepcopy(data_cfg)
    deep_update(merged, model_cfg)

    merged.setdefault('experiment', {})
    merged['experiment']['model_config_path'] = str(model_config_path)
    merged['experiment']['data_config_path'] = str(data_config_path)
    merged['experiment'].setdefault('model_name', merged.get('model', {}).get('model_name', 'unknown'))
    merged.setdefault('output', {})
    merged['output'].setdefault('run_prefix', merged['experiment']['model_name'])
    return merged
