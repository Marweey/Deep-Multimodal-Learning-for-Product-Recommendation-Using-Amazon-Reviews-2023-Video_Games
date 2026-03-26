from __future__ import annotations

from pathlib import Path
from typing import Any

from src.train.trainer import run_experiment


def run_pamsrec(
    model_config_path: str | Path,
    data_config_override: str | Path | None = None,
    device: str | None = None,
) -> dict[str, Any]:
    return run_experiment(
        model_config_path=model_config_path,
        data_config_override=data_config_override,
        device_override=device,
    )
