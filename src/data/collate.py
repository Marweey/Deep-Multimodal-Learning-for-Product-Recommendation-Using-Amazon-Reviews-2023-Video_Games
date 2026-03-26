from __future__ import annotations

import torch


def sequence_collate_fn(batch: list[dict[str, torch.Tensor]]) -> dict[str, torch.Tensor]:
    out: dict[str, list[torch.Tensor]] = {}
    for sample in batch:
        for key, value in sample.items():
            out.setdefault(key, []).append(value)
    return {k: torch.stack(v, dim=0) for k, v in out.items()}
