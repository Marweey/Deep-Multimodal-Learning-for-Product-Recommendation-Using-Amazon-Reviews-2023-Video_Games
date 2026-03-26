from __future__ import annotations

import torch
import torch.nn as nn


def gather_last_valid(hidden_states: torch.Tensor, seq_len: torch.Tensor) -> torch.Tensor:
    """
    hidden_states: [B, T, D]
    seq_len: [B]

    该版本假设数据集使用右填充。
    所以最后一个有效位置应为 seq_len - 1。
    """
    batch_idx = torch.arange(hidden_states.size(0), device=hidden_states.device)
    pos = (seq_len - 1).clamp(min=0)
    return hidden_states[batch_idx, pos]
