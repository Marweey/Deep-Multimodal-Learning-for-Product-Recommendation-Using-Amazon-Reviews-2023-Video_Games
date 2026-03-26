from __future__ import annotations

import torch
import torch.nn.functional as F


def sampled_softmax_loss(scores: torch.Tensor) -> torch.Tensor:
    """
    scores: [B, 1 + K]
    positive item 默认在第 0 列
    """
    target = torch.zeros(scores.size(0), dtype=torch.long, device=scores.device)
    return F.cross_entropy(scores, target)


def graph_smoothness_loss(item_emb: torch.Tensor, neighbor_emb: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
    """
    item_emb: [B, D]
    neighbor_emb: [B, K, D]
    weights: [B, K]
    """
    diff = item_emb.unsqueeze(1) - neighbor_emb
    sq = (diff ** 2).sum(dim=-1)
    weighted = sq * weights
    denom = weights.sum().clamp_min(1e-8)
    return weighted.sum() / denom
