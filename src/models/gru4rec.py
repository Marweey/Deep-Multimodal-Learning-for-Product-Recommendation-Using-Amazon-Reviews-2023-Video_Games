from __future__ import annotations

import torch
import torch.nn as nn

from src.models.layers import gather_last_valid


class GRU4RecEncoder(nn.Module):
    def __init__(self, d_model: int, num_layers: int = 1, dropout: float = 0.2) -> None:
        super().__init__()
        self.gru = nn.GRU(
            input_size=d_model,
            hidden_size=d_model,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )

    def forward(self, seq_emb: torch.Tensor, seq_len: torch.Tensor) -> torch.Tensor:
        output, _ = self.gru(seq_emb)
        return gather_last_valid(output, seq_len)
