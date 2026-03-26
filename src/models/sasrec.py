from __future__ import annotations

import torch
import torch.nn as nn

from src.models.layers import gather_last_valid


class SASRecEncoder(nn.Module):
    def __init__(self, max_seq_len: int, d_model: int, num_heads: int = 2, num_layers: int = 2, dropout: float = 0.2) -> None:
        super().__init__()
        self.pos_emb = nn.Embedding(max_seq_len, d_model)
        layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=num_heads,
            dim_feedforward=d_model * 4,
            dropout=dropout,
            batch_first=True,
            activation='gelu',
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=num_layers)
        self.dropout = nn.Dropout(dropout)
        self.layer_norm = nn.LayerNorm(d_model)
        self.max_seq_len = max_seq_len

    def _causal_mask(self, seq_len: int, device: torch.device) -> torch.Tensor:
        return torch.triu(torch.ones(seq_len, seq_len, device=device, dtype=torch.bool), diagonal=1)

    def forward(self, seq_emb: torch.Tensor, seq_len: torch.Tensor, padding_mask: torch.Tensor | None = None) -> torch.Tensor:
        bsz, seqlen, dim = seq_emb.shape
        pos_ids = torch.arange(seqlen, device=seq_emb.device).unsqueeze(0).expand(bsz, -1)
        x = seq_emb + self.pos_emb(pos_ids)
        x = self.layer_norm(self.dropout(x))
        causal_mask = self._causal_mask(seqlen, seq_emb.device)
        hidden = self.encoder(x, mask=causal_mask, src_key_padding_mask=padding_mask)
        return gather_last_valid(hidden, seq_len)
