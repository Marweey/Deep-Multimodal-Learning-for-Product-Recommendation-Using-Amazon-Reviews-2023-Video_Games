from __future__ import annotations

import torch
import torch.nn as nn

from src.models.fusion import ItemEncoder
from src.models.sasrec import SASRecEncoder


class PAMSRecModel(nn.Module):
    def __init__(
        self,
        num_items: int,
        max_seq_len: int,
        d_model: int,
        text_dim: int,
        image_dim: int,
        num_heads: int = 2,
        num_layers: int = 2,
        dropout: float = 0.2,
        num_rating_buckets: int = 6,
        num_time_buckets: int = 7,
        use_text: bool = True,
        use_image: bool = True,
        use_gate: bool = True,
    ) -> None:
        super().__init__()
        self.item_encoder = ItemEncoder(
            num_items=num_items,
            d_model=d_model,
            text_dim=text_dim,
            image_dim=image_dim,
            use_text=use_text,
            use_image=use_image,
            use_gate=use_gate,
        )
        self.rating_emb = nn.Embedding(num_rating_buckets, d_model, padding_idx=0)
        self.time_emb = nn.Embedding(num_time_buckets, d_model, padding_idx=0)
        self.sequence_encoder = SASRecEncoder(
            max_seq_len=max_seq_len,
            d_model=d_model,
            num_heads=num_heads,
            num_layers=num_layers,
            dropout=dropout,
        )

    def forward(
        self,
        prefix_item_ids: torch.Tensor,
        prefix_ratings: torch.Tensor,
        prefix_timegaps: torch.Tensor,
        prefix_text_emb: torch.Tensor,
        prefix_image_emb: torch.Tensor,
        prefix_gate_features: torch.Tensor,
        candidate_item_ids: torch.Tensor,
        candidate_text_emb: torch.Tensor,
        candidate_image_emb: torch.Tensor,
        candidate_gate_features: torch.Tensor,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        seq_item_emb, gate_info = self.item_encoder(
            prefix_item_ids,
            prefix_text_emb,
            prefix_image_emb,
            prefix_gate_features,
        )
        seq_emb = seq_item_emb + self.rating_emb(prefix_ratings) + self.time_emb(prefix_timegaps)
        padding_mask = prefix_item_ids.eq(0)
        seq_len = (~padding_mask).sum(dim=1)
        user_emb = self.sequence_encoder(seq_emb, seq_len=seq_len, padding_mask=padding_mask)

        cand_emb, _ = self.item_encoder(
            candidate_item_ids,
            candidate_text_emb,
            candidate_image_emb,
            candidate_gate_features,
        )
        scores = (cand_emb * user_emb.unsqueeze(1)).sum(dim=-1)
        return scores, gate_info
