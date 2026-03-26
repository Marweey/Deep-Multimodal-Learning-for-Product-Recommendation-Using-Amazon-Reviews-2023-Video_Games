from __future__ import annotations

import torch
import torch.nn as nn

from src.models.fusion import ItemEncoder
from src.models.gru4rec import GRU4RecEncoder
from src.models.sasrec import SASRecEncoder


class SequentialRecommender(nn.Module):
    def __init__(
        self,
        num_items: int,
        max_seq_len: int,
        d_model: int,
        text_dim: int,
        image_dim: int,
        backbone: str = 'sasrec',
        num_heads: int = 2,
        num_layers: int = 2,
        dropout: float = 0.2,
        num_rating_buckets: int = 6,
        num_time_buckets: int = 7,
        use_text: bool = False,
        use_image: bool = False,
        use_gate: bool = False,
        use_rating: bool = False,
        use_time: bool = False,
    ) -> None:
        super().__init__()
        self.item_encoder = ItemEncoder(
            num_items=num_items + 1,
            d_model=d_model,
            text_dim=text_dim,
            image_dim=image_dim,
            use_text=use_text,
            use_image=use_image,
            use_gate=use_gate,
        )
        self.use_rating = use_rating
        self.use_time = use_time
        self.backbone = backbone
        self.d_model = d_model

        self.rating_emb = nn.Embedding(num_rating_buckets, d_model, padding_idx=0)
        self.time_emb = nn.Embedding(num_time_buckets, d_model, padding_idx=0)

        if backbone == 'gru4rec':
            self.sequence_encoder = GRU4RecEncoder(d_model=d_model, num_layers=num_layers, dropout=dropout)
        elif backbone == 'sasrec':
            self.sequence_encoder = SASRecEncoder(
                max_seq_len=max_seq_len,
                d_model=d_model,
                num_heads=num_heads,
                num_layers=num_layers,
                dropout=dropout,
            )
        else:
            raise ValueError(f'Unsupported backbone: {backbone}')

    def encode_items(
        self,
        item_ids: torch.Tensor,
        text_emb: torch.Tensor,
        image_emb: torch.Tensor,
        gate_features: torch.Tensor,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        return self.item_encoder(item_ids, text_emb, image_emb, gate_features)

    def encode_sequence(
        self,
        prefix_item_ids: torch.Tensor,
        prefix_ratings: torch.Tensor,
        prefix_timegaps: torch.Tensor,
        prefix_text_emb: torch.Tensor,
        prefix_image_emb: torch.Tensor,
        prefix_gate_features: torch.Tensor,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        seq_item_emb, gate_info = self.encode_items(
            prefix_item_ids,
            prefix_text_emb,
            prefix_image_emb,
            prefix_gate_features,
        )
        seq_emb = seq_item_emb
        if self.use_rating:
            seq_emb = seq_emb + self.rating_emb(prefix_ratings)
        if self.use_time:
            seq_emb = seq_emb + self.time_emb(prefix_timegaps)

        padding_mask = prefix_item_ids.eq(0)
        seq_len = (~padding_mask).sum(dim=1)
        if self.backbone == 'sasrec':
            user_emb = self.sequence_encoder(seq_emb, seq_len=seq_len, padding_mask=padding_mask)
        else:
            user_emb = self.sequence_encoder(seq_emb, seq_len=seq_len)
        return user_emb, gate_info

    def score_candidates(
        self,
        user_emb: torch.Tensor,
        candidate_item_ids: torch.Tensor,
        candidate_text_emb: torch.Tensor,
        candidate_image_emb: torch.Tensor,
        candidate_gate_features: torch.Tensor,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        cand_emb, gate_info = self.encode_items(
            candidate_item_ids,
            candidate_text_emb,
            candidate_image_emb,
            candidate_gate_features,
        )
        if cand_emb.dim() == 2:
            scores = user_emb @ cand_emb.t()
        elif cand_emb.dim() == 3:
            scores = (cand_emb * user_emb.unsqueeze(1)).sum(dim=-1)
        else:
            raise ValueError(f'Unexpected candidate embedding shape: {tuple(cand_emb.shape)}')
        return scores, gate_info
