from __future__ import annotations

import torch
import torch.nn as nn


class PopularityGate(nn.Module):
    def __init__(self, hidden_dim: int = 32, in_dim: int = 4) -> None:
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 3),
        )

    def forward(self, gate_features: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        logits = self.mlp(gate_features)
        weights = torch.softmax(logits, dim=-1)
        alpha = weights[..., 0:1]
        beta = weights[..., 1:2]
        gamma = weights[..., 2:3]
        return alpha, beta, gamma


class ItemEncoder(nn.Module):
    def __init__(
        self,
        num_items: int,
        d_model: int,
        text_dim: int,
        image_dim: int,
        use_text: bool = True,
        use_image: bool = True,
        use_gate: bool = True,
    ) -> None:
        super().__init__()
        self.id_emb = nn.Embedding(num_items, d_model, padding_idx=0)
        self.text_proj = nn.Linear(text_dim, d_model)
        self.image_proj = nn.Linear(image_dim, d_model)
        self.use_text = use_text
        self.use_image = use_image
        self.use_gate = use_gate
        self.gate = PopularityGate()
        self.layer_norm = nn.LayerNorm(d_model)

    def forward(
        self,
        item_ids: torch.Tensor,
        text_emb: torch.Tensor,
        image_emb: torch.Tensor,
        gate_features: torch.Tensor,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        e = self.id_emb(item_ids)
        t = self.text_proj(text_emb)
        v = self.image_proj(image_emb)

        # gate_features[..., 1] = has_text, gate_features[..., 2] = has_image.
        has_text = gate_features[..., 1:2] if gate_features.size(-1) >= 2 else torch.ones_like(e[..., :1])
        has_image = gate_features[..., 2:3] if gate_features.size(-1) >= 3 else torch.ones_like(e[..., :1])
        t = t * has_text
        v = v * has_image

        if not self.use_text:
            t = torch.zeros_like(e)
        if not self.use_image:
            v = torch.zeros_like(e)

        if self.use_gate:
            alpha, beta, gamma = self.gate(gate_features)
        else:
            alpha = torch.ones_like(e[..., :1])
            beta = torch.ones_like(e[..., :1]) if self.use_text else torch.zeros_like(e[..., :1])
            gamma = torch.ones_like(e[..., :1]) if self.use_image else torch.zeros_like(e[..., :1])
            denom = alpha + beta + gamma + 1e-8
            alpha, beta, gamma = alpha / denom, beta / denom, gamma / denom

        z = alpha * e + beta * t + gamma * v
        return self.layer_norm(z), {'alpha': alpha, 'beta': beta, 'gamma': gamma}
