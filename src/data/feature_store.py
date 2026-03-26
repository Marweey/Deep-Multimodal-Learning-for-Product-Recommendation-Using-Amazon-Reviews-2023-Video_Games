from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

from src.utils.io import load_json


class FeatureStore:
    @staticmethod
    def _resolve_dir(project_root: Path, path_like: str | Path) -> Path:
        path = Path(path_like)
        if path.is_absolute():
            return path
        return project_root / path

    def __init__(self, cfg: dict[str, Any]) -> None:
        project_root = Path(__file__).resolve().parents[2]
        data_cfg = cfg['data']
        feat_cfg = cfg.get('features', {})
        model_cfg = cfg.get('model', {})
        processed_dir = self._resolve_dir(project_root, data_cfg['processed_dir'])
        features_dir = self._resolve_dir(project_root, data_cfg['features_dir'])

        item2id = load_json(processed_dir / 'item2id.json')
        self.num_items = int(max(item2id.values())) if item2id else 0
        self.text_dim = int(feat_cfg.get('text_output_dim', 384))
        self.image_dim = int(feat_cfg.get('image_output_dim', 512))
        self.allow_zero_image = bool(feat_cfg.get('allow_zero_image_feature', True))
        require_text = bool(model_cfg.get('use_text', False))
        require_image = bool(model_cfg.get('use_image', False))

        self.text_emb = self._load_or_init_embedding(
            path=features_dir / 'text' / 'item_text_emb.npy',
            dim=self.text_dim,
            allow_missing=not require_text,
            missing_note='text features missing; please run scripts/02_encode_text.py first',
        )
        self.text_dim = int(self.text_emb.shape[1]) if self.text_emb.ndim == 2 else self.text_dim

        self.image_emb = self._load_or_init_embedding(
            path=features_dir / 'image' / 'item_image_emb.npy',
            dim=self.image_dim,
            allow_missing=(not require_image) or self.allow_zero_image,
            missing_note='image features missing; please run scripts/03_encode_image.py or keep allow_zero_image_feature=true',
        )
        self.image_dim = int(self.image_emb.shape[1]) if self.image_emb.ndim == 2 else self.image_dim

        self.text_mask = self._load_or_init_mask(features_dir / 'text' / 'item_text_mask.npy')
        self.image_mask = self._load_or_init_mask(features_dir / 'image' / 'item_image_mask.npy')

        self.gate_features = self._build_gate_features(processed_dir)
        self.neighbors = self._load_or_init_int_matrix(
            features_dir / 'graph' / 'item_neighbors.npy',
            width=int(feat_cfg.get('graph_topk', 20)),
        )
        self.neighbor_weights = self._load_or_init_float_matrix(
            features_dir / 'graph' / 'item_neighbor_weights.npy',
            width=int(feat_cfg.get('graph_topk', 20)),
        )

    def _load_or_init_embedding(self, path: Path, dim: int, allow_missing: bool, missing_note: str) -> np.ndarray:
        if path.exists():
            arr = np.load(path)
            if arr.shape[0] < self.num_items + 1:
                pad = np.zeros((self.num_items + 1 - arr.shape[0], arr.shape[1]), dtype=np.float32)
                arr = np.concatenate([arr, pad], axis=0)
            return arr.astype(np.float32, copy=False)
        if not allow_missing:
            raise FileNotFoundError(f'{missing_note}: {path}')
        return np.zeros((self.num_items + 1, dim), dtype=np.float32)

    def _load_or_init_mask(self, path: Path) -> np.ndarray:
        if path.exists():
            arr = np.load(path)
            if arr.shape[0] < self.num_items + 1:
                pad = np.zeros((self.num_items + 1 - arr.shape[0],), dtype=np.int64)
                arr = np.concatenate([arr, pad], axis=0)
            return arr.astype(np.int64, copy=False)
        return np.zeros((self.num_items + 1,), dtype=np.int64)

    def _load_or_init_int_matrix(self, path: Path, width: int) -> np.ndarray:
        if path.exists():
            arr = np.load(path)
            if arr.shape[0] < self.num_items + 1:
                pad = np.zeros((self.num_items + 1 - arr.shape[0], arr.shape[1]), dtype=np.int64)
                arr = np.concatenate([arr, pad], axis=0)
            return arr.astype(np.int64, copy=False)
        return np.zeros((self.num_items + 1, width), dtype=np.int64)

    def _load_or_init_float_matrix(self, path: Path, width: int) -> np.ndarray:
        if path.exists():
            arr = np.load(path)
            if arr.shape[0] < self.num_items + 1:
                pad = np.zeros((self.num_items + 1 - arr.shape[0], arr.shape[1]), dtype=np.float32)
                arr = np.concatenate([arr, pad], axis=0)
            return arr.astype(np.float32, copy=False)
        return np.zeros((self.num_items + 1, width), dtype=np.float32)

    def _build_gate_features(self, processed_dir: Path) -> np.ndarray:
        gate = np.zeros((self.num_items + 1, 4), dtype=np.float32)

        freq = np.zeros((self.num_items + 1,), dtype=np.float32)
        text_len = np.zeros((self.num_items + 1,), dtype=np.float32)
        has_text = self.text_mask.astype(np.float32, copy=False)
        has_image = self.image_mask.astype(np.float32, copy=False)

        item_pop_path = processed_dir / 'item_popularity.csv'
        if item_pop_path.exists():
            item_pop = pd.read_csv(item_pop_path)
            for _, row in item_pop.iterrows():
                item_id = int(row['item_id'])
                if 0 < item_id <= self.num_items:
                    freq[item_id] = float(row['train_freq'])

        modality_path = processed_dir / 'item_modality_flags.csv'
        if modality_path.exists():
            modality = pd.read_csv(modality_path)
            for _, row in modality.iterrows():
                item_id = int(row['item_id'])
                if 0 < item_id <= self.num_items:
                    has_text[item_id] = max(float(row.get('has_text', 0.0)), float(has_text[item_id]))
                    has_image[item_id] = max(float(row.get('has_image', 0.0)), float(has_image[item_id]))
                    text_len[item_id] = float(row.get('text_length', 0.0))

        # Treat actual encoded feature masks as the final authority.
        has_text = np.maximum(has_text, self.text_mask.astype(np.float32, copy=False))
        has_image = np.maximum(has_image, self.image_mask.astype(np.float32, copy=False))

        log_freq = np.log1p(freq)
        if log_freq.max() > 0:
            log_freq = log_freq / log_freq.max()
        if text_len.max() > 0:
            text_len = text_len / text_len.max()

        gate[:, 0] = log_freq
        gate[:, 1] = has_text
        gate[:, 2] = has_image
        gate[:, 3] = text_len
        return gate

    def _take(self, source: np.ndarray, item_ids: torch.Tensor) -> torch.Tensor:
        ids = item_ids.detach().cpu().numpy().astype(np.int64, copy=False)
        out = source[ids]
        return torch.from_numpy(np.ascontiguousarray(out))

    def get_item_features(self, item_ids: torch.Tensor, device: torch.device) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        text = self._take(self.text_emb, item_ids).to(device=device, dtype=torch.float32)
        image = self._take(self.image_emb, item_ids).to(device=device, dtype=torch.float32)
        gate = self._take(self.gate_features, item_ids).to(device=device, dtype=torch.float32)
        return text, image, gate

    def get_graph_neighbors(self, item_ids: torch.Tensor, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
        neighbors = self._take(self.neighbors, item_ids).to(device=device, dtype=torch.long)
        weights = self._take(self.neighbor_weights, item_ids).to(device=device, dtype=torch.float32)
        return neighbors, weights
