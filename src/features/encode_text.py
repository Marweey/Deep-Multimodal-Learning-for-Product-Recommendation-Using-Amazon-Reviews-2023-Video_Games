from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.utils.io import ensure_dir, save_json, load_dataframe


def run_text_encoding(cfg: dict[str, Any]) -> None:
    try:
        from sentence_transformers import SentenceTransformer
    except Exception as exc:  # pragma: no cover
        raise RuntimeError('sentence-transformers 未安装或导入失败。') from exc

    data_cfg = cfg['data']
    feat_cfg = cfg['features']
    processed_dir = Path(data_cfg['processed_dir'])
    interim_dir = Path(data_cfg['interim_dir'])
    out_dir = ensure_dir(Path(data_cfg['features_dir']) / 'text')

    meta_path = interim_dir / 'item_meta_clean.parquet'
    item2id_path = processed_dir / 'item2id.json'
    if not meta_path.exists():
        raise FileNotFoundError(f'请先运行 01_build_processed_data.py，缺少: {meta_path}')
    import json
    with item2id_path.open('r', encoding='utf-8') as f:
        item2id = json.load(f)

    meta_df = load_dataframe(meta_path)
    num_items = max(item2id.values()) if item2id else 0
    model_name = feat_cfg.get('text_encoder', 'sentence-transformers/all-MiniLM-L6-v2')
    batch_size = int(feat_cfg.get('text_batch_size', 64))
    model = SentenceTransformer(model_name)

    emb_dim = model.get_sentence_embedding_dimension()
    emb = np.zeros((num_items + 1, emb_dim), dtype=np.float32)
    mask = np.zeros((num_items + 1,), dtype=np.int64)

    if not meta_df.empty:
        meta_df = meta_df.sort_values('item_id')
        texts = meta_df['text'].fillna('').astype(str).tolist()
        ids = meta_df['item_id'].fillna(0).astype(int).tolist()

        vectors = model.encode(
            texts,
            batch_size=batch_size,
            show_progress_bar=True,
            normalize_embeddings=True,
            convert_to_numpy=True,
        )
        for item_id, vec, text in zip(ids, vectors, texts):
            if item_id <= 0:
                continue
            emb[item_id] = vec
            mask[item_id] = int(bool(text.strip()))

    np.save(out_dir / 'item_text_emb.npy', emb)
    np.save(out_dir / 'item_text_mask.npy', mask)
    save_json(
        {
            'encoder_name': model_name,
            'embedding_dim': int(emb_dim),
            'num_items_plus_pad': int(num_items + 1),
        },
        out_dir / 'text_encoder_info.json',
    )
