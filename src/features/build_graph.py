from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from src.utils.io import ensure_dir, load_pickle, save_json


def run_build_graph(cfg: dict[str, Any]) -> None:
    data_cfg = cfg['data']
    feat_cfg = cfg['features']
    topk = int(feat_cfg.get('graph_topk', 20))

    interim_dir = Path(data_cfg['interim_dir'])
    processed_dir = Path(data_cfg['processed_dir'])
    out_dir = ensure_dir(Path(data_cfg['features_dir']) / 'graph')

    histories = load_pickle(interim_dir / 'user_histories.pkl')
    import json
    with (processed_dir / 'item2id.json').open('r', encoding='utf-8') as f:
        item2id = json.load(f)
    num_items = max(item2id.values()) if item2id else 0

    counts: dict[int, dict[int, float]] = defaultdict(lambda: defaultdict(float))
    for hist in histories.values():
        items = hist['items']
        for a, b in zip(items[:-1], items[1:]):
            if a <= 0 or b <= 0 or a == b:
                continue
            counts[a][b] += 1.0
            counts[b][a] += 1.0

    neighbors = np.zeros((num_items + 1, topk), dtype=np.int64)
    weights = np.zeros((num_items + 1, topk), dtype=np.float32)

    num_edges = 0
    for item_id in range(1, num_items + 1):
        nbrs = counts.get(item_id, {})
        ranked = sorted(nbrs.items(), key=lambda kv: (-kv[1], kv[0]))[:topk]
        for idx, (nbr, w) in enumerate(ranked):
            neighbors[item_id, idx] = int(nbr)
            weights[item_id, idx] = float(w)
            num_edges += 1

    np.save(out_dir / 'item_neighbors.npy', neighbors)
    np.save(out_dir / 'item_neighbor_weights.npy', weights)
    save_json(
        {
            'num_items_plus_pad': int(num_items + 1),
            'topk': topk,
            'num_filled_edges': int(num_edges),
        },
        out_dir / 'graph_stats.json',
    )
