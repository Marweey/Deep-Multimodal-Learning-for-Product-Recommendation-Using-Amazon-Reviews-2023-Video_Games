from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any, Callable

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Subset

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.collate import sequence_collate_fn
from src.data.dataset import SequenceDataset
from src.data.feature_store import FeatureStore
from src.eval.evaluate_ranking import evaluate_model
from src.models.seqrec import SequentialRecommender
from src.train.trainer import build_model
from src.utils.config import load_yaml


BucketFn = Callable[[int], bool]


def parse_bucket_spec(spec: str) -> tuple[str, BucketFn]:
    spec = spec.strip()
    if spec.endswith('+'):
        lower = int(spec[:-1])
        return spec, lambda x, lo=lower: x >= lo
    if '-' in spec:
        lo_s, hi_s = spec.split('-', 1)
        lo, hi = int(lo_s), int(hi_s)
        return spec, lambda x, lo=lo, hi=hi: lo <= x <= hi
    value = int(spec)
    return spec, lambda x, value=value: x == value



def load_checkpoint_cfg(checkpoint_path: Path, data_config_override: str | None = None) -> dict[str, Any]:
    ckpt = torch.load(checkpoint_path, map_location='cpu')
    cfg = ckpt['config']
    if data_config_override:
        data_cfg_full = load_yaml(data_config_override)
        cfg['data'] = data_cfg_full['data']
        if 'features' in data_cfg_full:
            cfg['features'] = data_cfg_full['features']
        if 'output' in data_cfg_full:
            cfg['output'] = data_cfg_full['output']
    return cfg



def main() -> None:
    parser = argparse.ArgumentParser(description='Evaluate a trained checkpoint on target-item frequency buckets.')
    parser.add_argument('--checkpoint', required=True, help='Path to .pt checkpoint from unified trainer')
    parser.add_argument('--split', default='test', choices=['valid', 'test'])
    parser.add_argument('--buckets', default='1-3,4-10,11+', help='Comma-separated natural train-frequency bucket specs (use the *_zero_shot_fixed script for synthetic bucket 0)')
    parser.add_argument('--data-config', default=None, help='Optional override data config yaml')
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--output-json', default=None)
    parser.add_argument('--output-csv', default=None)
    args = parser.parse_args()

    checkpoint_path = Path(args.checkpoint)
    cfg = load_checkpoint_cfg(checkpoint_path, data_config_override=args.data_config)
    device = torch.device(args.device)

    feature_store = FeatureStore(cfg)
    model = build_model(cfg, feature_store).to(device)
    ckpt = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(ckpt['model_state_dict'])
    model.eval()

    processed_dir = PROJECT_ROOT / cfg['data']['processed_dir'] if not Path(cfg['data']['processed_dir']).is_absolute() else Path(cfg['data']['processed_dir'])
    dataset = SequenceDataset(processed_dir / f'{args.split}_samples.parquet', max_seq_len=int(cfg['data'].get('max_seq_len', 50)))

    item_pop = pd.read_csv(processed_dir / 'item_popularity.csv')
    freq_map = {int(r.item_id): int(r.train_freq) for r in item_pop.itertuples(index=False)}
    target_ids = dataset.df['target_item_id'].astype(int).tolist()
    target_freqs = [int(freq_map.get(int(item_id), 0)) for item_id in target_ids]

    common = dict(collate_fn=sequence_collate_fn, num_workers=0)
    batch_size = int(cfg.get('eval', {}).get('batch_size', cfg.get('train', {}).get('batch_size', 64)))
    topk = int(cfg.get('eval', {}).get('topk', 10))
    chunk_size = int(cfg.get('eval', {}).get('candidate_chunk_size', 2048))

    rows: list[dict[str, Any]] = []
    for raw_spec in args.buckets.split(','):
        label, fn = parse_bucket_spec(raw_spec)
        indices = [idx for idx, freq in enumerate(target_freqs) if fn(freq)]
        if not indices:
            rows.append({'bucket': label, 'count': 0, f'recall@{topk}': None, f'ndcg@{topk}': None})
            continue
        subset = Subset(dataset, indices)
        loader = DataLoader(subset, batch_size=batch_size, shuffle=False, **common)
        metrics = evaluate_model(
            model=model,
            dataloader=loader,
            feature_store=feature_store,
            device=device,
            topk=topk,
            candidate_chunk_size=chunk_size,
        )
        rows.append(
            {
                'bucket': label,
                'count': len(indices),
                f'recall@{topk}': metrics.get(f'recall@{topk}'),
                f'ndcg@{topk}': metrics.get(f'ndcg@{topk}'),
            }
        )

    df = pd.DataFrame(rows)
    run_name = checkpoint_path.stem
    out_root = PROJECT_ROOT / cfg['data'].get('outputs_dir', 'outputs') / 'analysis'
    out_root.mkdir(parents=True, exist_ok=True)
    out_json = Path(args.output_json) if args.output_json else out_root / f'{run_name}_{args.split}_freq_buckets.json'
    out_csv = Path(args.output_csv) if args.output_csv else out_root / f'{run_name}_{args.split}_freq_buckets.csv'
    with out_json.open('w', encoding='utf-8') as f:
        json.dump(rows, f, ensure_ascii=False, indent=2)
    df.to_csv(out_csv, index=False)

    print(df.to_string(index=False))
    print(f'Saved JSON: {out_json}')
    print(f'Saved CSV: {out_csv}')


if __name__ == '__main__':
    main()
