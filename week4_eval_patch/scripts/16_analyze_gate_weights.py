from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any, Callable

import pandas as pd
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.feature_store import FeatureStore
from src.models.seqrec import SequentialRecommender
from src.train.trainer import build_model
from src.utils.config import load_yaml


def parse_bucket_spec(spec: str):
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
    parser = argparse.ArgumentParser(description='Analyze learned gate weights by target-item frequency bucket.')
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--split', default='test', choices=['valid', 'test'])
    parser.add_argument('--buckets', default='1-3,4-10,11+')
    parser.add_argument('--data-config', default=None)
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--output-csv', default=None)
    parser.add_argument('--output-json', default=None)
    args = parser.parse_args()

    checkpoint_path = Path(args.checkpoint)
    cfg = load_checkpoint_cfg(checkpoint_path, data_config_override=args.data_config)
    device = torch.device(args.device)

    feature_store = FeatureStore(cfg)
    model = build_model(cfg, feature_store).to(device)
    ckpt = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(ckpt['model_state_dict'])
    model.eval()
    if not getattr(model.item_encoder, 'use_gate', False):
        raise RuntimeError('This checkpoint does not use adaptive gate; run this only for PAMSRec-like models.')

    processed_dir = PROJECT_ROOT / cfg['data']['processed_dir'] if not Path(cfg['data']['processed_dir']).is_absolute() else Path(cfg['data']['processed_dir'])
    df = pd.read_parquet(processed_dir / f'{args.split}_samples.parquet')
    item_pop = pd.read_csv(processed_dir / 'item_popularity.csv')
    freq_map = {int(r.item_id): int(r.train_freq) for r in item_pop.itertuples(index=False)}

    target_item_ids = sorted(set(int(x) for x in df['target_item_id'].astype(int).tolist()))
    rows = []
    bucket_specs = [parse_bucket_spec(s) for s in args.buckets.split(',')]

    for label, fn in bucket_specs:
        bucket_item_ids = [item_id for item_id in target_item_ids if fn(int(freq_map.get(item_id, 0)))]
        if not bucket_item_ids:
            rows.append({'bucket': label, 'count_items': 0, 'alpha_mean': None, 'beta_mean': None, 'gamma_mean': None})
            continue
        item_tensor = torch.tensor(bucket_item_ids, dtype=torch.long, device=device)
        text, image, gate = feature_store.get_item_features(item_tensor, device)
        with torch.no_grad():
            _, gate_info = model.encode_items(item_tensor, text, image, gate)
        rows.append(
            {
                'bucket': label,
                'count_items': len(bucket_item_ids),
                'alpha_mean': float(gate_info['alpha'].mean().detach().cpu()),
                'beta_mean': float(gate_info['beta'].mean().detach().cpu()),
                'gamma_mean': float(gate_info['gamma'].mean().detach().cpu()),
            }
        )

    out_root = PROJECT_ROOT / cfg['data'].get('outputs_dir', 'outputs') / 'analysis'
    out_root.mkdir(parents=True, exist_ok=True)
    run_name = checkpoint_path.stem
    out_csv = Path(args.output_csv) if args.output_csv else out_root / f'{run_name}_{args.split}_gate_weights.csv'
    out_json = Path(args.output_json) if args.output_json else out_root / f'{run_name}_{args.split}_gate_weights.json'

    pd.DataFrame(rows).to_csv(out_csv, index=False)
    with out_json.open('w', encoding='utf-8') as f:
        json.dump(rows, f, ensure_ascii=False, indent=2)

    print(pd.DataFrame(rows).to_string(index=False))
    print(f'Saved CSV: {out_csv}')
    print(f'Saved JSON: {out_json}')


if __name__ == '__main__':
    main()
