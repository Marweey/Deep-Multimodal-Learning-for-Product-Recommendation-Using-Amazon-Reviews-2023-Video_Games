from __future__ import annotations

from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import argparse
from pathlib import Path
import json

import pandas as pd

from src.data.build_processed_data import load_interactions
from src.data.parse_meta import parse_meta_jsonl
from src.utils.config import load_yaml


def preview_jsonl(path: str | Path, limit: int = 3) -> list[dict]:
    rows = []
    with Path(path).open('r', encoding='utf-8') as f:
        for idx, line in enumerate(f):
            if not line.strip():
                continue
            rows.append(json.loads(line))
            if idx + 1 >= limit:
                break
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', required=True, help='Path to data yaml')
    args = parser.parse_args()

    cfg = load_yaml(args.config)
    data_cfg = cfg['data']

    train_df = load_interactions(data_cfg['train_csv'])
    valid_df = load_interactions(data_cfg['valid_csv'])
    test_df = load_interactions(data_cfg['test_csv'])

    print('=' * 80)
    print('Interaction file stats')
    print('=' * 80)
    for name, df in [('train', train_df), ('valid', valid_df), ('test', test_df)]:
        print(f'[{name}] rows={len(df):,}, users={df["user_raw"].nunique():,}, items={df["item_raw"].nunique():,}')
        print(df.head(3).to_string(index=False))
        print('-' * 80)

    print('=' * 80)
    print('Meta preview')
    print('=' * 80)
    meta_preview = preview_jsonl(data_cfg['meta_jsonl'], limit=3)
    for idx, row in enumerate(meta_preview, start=1):
        print(f'[meta sample {idx}] keys={list(row.keys())[:20]}')

    meta_df = parse_meta_jsonl(data_cfg['meta_jsonl'], item2id=None)
    print('-' * 80)
    print(f'meta rows={len(meta_df):,}')
    if not meta_df.empty:
        print(f'text coverage={meta_df["has_text"].mean():.4f}')
        print(f'image coverage={meta_df["has_image"].mean():.4f}')
        print(meta_df.head(3).to_string(index=False))
    print('=' * 80)


if __name__ == '__main__':
    main()
