from __future__ import annotations

from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import argparse
import json
from pathlib import Path

import pandas as pd

from src.eval.evaluate_ranking import summarize_ranks
from src.utils.config import load_yaml
from src.utils.io import ensure_dir, load_pickle, save_json, load_dataframe


def parse_list(value: str) -> list[int]:
    return [int(x) for x in json.loads(value)]


def rank_target(pop_rank: list[int], seen: set[int], target: int, topk: int) -> int | None:
    ranked = []
    for item_id in pop_rank:
        if item_id == 0:
            continue
        if item_id in seen:
            continue
        ranked.append(item_id)
        if len(ranked) >= topk:
            break
    if target not in ranked:
        return None
    return ranked.index(target) + 1


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', required=True, help='Path to data yaml')
    parser.add_argument('--split', default='valid', choices=['valid', 'test'])
    args = parser.parse_args()

    cfg = load_yaml(args.config)
    data_cfg = cfg['data']
    eval_cfg = cfg.get('eval', {})
    topk = int(eval_cfg.get('topk', 10))

    processed_dir = Path(data_cfg['processed_dir'])
    outputs_dir = ensure_dir(Path(data_cfg['outputs_dir']) / 'metrics')

    item_pop = pd.read_csv(processed_dir / 'item_popularity.csv')
    split_df = load_dataframe(processed_dir / f'{args.split}_samples.parquet')
    user_seen = load_pickle(processed_dir / 'user_seen_items.pkl')

    # popularity rank
    pop_rank = item_pop.sort_values(['train_freq', 'item_id'], ascending=[False, True])['item_id'].astype(int).tolist()

    ranks = []
    for _, row in split_df.iterrows():
        user_id = int(row['user_id'])
        target = int(row['target_item_id'])
        seen = set(user_seen.get(user_id, []))
        # 测试时需要过滤 train + valid seen
        if args.split == 'test':
            seen.update(parse_list(row['prefix_item_ids']))
        rank = rank_target(pop_rank, seen=seen, target=target, topk=topk)
        ranks.append(rank)

    metrics = summarize_ranks(ranks, k=topk)
    save_json(metrics, outputs_dir / f'mostpop_{args.split}.json')
    print(metrics)


if __name__ == '__main__':
    main()
