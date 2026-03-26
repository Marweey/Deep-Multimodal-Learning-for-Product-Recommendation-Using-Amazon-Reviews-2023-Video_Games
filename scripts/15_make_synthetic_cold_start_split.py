from __future__ import annotations

import argparse
import json
import pickle
import random
from pathlib import Path
import sys
from typing import Any

import pandas as pd
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.build_processed_data import (
    apply_user_subsample,
    build_eval_samples,
    build_train_samples,
    build_user_histories,
    load_interactions,
    summarize,
)
from src.data.parse_meta import parse_meta_jsonl


def load_json(path: Path) -> dict[str, Any]:
    with path.open('r', encoding='utf-8') as f:
        return json.load(f)


def save_json(obj: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', encoding='utf-8') as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def save_pickle(obj: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('wb') as f:
        pickle.dump(obj, f)


def save_df(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path, index=False)


def main() -> None:
    parser = argparse.ArgumentParser(description='Create a synthetic cold-start split by removing low-frequency items from train only.')
    parser.add_argument('--base-data-config', default='configs/data/video_games_full_l40.yaml')
    parser.add_argument('--output-data-config', default=None, help='Optional output data config yaml; defaults to <base-data-config-stem>_zero_shot.yaml')
    parser.add_argument('--zero-shot-items', type=int, default=500, help='How many low-frequency items to hold out from train')
    parser.add_argument('--max-train-freq', type=int, default=3, help='Only select holdout items with original train_freq <= this value')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--require-text-image', action='store_true', default=True, help='Only select items that have both text and image metadata')
    args = parser.parse_args()

    rng = random.Random(args.seed)
    with open(args.base_data_config, 'r', encoding='utf-8') as f:
        base_cfg = yaml.safe_load(f)
    data_cfg = base_cfg['data']

    processed_dir = PROJECT_ROOT / data_cfg['processed_dir'] if not Path(data_cfg['processed_dir']).is_absolute() else Path(data_cfg['processed_dir'])
    interim_dir = PROJECT_ROOT / data_cfg['interim_dir'] if not Path(data_cfg['interim_dir']).is_absolute() else Path(data_cfg['interim_dir'])

    user2id = load_json(processed_dir / 'user2id.json')
    item2id = load_json(processed_dir / 'item2id.json')
    id2user = {int(v): k for k, v in user2id.items()}
    id2item = {int(v): k for k, v in item2id.items()}

    train_df = load_interactions(data_cfg['train_csv'])
    valid_df = load_interactions(data_cfg['valid_csv'])
    test_df = load_interactions(data_cfg['test_csv'])

    selected_users = set(user2id.keys())
    train_df = train_df[train_df['user_raw'].isin(selected_users)].copy()
    valid_df = valid_df[valid_df['user_raw'].isin(selected_users)].copy()
    test_df = test_df[test_df['user_raw'].isin(selected_users)].copy()

    item_pop = pd.read_csv(processed_dir / 'item_popularity.csv')
    modality = pd.read_csv(processed_dir / 'item_modality_flags.csv')
    valid_targets = pd.read_parquet(processed_dir / 'valid_samples.parquet')['target_item_id'].value_counts()
    test_targets = pd.read_parquet(processed_dir / 'test_samples.parquet')['target_item_id'].value_counts()
    eval_target_count = valid_targets.add(test_targets, fill_value=0).astype(int)

    candidates = item_pop[item_pop['train_freq'] <= int(args.max_train_freq)].copy()
    if args.require_text_image:
        candidates = candidates.merge(modality[['item_id', 'has_text', 'has_image']], on='item_id', how='left')
        candidates = candidates[(candidates['has_text'] > 0) & (candidates['has_image'] > 0)].copy()
    candidates['eval_target_count'] = candidates['item_id'].map(eval_target_count).fillna(0).astype(int)
    candidates = candidates[candidates['eval_target_count'] > 0].copy()
    if candidates.empty:
        raise RuntimeError('No eligible zero-shot candidate items found. Try increasing --max-train-freq or disabling --require-text-image.')

    # Prefer items that actually occur in valid/test targets; break ties randomly but reproducibly.
    candidates = candidates.sort_values(['eval_target_count', 'train_freq', 'item_id'], ascending=[False, True, True]).reset_index(drop=True)
    top_n = min(len(candidates), int(args.zero_shot_items) * 3)
    pool = candidates.head(top_n).copy()
    item_ids = pool['item_id'].tolist()
    rng.shuffle(item_ids)
    chosen_item_ids = sorted(item_ids[: min(int(args.zero_shot_items), len(item_ids))])
    chosen_item_raw = {id2item[int(item_id)] for item_id in chosen_item_ids}

    filtered_train_df = train_df[~train_df['item_raw'].isin(chosen_item_raw)].copy()

    boundaries_days = data_cfg.get('time_gap_boundaries_days', [1, 3, 7, 30, 90])
    user_histories = build_user_histories(filtered_train_df, user2id, item2id)
    train_samples = build_train_samples(
        user_histories=user_histories,
        boundaries_days=boundaries_days,
        min_train_seq_len=int(data_cfg.get('min_train_seq_len', 2)),
    )
    valid_samples, test_samples = build_eval_samples(
        train_df=filtered_train_df,
        valid_df=valid_df,
        test_df=test_df,
        user2id=user2id,
        item2id=item2id,
        boundaries_days=boundaries_days,
    )

    base_processed_dir = Path(data_cfg['processed_dir'])
    base_processed_name = base_processed_dir.name
    synthetic_suffix = f'{base_processed_name}_zero_shot'
    synthetic_name = f"{data_cfg.get('dataset_name', base_processed_name)}_zero_shot"
    new_interim_dir = PROJECT_ROOT / 'data' / 'interim' / synthetic_suffix
    new_processed_dir = PROJECT_ROOT / 'data' / 'processed' / synthetic_suffix
    new_outputs_dir = PROJECT_ROOT / 'outputs' / synthetic_suffix
    new_interim_dir.mkdir(parents=True, exist_ok=True)
    new_processed_dir.mkdir(parents=True, exist_ok=True)
    new_outputs_dir.mkdir(parents=True, exist_ok=True)

    meta_df = parse_meta_jsonl(data_cfg['meta_jsonl'], item2id=item2id)
    save_df(meta_df, new_interim_dir / 'item_meta_clean.parquet')

    full_item_freq = pd.DataFrame({'item_id': list(id2item.keys())})
    filtered_item_pop = (
        filtered_train_df.groupby('item_raw').size().reset_index(name='train_freq').assign(item_id=lambda x: x['item_raw'].map(item2id))
    )
    filtered_item_pop = full_item_freq.merge(filtered_item_pop[['item_id', 'train_freq']], on='item_id', how='left').fillna({'train_freq': 0})
    filtered_item_pop['train_freq'] = filtered_item_pop['train_freq'].astype(int)
    filtered_item_pop['item_raw'] = filtered_item_pop['item_id'].map(id2item)
    filtered_item_pop = filtered_item_pop[['item_raw', 'train_freq', 'item_id']]
    filtered_item_pop.to_csv(new_processed_dir / 'item_popularity.csv', index=False)

    modality.to_csv(new_processed_dir / 'item_modality_flags.csv', index=False)
    save_df(train_samples, new_processed_dir / 'train_samples.parquet')
    save_df(valid_samples, new_processed_dir / 'valid_samples.parquet')
    save_df(test_samples, new_processed_dir / 'test_samples.parquet')
    save_json(user2id, new_processed_dir / 'user2id.json')
    save_json(item2id, new_processed_dir / 'item2id.json')
    save_json({str(k): v for k, v in id2user.items()}, new_processed_dir / 'id2user.json')
    save_json({str(k): v for k, v in id2item.items()}, new_processed_dir / 'id2item.json')
    save_pickle(user_histories, new_interim_dir / 'user_histories.pkl')
    save_pickle({u: hist['items'][:] for u, hist in user_histories.items()}, new_processed_dir / 'user_seen_items.pkl')

    summary = summarize(filtered_train_df, valid_df, test_df, user_histories, meta_df)
    summary['zero_shot_items'] = len(chosen_item_ids)
    summary['zero_shot_eval_target_rows_valid'] = int(valid_samples['target_item_id'].isin(chosen_item_ids).sum())
    summary['zero_shot_eval_target_rows_test'] = int(test_samples['target_item_id'].isin(chosen_item_ids).sum())
    save_json(summary, new_processed_dir / 'eda_summary.json')

    zero_shot_df = pd.DataFrame({'item_id': chosen_item_ids, 'item_raw': [id2item[i] for i in chosen_item_ids]})
    zero_shot_df.to_csv(new_processed_dir / 'zero_shot_items.csv', index=False)
    save_json({'zero_shot_item_ids': chosen_item_ids}, new_processed_dir / 'zero_shot_items.json')

    new_cfg = json.loads(json.dumps(base_cfg))
    new_cfg['data']['dataset_name'] = synthetic_name
    new_cfg['data']['interim_dir'] = f'data/interim/{synthetic_suffix}'
    new_cfg['data']['processed_dir'] = f'data/processed/{synthetic_suffix}'
    new_cfg['data']['outputs_dir'] = f'outputs/{synthetic_suffix}'
    # Reuse the same already-encoded text/image features; mapping is preserved intentionally.
    new_cfg['data']['features_dir'] = data_cfg['features_dir']
    new_cfg.setdefault('output', {})['run_prefix'] = f"{base_cfg.get('output', {}).get('run_prefix', 'run')}_zeroshot"
    
    if args.output_data_config is None:
        base_cfg_path = Path(args.base_data_config)
        auto_name = base_cfg_path.stem + '_zero_shot.yaml'
        out_cfg_path = (PROJECT_ROOT / 'configs' / 'data' / auto_name) if not base_cfg_path.is_absolute() else base_cfg_path.with_name(auto_name)
    else:
        out_cfg_path = PROJECT_ROOT / args.output_data_config if not Path(args.output_data_config).is_absolute() else Path(args.output_data_config)
    out_cfg_path.parent.mkdir(parents=True, exist_ok=True)
    with out_cfg_path.open('w', encoding='utf-8') as f:
        yaml.safe_dump(new_cfg, f, sort_keys=False, allow_unicode=True)

    print('Synthetic cold-start split created.')
    print(f'Zero-shot items: {len(chosen_item_ids)}')
    print(f'Valid zero-shot rows: {summary["zero_shot_eval_target_rows_valid"]}')
    print(f'Test zero-shot rows: {summary["zero_shot_eval_target_rows_test"]}')
    print(f'Processed dir: {new_processed_dir}')
    print(f'Data config: {out_cfg_path}')


if __name__ == '__main__':
    main()
