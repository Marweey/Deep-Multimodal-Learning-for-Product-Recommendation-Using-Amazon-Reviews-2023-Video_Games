from __future__ import annotations

from pathlib import Path
from typing import Any
import json

import pandas as pd

from src.data.parse_meta import parse_meta_jsonl
from src.utils.io import ensure_dir, save_json, save_pickle, save_dataframe


USER_COLS = ['user_id', 'user', 'reviewerID', 'reviewer_id']
ITEM_COLS = ['parent_asin', 'asin', 'item_id', 'parentAsin']
RATING_COLS = ['rating', 'overall', 'score', 'stars']
TIME_COLS = ['timestamp', 'unixReviewTime', 'time', 'reviewTime']


def infer_column(columns: list[str], candidates: list[str], required: bool = True) -> str | None:
    for col in candidates:
        if col in columns:
            return col
    if required:
        raise KeyError(f'Cannot infer column from candidates={candidates}, existing={columns}')
    return None


def load_interactions(csv_path: str | Path) -> pd.DataFrame:
    csv_path = Path(csv_path)
    df = pd.read_csv(csv_path)
    df.columns = [str(c).strip() for c in df.columns]

    user_col = infer_column(df.columns.tolist(), USER_COLS)
    item_col = infer_column(df.columns.tolist(), ITEM_COLS)
    rating_col = infer_column(df.columns.tolist(), RATING_COLS, required=False)
    time_col = infer_column(df.columns.tolist(), TIME_COLS, required=False)

    rename_map = {
        user_col: 'user_raw',
        item_col: 'item_raw',
    }
    if rating_col:
        rename_map[rating_col] = 'rating'
    if time_col:
        rename_map[time_col] = 'timestamp'

    df = df.rename(columns=rename_map).copy()
    if 'rating' not in df.columns:
        df['rating'] = 1
    if 'timestamp' not in df.columns:
        df['timestamp'] = range(1, len(df) + 1)

    df['user_raw'] = df['user_raw'].astype(str)
    df['item_raw'] = df['item_raw'].astype(str)
    df['rating'] = pd.to_numeric(df['rating'], errors='coerce').fillna(1).round().astype(int).clip(1, 5)
    df['timestamp'] = pd.to_numeric(df['timestamp'], errors='coerce').fillna(0).astype('int64')
    df = df[['user_raw', 'item_raw', 'rating', 'timestamp']]
    return df


def apply_user_subsample(
    train_df: pd.DataFrame,
    valid_df: pd.DataFrame,
    test_df: pd.DataFrame,
    max_users: int | None,
    strategy: str = 'top_active_users',
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    if not max_users:
        return train_df, valid_df, test_df

    if strategy == 'top_active_users':
        user_order = (
            train_df.groupby('user_raw').size()
            .sort_values(ascending=False)
            .head(max_users)
            .index.tolist()
        )
    else:
        user_order = train_df['user_raw'].drop_duplicates().head(max_users).tolist()

    selected = set(user_order)
    train_df = train_df[train_df['user_raw'].isin(selected)].copy()
    valid_df = valid_df[valid_df['user_raw'].isin(selected)].copy()
    test_df = test_df[test_df['user_raw'].isin(selected)].copy()
    return train_df, valid_df, test_df


def make_mappings(train_df: pd.DataFrame, valid_df: pd.DataFrame, test_df: pd.DataFrame) -> tuple[dict[str, int], dict[str, int]]:
    users = pd.Index(pd.concat([train_df['user_raw'], valid_df['user_raw'], test_df['user_raw']]).drop_duplicates().tolist())
    items = pd.Index(pd.concat([train_df['item_raw'], valid_df['item_raw'], test_df['item_raw']]).drop_duplicates().tolist())
    user2id = {u: i + 1 for i, u in enumerate(users)}
    item2id = {it: i + 1 for i, it in enumerate(items)}
    return user2id, item2id


def bucketize_gaps(timestamps: list[int], boundaries_days: list[int]) -> list[int]:
    if not timestamps:
        return []
    boundaries_seconds = [d * 24 * 60 * 60 for d in boundaries_days]
    result = [0]
    for prev, curr in zip(timestamps[:-1], timestamps[1:]):
        gap = max(0, int(curr) - int(prev))
        bucket = len(boundaries_seconds)
        for idx, b in enumerate(boundaries_seconds):
            if gap <= b:
                bucket = idx + 1
                break
        result.append(bucket)
    return result


def build_user_histories(train_df: pd.DataFrame, user2id: dict[str, int], item2id: dict[str, int]) -> dict[int, dict[str, list[int]]]:
    histories: dict[int, dict[str, list[int]]] = {}
    for user_raw, sub in train_df.sort_values(['user_raw', 'timestamp']).groupby('user_raw'):
        items = [item2id[x] for x in sub['item_raw'].tolist()]
        ratings = sub['rating'].astype(int).tolist()
        timestamps = sub['timestamp'].astype('int64').tolist()
        histories[user2id[user_raw]] = {
            'items': items,
            'ratings': ratings,
            'timestamps': timestamps,
        }
    return histories


def list_to_json(value: list[int]) -> str:
    return json.dumps(value, ensure_ascii=False)


def build_train_samples(
    user_histories: dict[int, dict[str, list[int]]],
    boundaries_days: list[int],
    min_train_seq_len: int = 2,
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for user_id, hist in user_histories.items():
        items = hist['items']
        ratings = hist['ratings']
        timestamps = hist['timestamps']
        if len(items) < min_train_seq_len:
            continue
        for idx in range(1, len(items)):
            prefix_items = items[:idx]
            prefix_ratings = ratings[:idx]
            prefix_timestamps = timestamps[:idx]
            prefix_gaps = bucketize_gaps(prefix_timestamps, boundaries_days)
            rows.append({
                'user_id': user_id,
                'target_item_id': items[idx],
                'prefix_item_ids': list_to_json(prefix_items),
                'prefix_ratings': list_to_json(prefix_ratings),
                'prefix_timestamps': list_to_json(prefix_timestamps),
                'prefix_timegap_bucket_ids': list_to_json(prefix_gaps),
                'seq_len': len(prefix_items),
            })
    return pd.DataFrame(rows)


def last_interaction_per_user(df: pd.DataFrame) -> pd.DataFrame:
    return (
        df.sort_values(['user_raw', 'timestamp'])
        .groupby('user_raw', as_index=False)
        .tail(1)
        .copy()
    )


def build_eval_samples(
    train_df: pd.DataFrame,
    valid_df: pd.DataFrame,
    test_df: pd.DataFrame,
    user2id: dict[str, int],
    item2id: dict[str, int],
    boundaries_days: list[int],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    train_groups = {
        user: sub.sort_values('timestamp')
        for user, sub in train_df.groupby('user_raw')
    }
    valid_last = last_interaction_per_user(valid_df)
    test_last = last_interaction_per_user(test_df)

    valid_rows: list[dict[str, Any]] = []
    test_rows: list[dict[str, Any]] = []

    valid_map = {r['user_raw']: r for _, r in valid_last.iterrows()}
    test_map = {r['user_raw']: r for _, r in test_last.iterrows()}

    shared_users = set(train_groups) & set(valid_map) & set(test_map)
    for user_raw in shared_users:
        train_hist = train_groups[user_raw]
        train_items = [item2id[x] for x in train_hist['item_raw'].tolist()]
        train_ratings = train_hist['rating'].astype(int).tolist()
        train_times = train_hist['timestamp'].astype('int64').tolist()
        user_id = user2id[user_raw]

        valid_target = item2id[str(valid_map[user_raw]['item_raw'])]
        valid_rating = int(valid_map[user_raw]['rating'])
        valid_time = int(valid_map[user_raw]['timestamp'])

        valid_rows.append({
            'user_id': user_id,
            'target_item_id': valid_target,
            'prefix_item_ids': list_to_json(train_items),
            'prefix_ratings': list_to_json(train_ratings),
            'prefix_timestamps': list_to_json(train_times),
            'prefix_timegap_bucket_ids': list_to_json(bucketize_gaps(train_times, boundaries_days)),
            'seq_len': len(train_items),
        })

        test_target = item2id[str(test_map[user_raw]['item_raw'])]
        test_prefix_items = train_items + [valid_target]
        test_prefix_ratings = train_ratings + [valid_rating]
        test_prefix_times = train_times + [valid_time]

        test_rows.append({
            'user_id': user_id,
            'target_item_id': test_target,
            'prefix_item_ids': list_to_json(test_prefix_items),
            'prefix_ratings': list_to_json(test_prefix_ratings),
            'prefix_timestamps': list_to_json(test_prefix_times),
            'prefix_timegap_bucket_ids': list_to_json(bucketize_gaps(test_prefix_times, boundaries_days)),
            'seq_len': len(test_prefix_items),
        })

    return pd.DataFrame(valid_rows), pd.DataFrame(test_rows)


def build_user_seen_sets(user_histories: dict[int, dict[str, list[int]]]) -> dict[int, list[int]]:
    return {u: hist['items'][:] for u, hist in user_histories.items()}


def summarize(
    train_df: pd.DataFrame,
    valid_df: pd.DataFrame,
    test_df: pd.DataFrame,
    user_histories: dict[int, dict[str, list[int]]],
    meta_df: pd.DataFrame,
) -> dict[str, Any]:
    seq_lengths = [len(v['items']) for v in user_histories.values()]
    return {
        'num_train_rows': int(len(train_df)),
        'num_valid_rows': int(len(valid_df)),
        'num_test_rows': int(len(test_df)),
        'num_users': int(train_df['user_raw'].nunique()),
        'num_items_train': int(train_df['item_raw'].nunique()),
        'avg_train_seq_len': float(sum(seq_lengths) / max(1, len(seq_lengths))),
        'max_train_seq_len': int(max(seq_lengths) if seq_lengths else 0),
        'meta_items': int(len(meta_df)),
        'text_coverage': float(meta_df['has_text'].mean()) if not meta_df.empty else 0.0,
        'image_coverage': float(meta_df['has_image'].mean()) if not meta_df.empty else 0.0,
    }


def run_build_processed_data(cfg: dict[str, Any]) -> None:
    data_cfg = cfg['data']
    boundaries_days = data_cfg.get('time_gap_boundaries_days', [1, 3, 7, 30, 90])

    interim_dir = ensure_dir(data_cfg['interim_dir'])
    stats_dir = ensure_dir(Path(interim_dir) / 'stats')
    processed_dir = ensure_dir(data_cfg['processed_dir'])

    train_df = load_interactions(data_cfg['train_csv'])
    valid_df = load_interactions(data_cfg['valid_csv'])
    test_df = load_interactions(data_cfg['test_csv'])

    train_df, valid_df, test_df = apply_user_subsample(
        train_df=train_df,
        valid_df=valid_df,
        test_df=test_df,
        max_users=data_cfg.get('sample_max_users'),
        strategy=data_cfg.get('sampling_strategy', 'top_active_users'),
    )

    user2id, item2id = make_mappings(train_df, valid_df, test_df)
    id2user = {v: k for k, v in user2id.items()}
    id2item = {v: k for k, v in item2id.items()}

    user_histories = build_user_histories(train_df, user2id, item2id)
    train_samples = build_train_samples(
        user_histories=user_histories,
        boundaries_days=boundaries_days,
        min_train_seq_len=data_cfg.get('min_train_seq_len', 2),
    )
    valid_samples, test_samples = build_eval_samples(
        train_df=train_df,
        valid_df=valid_df,
        test_df=test_df,
        user2id=user2id,
        item2id=item2id,
        boundaries_days=boundaries_days,
    )

    meta_df = parse_meta_jsonl(data_cfg['meta_jsonl'], item2id=item2id)
    save_dataframe(meta_df, Path(interim_dir) / 'item_meta_clean.parquet')

    item_popularity = (
        train_df.groupby('item_raw')
        .size()
        .reset_index(name='train_freq')
        .assign(item_id=lambda x: x['item_raw'].map(item2id))
        .sort_values(['train_freq', 'item_id'], ascending=[False, True])
    )
    item_popularity.to_csv(Path(processed_dir) / 'item_popularity.csv', index=False)

    modality_flags = meta_df[['item_raw', 'item_id', 'has_text', 'has_image', 'text_length']].copy()
    modality_flags.to_csv(Path(processed_dir) / 'item_modality_flags.csv', index=False)

    save_dataframe(train_samples, Path(processed_dir) / 'train_samples.parquet')
    save_dataframe(valid_samples, Path(processed_dir) / 'valid_samples.parquet')
    save_dataframe(test_samples, Path(processed_dir) / 'test_samples.parquet')

    save_json(user2id, Path(processed_dir) / 'user2id.json')
    save_json(item2id, Path(processed_dir) / 'item2id.json')
    save_json(id2user, Path(processed_dir) / 'id2user.json')
    save_json(id2item, Path(processed_dir) / 'id2item.json')
    save_pickle(user_histories, Path(interim_dir) / 'user_histories.pkl')
    save_pickle(build_user_seen_sets(user_histories), Path(processed_dir) / 'user_seen_items.pkl')

    summary = summarize(train_df, valid_df, test_df, user_histories, meta_df)
    save_json(summary, Path(processed_dir) / 'eda_summary.json')
