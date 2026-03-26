from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any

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
from src.train.trainer import build_model
from src.utils.config import load_yaml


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



def parse_bucket_spec(spec: str | None):
    if not spec:
        return None
    spec = spec.strip()
    if spec.endswith('+'):
        lower = int(spec[:-1])
        return lambda x, lo=lower: x >= lo
    if '-' in spec:
        lo_s, hi_s = spec.split('-', 1)
        lo, hi = int(lo_s), int(hi_s)
        return lambda x, lo=lo, hi=hi: lo <= x <= hi
    value = int(spec)
    return lambda x, value=value: x == value


@torch.no_grad()
def compute_target_ranks(model, dataloader, feature_store, device, candidate_chunk_size: int) -> list[int]:
    model.eval()
    num_items = int(feature_store.num_items)
    all_ranks: list[int] = []
    for batch in dataloader:
        batch = {k: v.to(device) for k, v in batch.items()}
        prefix_item_ids = batch['prefix_item_ids']
        prefix_ratings = batch['prefix_ratings']
        prefix_timegaps = batch['prefix_timegap_bucket_ids']
        target_item_ids = batch['target_item_id']

        prefix_text, prefix_image, prefix_gate = feature_store.get_item_features(prefix_item_ids, device)
        user_emb, _ = model.encode_sequence(
            prefix_item_ids=prefix_item_ids,
            prefix_ratings=prefix_ratings,
            prefix_timegaps=prefix_timegaps,
            prefix_text_emb=prefix_text,
            prefix_image_emb=prefix_image,
            prefix_gate_features=prefix_gate,
        )
        target_text, target_image, target_gate = feature_store.get_item_features(target_item_ids.unsqueeze(1), device)
        target_scores, _ = model.score_candidates(
            user_emb=user_emb,
            candidate_item_ids=target_item_ids.unsqueeze(1),
            candidate_text_emb=target_text,
            candidate_image_emb=target_image,
            candidate_gate_features=target_gate,
        )
        target_scores_np = target_scores.squeeze(1).detach().cpu().numpy()
        target_ids_np = target_item_ids.detach().cpu().numpy().astype(np.int64, copy=False)
        batch_size = target_item_ids.size(0)
        better_counts = np.zeros((batch_size,), dtype=np.int64)
        seen_sets = [set(int(x) for x in row[row > 0].tolist()) for row in prefix_item_ids.detach().cpu()]

        for start in range(1, num_items + 1, candidate_chunk_size):
            end = min(num_items + 1, start + candidate_chunk_size)
            chunk_ids_cpu = torch.arange(start, end, dtype=torch.long)
            chunk_ids = chunk_ids_cpu.to(device)
            cand_text, cand_image, cand_gate = feature_store.get_item_features(chunk_ids_cpu, device)
            chunk_scores, _ = model.score_candidates(
                user_emb=user_emb,
                candidate_item_ids=chunk_ids,
                candidate_text_emb=cand_text,
                candidate_image_emb=cand_image,
                candidate_gate_features=cand_gate,
            )
            chunk_scores_np = chunk_scores.detach().cpu().numpy()
            chunk_id_list = chunk_ids_cpu.tolist()
            chunk_ids_np = np.asarray(chunk_id_list, dtype=np.int64)
            position = {item_id: idx for idx, item_id in enumerate(chunk_id_list)}

            for i in range(batch_size):
                row_scores = chunk_scores_np[i].copy()
                invalid_pos = []
                for seen_id in seen_sets[i]:
                    pos = position.get(seen_id)
                    if pos is not None:
                        invalid_pos.append(pos)
                target_pos = position.get(int(target_ids_np[i]))
                if target_pos is not None:
                    invalid_pos.append(target_pos)
                if invalid_pos:
                    row_scores[invalid_pos] = -np.inf
                better = row_scores > target_scores_np[i]
                ties = (row_scores == target_scores_np[i]) & (chunk_ids_np < target_ids_np[i])
                better_counts[i] += int(better.sum() + ties.sum())

        all_ranks.extend((better_counts + 1).tolist())
    return [int(x) for x in all_ranks]



def load_model(checkpoint_path: Path, device: torch.device, data_config_override: str | None):
    cfg = load_checkpoint_cfg(checkpoint_path, data_config_override)
    feature_store = FeatureStore(cfg)
    model = build_model(cfg, feature_store).to(device)
    ckpt = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(ckpt['model_state_dict'])
    return cfg, model, feature_store



def main() -> None:
    parser = argparse.ArgumentParser(description='Create case-study candidates by comparing two checkpoints on the same split.')
    parser.add_argument('--checkpoint-a', required=True)
    parser.add_argument('--checkpoint-b', required=True)
    parser.add_argument('--label-a', default='ModelA')
    parser.add_argument('--label-b', default='ModelB')
    parser.add_argument('--split', default='test', choices=['valid', 'test'])
    parser.add_argument('--bucket', default=None, help='Optional bucket filter, e.g. 1-3')
    parser.add_argument('--good-rank-threshold', type=int, default=10)
    parser.add_argument('--bad-rank-threshold', type=int, default=50)
    parser.add_argument('--max-examples', type=int, default=50)
    parser.add_argument('--data-config', default=None)
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--output-csv', default=None)
    args = parser.parse_args()

    device = torch.device(args.device)
    cfg_a, model_a, feature_store_a = load_model(Path(args.checkpoint_a), device, args.data_config)
    cfg_b, model_b, feature_store_b = load_model(Path(args.checkpoint_b), device, args.data_config)
    processed_dir = PROJECT_ROOT / cfg_a['data']['processed_dir'] if not Path(cfg_a['data']['processed_dir']).is_absolute() else Path(cfg_a['data']['processed_dir'])

    dataset = SequenceDataset(processed_dir / f'{args.split}_samples.parquet', max_seq_len=int(cfg_a['data'].get('max_seq_len', 50)))
    df = dataset.df.copy().reset_index(drop=True)
    item_pop = pd.read_csv(processed_dir / 'item_popularity.csv')
    freq_map = {int(r.item_id): int(r.train_freq) for r in item_pop.itertuples(index=False)}
    bucket_fn = parse_bucket_spec(args.bucket)
    if bucket_fn is not None:
        keep = [bucket_fn(int(freq_map.get(int(item_id), 0))) for item_id in df['target_item_id'].astype(int).tolist()]
        indices = [i for i, k in enumerate(keep) if k]
    else:
        indices = list(range(len(df)))

    subset = Subset(dataset, indices)
    loader = DataLoader(subset, batch_size=int(cfg_a['eval'].get('batch_size', 64)), shuffle=False, collate_fn=sequence_collate_fn, num_workers=0)
    ranks_a = compute_target_ranks(model_a, loader, feature_store_a, device, int(cfg_a['eval'].get('candidate_chunk_size', 2048)))
    ranks_b = compute_target_ranks(model_b, loader, feature_store_b, device, int(cfg_b['eval'].get('candidate_chunk_size', 2048)))

    item_meta_path = PROJECT_ROOT / cfg_a['data']['interim_dir'] / 'item_meta_clean.parquet' if not Path(cfg_a['data']['interim_dir']).is_absolute() else Path(cfg_a['data']['interim_dir']) / 'item_meta_clean.parquet'
    meta_df = pd.read_parquet(item_meta_path) if item_meta_path.exists() else pd.DataFrame()
    title_map = {}
    if not meta_df.empty and 'item_id' in meta_df.columns and 'title' in meta_df.columns:
        title_map = {int(r.item_id): str(r.title) for r in meta_df[['item_id', 'title']].itertuples(index=False)}

    selected_rows = []
    for local_idx, (idx, rank_a, rank_b) in enumerate(zip(indices, ranks_a, ranks_b)):
        if rank_a <= args.good_rank_threshold and rank_b >= args.bad_rank_threshold:
            row = df.iloc[idx]
            target_item_id = int(row['target_item_id'])
            selected_rows.append(
                {
                    'row_idx': idx,
                    'user_id': int(row['user_id']),
                    'target_item_id': target_item_id,
                    'target_title': title_map.get(target_item_id, ''),
                    'target_train_freq': int(freq_map.get(target_item_id, 0)),
                    f'{args.label_a}_rank': rank_a,
                    f'{args.label_b}_rank': rank_b,
                    'seq_len': int(row.get('seq_len', 0)),
                    'prefix_item_ids': row['prefix_item_ids'],
                }
            )

    case_df = pd.DataFrame(selected_rows)
    if not case_df.empty:
        case_df = case_df.sort_values([f'{args.label_a}_rank', f'{args.label_b}_rank']).head(args.max_examples)

    out_root = PROJECT_ROOT / cfg_a['data'].get('outputs_dir', 'outputs') / 'analysis'
    out_root.mkdir(parents=True, exist_ok=True)
    out_csv = Path(args.output_csv) if args.output_csv else out_root / f'case_study_{Path(args.checkpoint_a).stem}_vs_{Path(args.checkpoint_b).stem}_{args.split}.csv'
    case_df.to_csv(out_csv, index=False)
    print(case_df.to_string(index=False))
    print(f'Saved CSV: {out_csv}')


if __name__ == '__main__':
    main()
